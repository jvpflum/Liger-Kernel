"""Graph breaks and step time of Liger dispatched ops under torch.compile.

Run once per checkout (main vs branch); prints one JSON line per case.
Usage: python bench_compile_dispatch.py [--ops] [--llama] [--tag NAME]
"""
import argparse, json, os, statistics, sys, time
import torch, torch._dynamo
from torch._dynamo.utils import counters

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="run")
ap.add_argument("--ops", action="store_true")
ap.add_argument("--llama", action="store_true")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--iters", type=int, default=30)
args = ap.parse_args()
if not (args.ops or args.llama):
    args.ops = args.llama = True

import liger_kernel.functional as LF
from liger_kernel.backends import resolve_impl

dev = "cuda"
torch.manual_seed(0)


def timed(fn, iters):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append((s.elapsed_time(e), (time.perf_counter() - t0) * 1e3))
    return statistics.median(t[0] for t in ts), statistics.median(t[1] for t in ts)


def gpu_time_ms(fn, iters=10):
    from torch.profiler import profile, ProfilerActivity
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.device_time_total for e in p.key_averages())  # us
    return tot / iters / 1e3


def breaks_and_graphs(fn):
    torch._dynamo.reset(); counters.clear()
    fn()
    gb = sum(counters["graph_break"].values())
    reasons = sorted({k[:90] for k in counters["graph_break"]})
    return gb, counters["stats"]["unique_graphs"], reasons


def report(case, **kw):
    print(json.dumps({"tag": args.tag, "case": case, **kw}), flush=True)


def op_cases():
    bf = torch.bfloat16
    BT, H, V = 4096, 4096, 32000
    x = torch.randn(BT, H, device=dev, dtype=bf, requires_grad=True)
    w = torch.ones(H, device=dev, dtype=bf, requires_grad=True)
    b = torch.zeros(H, device=dev, dtype=bf, requires_grad=True)
    yield "rms_norm", (lambda: LF.rms_norm(x, w, 1e-6).float().pow(2).mean()), [x, w]
    yield "layer_norm", (lambda: LF.layer_norm(x, w, b, 1e-6).float().pow(2).mean()), [x, w, b]
    a = torch.randn(BT, 11008, device=dev, dtype=bf, requires_grad=True)
    g = torch.randn(BT, 11008, device=dev, dtype=bf, requires_grad=True)
    yield "swiglu", (lambda: LF.swiglu(a, g).float().pow(2).mean()), [a, g]
    bsz, nh, nkv, S, D = 2, 32, 8, 2048, 128
    q = torch.randn(bsz, nh, S, D, device=dev, dtype=bf, requires_grad=True)
    k = torch.randn(bsz, nkv, S, D, device=dev, dtype=bf, requires_grad=True)
    pos = torch.arange(S, device=dev)[None].float()
    inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device=dev).float() / D))
    fr = torch.cat([pos[..., None] * inv] * 2, -1)
    cos, sin = fr.cos().to(bf), fr.sin().to(bf)

    def rope():
        qo, ko = LF.rope(q, k, cos, sin)
        return qo.float().pow(2).mean() + ko.float().pow(2).mean()
    yield "rope", rope, [q, k]
    logits = torch.randn(BT, V, device=dev, dtype=bf, requires_grad=True)
    tgt = torch.randint(0, V, (BT,), device=dev)
    yield "cross_entropy", (lambda: LF.cross_entropy(logits, tgt)[0]), [logits]
    hid = torch.randn(BT, H, device=dev, dtype=bf, requires_grad=True)
    lw = torch.randn(V, H, device=dev, dtype=bf, requires_grad=True)

    def flce():
        out = LF.fused_linear_cross_entropy(hid, lw, tgt)
        return out[0] if isinstance(out, tuple) else out
    yield "fused_linear_cross_entropy", flce, [hid, lw]
    sl = torch.randn(1024, V, device=dev, dtype=torch.float32).log_softmax(-1).requires_grad_()
    tl = torch.randn(1024, V, device=dev, dtype=torch.float32).log_softmax(-1)
    yield "jsd", (lambda: LF.jsd(sl, tl)), [sl]
    # small shapes: where host overhead dominates
    xs = torch.randn(8, 4096, device=dev, dtype=bf, requires_grad=True)
    yield "layer_norm_small", (lambda: LF.layer_norm(xs, w, b, 1e-6).float().pow(2).mean()), [xs, w, b]
    yield "rms_norm_small", (lambda: LF.rms_norm(xs, w, 1e-6).float().pow(2).mean()), [xs, w]


def run_ops():
    for name, f, leaves in op_cases():
        def step(fn=f):
            for t in leaves:
                t.grad = None
            fn().backward()
        try:
            opname = name.replace("_small", "")
            leaf0 = leaves[0]
            try:
                impl = resolve_impl(opname, device=leaf0.device).impl_name
            except Exception:
                impl = "?"
            ref = f().detach().float().item()
            cf = torch.compile(f)
            def cstep(cf=cf):
                for t in leaves:
                    t.grad = None
                cf().backward()
            gb, ng, why = breaks_and_graphs(cstep)
            got = cf().detach().float().item()
            e_ms, e_wall = timed(step, args.iters)
            c_ms, c_wall = timed(cstep, args.iters)
            report(name, impl=impl, graph_breaks=gb, graphs=ng, eager_ms=round(e_ms, 4), eager_wall_ms=round(e_wall, 4),
                   compiled_ms=round(c_ms, 4), compiled_wall_ms=round(c_wall, 4),
                   eager_gpu_ms=round(gpu_time_ms(step), 4), compiled_gpu_ms=round(gpu_time_ms(cstep), 4),
                   match=abs(ref - got) <= 1e-2 * max(1.0, abs(ref)), reasons=why[:3])
        except Exception as ex:
            report(name, error=f"{type(ex).__name__}: {str(ex)[:300]}")


def run_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    from liger_kernel.transformers import apply_liger_kernel_to_llama
    apply_liger_kernel_to_llama(rope=True, rms_norm=True, swiglu=True, cross_entropy=False, fused_linear_cross_entropy=True)
    cfg = LlamaConfig(hidden_size=2048, intermediate_size=5632, num_hidden_layers=args.layers, num_attention_heads=16,
                      num_key_value_heads=4, vocab_size=32000, max_position_embeddings=4096)
    cfg._attn_implementation = "sdpa"
    for bsz, S in [(1, 512), (4, 2048)]:
        torch.manual_seed(0)
        m = LlamaForCausalLM(cfg).to(dev, torch.bfloat16).train()
        ids = torch.randint(0, 32000, (bsz, S), device=dev)
        def step(mm=m):
            mm.zero_grad(set_to_none=True)
            mm(input_ids=ids, labels=ids).loss.backward()
        try:
            e_ms, e_wall = timed(step, args.iters)
            e_gpu = gpu_time_ms(step)
            cm = torch.compile(m)
            def cstep(mm=cm):
                m.zero_grad(set_to_none=True)
                mm(input_ids=ids, labels=ids).loss.backward()
            gb, ng, why = breaks_and_graphs(cstep)
            c_ms, c_wall = timed(cstep, args.iters)
            report(f"llama_{args.layers}L_b{bsz}_s{S}", graph_breaks=gb, graphs=ng, eager_ms=round(e_ms, 3), eager_wall_ms=round(e_wall, 3),
                   compiled_ms=round(c_ms, 3), compiled_wall_ms=round(c_wall, 3), eager_gpu_ms=round(e_gpu, 3),
                   compiled_gpu_ms=round(gpu_time_ms(cstep), 3), reasons=why[:3],
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        except Exception as ex:
            report(f"llama_b{bsz}_s{S}", error=f"{type(ex).__name__}: {str(ex)[:400]}")
        del m
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


print(json.dumps({"tag": args.tag, "gpu": torch.cuda.get_device_name(), "cc": torch.cuda.get_device_capability(),
                  "torch": torch.__version__}), flush=True)
if args.ops:
    run_ops()
if args.llama:
    run_llama()
