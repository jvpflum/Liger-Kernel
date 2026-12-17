"""Dev benchmark for Liger MXFP8 kernels. Usage: python bench_mxfp8.py [--quick]"""
import sys, json, torch
import torch.nn.functional as F
from triton.testing import do_bench
from liger_kernel.ops.mxfp8 import (mxfp8_quantize, swiglu_mxfp8_forward, swiglu_mxfp8_backward,
    LigerMXFP8LinearFunction, LigerMXFP8SwiGLUMLPFunction, mxfp8_supported)
from liger_kernel.ops.swiglu import LigerSiLUMulFunction

dev = "cuda"
cap = torch.cuda.get_device_capability()
name = torch.cuda.get_device_name()
print(f"# {name} sm_{cap[0]}{cap[1]} torch {torch.__version__}", flush=True)
quick = "--quick" in sys.argv
bench = lambda f: do_bench(f, warmup=10 if quick else 25, rep=40 if quick else 200)
res = {}

def gbps(nbytes, ms): return nbytes / ms / 1e6

# ---- 0. cast tile sweep ----
import itertools
import liger_kernel.ops.mxfp8 as mxm
def sweep():
    M, K = 8192, 14336
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16); u = torch.randn_like(x); dh = torch.randn_like(x)
    rows = []
    tma_opts = [False, True] if cap >= (9, 0) else [False]
    for tma, bm, bk, nw in itertools.product(tma_opts, [32, 64, 128], [64, 128, 256], [2, 4, 8]):
        if bm * bk > 32768 or (bm * bk <= 2048 and nw == 8):
            continue
        mxm._CAST_CONFIG = {"BLOCK_M": bm, "BLOCK_K": bk, "num_warps": nw}
        mxm._USE_TMA = tma
        try:
            t = [bench(lambda: mxfp8_quantize(x)), bench(lambda: mxfp8_quantize(x, colwise=False)),
                 bench(lambda: swiglu_mxfp8_forward(x, u)), bench(lambda: swiglu_mxfp8_backward(dh, x, u))]
        except Exception as e:
            print(f"cfg tma={tma} {bm},{bk},{nw} failed: {type(e).__name__}: {str(e)[:120]}"); continue
        rows.append(((("tma" if tma else "ptr"), bm, bk, nw), t))
    names = ["dual", "row", "swiglu_fwd", "swiglu_bwd"]
    for i, n in enumerate(names):
        best = sorted(rows, key=lambda r: r[1][i])[:3]
        print(f"sweep {n} {M}x{K}: " + "  ".join(f"{c}={t[i]*1e3:.0f}us" for c, t in best), flush=True)
    tot = sorted(rows, key=lambda r: r[1][0] + r[1][2] + r[1][3])
    print("sweep overall best (dual+swiglu fwd+bwd): " + "  ".join(f"{c}={sum(t[i] for i in (0,2,3))*1e3:.0f}us" for c, t in tot[:5]), flush=True)
    print("sweep ptr 32,128,4: " + str([f"{v*1e3:.0f}" for v in dict(rows).get(("ptr", 32, 128, 4), [])]), flush=True)
    path, bm, bk, nw = tot[0][0]
    mxm._CAST_CONFIG = {"BLOCK_M": bm, "BLOCK_K": bk, "num_warps": nw}
    mxm._USE_TMA = path == "tma"
    print(f"using {path} {mxm._CAST_CONFIG} for the rest", flush=True)
if "--no-sweep" not in sys.argv:
    sweep()

# ---- 1. cast kernels (memory bound) ----
for M, K in [(8192, 4096), (8192, 14336), (16384, 8192)]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    t_dual = bench(lambda: mxfp8_quantize(x))
    t_row = bench(lambda: mxfp8_quantize(x, colwise=False))
    nb_dual = M*K*2 + 2*M*K + 2*M*K//32
    line = f"cast {M}x{K}: dual {t_dual*1e3:.0f}us ({gbps(nb_dual,t_dual):.0f} GB/s)  row {t_row*1e3:.0f}us"
    if hasattr(F, "quantize_tensor_dual"):
        kw = dict(scaling_type=F.ScalingType.BlockWise1x32, qdata_dtype=torch.float8_e4m3fn,
                  scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU, swizzle_type=F.SwizzleType.SWIZZLE_32_4_4)
        try:
            F.quantize_tensor(x, dim=(0, 1), **kw)
            t_tr = bench(lambda: F.quantize_tensor(x, dim=(0, 1), **kw))
            line += f" | torch row {t_tr*1e3:.0f}us"
            import inspect
            try:
                t_td = bench(lambda: F.quantize_tensor_dual(x, dim=(0, 1), **kw))
                line += f" torch dual {t_td*1e3:.0f}us"
            except Exception as e:
                line += f" torch dual n/a ({type(e).__name__}: {str(e)[:80]})"
        except Exception as e:
            line += f" | torch cast n/a ({type(e).__name__}: {str(e)[:80]})"
    print(line, flush=True)

# ---- 2. fused SwiGLU -> FP8 vs swiglu then cast ----
for M, I in [(8192, 14336), (8192, 11008)]:
    g = torch.randn(M, I, device=dev, dtype=torch.bfloat16); u = torch.randn_like(g); dh = torch.randn_like(g)
    t_f = bench(lambda: swiglu_mxfp8_forward(g, u))
    t_u = bench(lambda: mxfp8_quantize(F.silu(g) * u))
    t_ul = bench(lambda: mxfp8_quantize(LigerSiLUMulFunction.apply(g, u, 1.0, 1.0)))
    t_bf = bench(lambda: swiglu_mxfp8_backward(dh, g, u))
    from liger_kernel.ops.swiglu import swiglu_backward
    ga, ua = g.clone(), u.clone()
    def unfused_b():
        dg, du = swiglu_backward(ga, ua, dh)  # Liger bf16 backward (in place), then cast both
        mxfp8_quantize(dg); mxfp8_quantize(du)
    t_ub = bench(unfused_b)
    print(f"swiglu->fp8 {M}x{I}: fwd fused {t_f*1e3:.0f}us vs liger-swiglu+cast {t_ul*1e3:.0f}us (torch+cast {t_u*1e3:.0f}us) | bwd fused {t_bf*1e3:.0f}us vs liger-bwd+2 casts {t_ub*1e3:.0f}us", flush=True)

if not mxfp8_supported():
    print("no MX GEMM on this device; stopping"); sys.exit(0)

def gpu_ms(fn):
    from torch.profiler import profile, ProfilerActivity
    for _ in range(3): fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(5): fn()
        torch.cuda.synchronize()
    return sum(getattr(e, "self_device_time_total", 0) for e in pr.key_averages()) / 5 / 1e3

# ---- 3. Linear fwd+bwd ----
def step(fn, params, x, dy):
    def run():
        for p in params: p.grad = None
        x.grad = None
        fn().backward(dy)
    return run

for M, K, N in [(8192, 4096, 4096), (8192, 4096, 14336), (8192, 14336, 4096), (16384, 8192, 8192)]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16)/K**0.5).requires_grad_()
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
    tb = bench(step(lambda: F.linear(x, w), [w], x, dy))
    tm = bench(step(lambda: LigerMXFP8LinearFunction.apply(x, w, None), [w], x, dy))
    tf_b = bench(lambda: F.linear(x, w)); tf_m = bench(lambda: LigerMXFP8LinearFunction.apply(x, w, None))
    fl = 6*M*N*K
    gb, gm = gpu_ms(step(lambda: F.linear(x, w), [w], x, dy)), gpu_ms(step(lambda: LigerMXFP8LinearFunction.apply(x, w, None), [w], x, dy))
    print(f"  GPU-time only: bf16 {gb:.3f}ms mxfp8 {gm:.3f}ms ({gb/gm:.2f}x)", flush=True)
    print(f"linear {M}x{K}->{N}: fwd+bwd bf16 {tb:.3f}ms ({fl/tb/1e9:.0f} TF) mxfp8 {tm:.3f}ms ({fl/tm/1e9:.0f} TF) speedup {tb/tm:.2f}x | fwd {tf_b:.3f} vs {tf_m:.3f}ms", flush=True)

# ---- 4. SwiGLU MLP fwd+bwd and memory ----
for M, H, I in [(8192, 4096, 14336), (16384, 4096, 14336), (8192, 8192, 28672)]:
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ws = [(torch.randn(I, H, device=dev, dtype=torch.bfloat16)/H**0.5).requires_grad_() for _ in range(2)]
    wd = (torch.randn(H, I, device=dev, dtype=torch.bfloat16)/I**0.5).requires_grad_()
    dy = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    ps = ws + [wd]
    bf = lambda: F.linear(LigerSiLUMulFunction.apply(F.linear(x, ws[0]), F.linear(x, ws[1]), 1.0, 1.0), wd)
    mx = lambda: LigerMXFP8SwiGLUMLPFunction.apply(x, ws[0], ws[1], wd)
    tb = bench(step(bf, ps, x, dy)); tm = bench(step(mx, ps, x, dy))
    mems = []
    for f in (bf, mx):
        for p in ps: p.grad = None
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        y = f(); fwd_held = torch.cuda.memory_allocated() - base; y.backward(dy); torch.cuda.synchronize()
        mems.append((fwd_held/2**20, (torch.cuda.max_memory_allocated()-base)/2**20)); del y
    fl = 6*M*H*I*3
    gb, gm = gpu_ms(step(bf, ps, x, dy)), gpu_ms(step(mx, ps, x, dy))
    print(f"  MLP GPU-time only: bf16 {gb:.3f}ms mxfp8 {gm:.3f}ms ({gb/gm:.2f}x)", flush=True)
    print(f"mlp M={M} H={H} I={I}: bf16(liger swiglu) {tb:.3f}ms ({fl/tb/1e9:.0f} TF) mxfp8 {tm:.3f}ms ({fl/tm/1e9:.0f} TF) speedup {tb/tm:.2f}x | act mem held {mems[0][0]:.0f}->{mems[1][0]:.0f} MiB, peak {mems[0][1]:.0f}->{mems[1][1]:.0f} MiB", flush=True)

# ---- 5. torchao MXFP8 linear (if installed) ----
try:
    import torchao
    from torchao.quantization import quantize_
    from torchao.prototype.mx_formats import MXLinearConfig
    for M, K, N in [(8192, 4096, 14336), (8192, 14336, 4096)]:
        lin = torch.nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
        cfg = None
        for rec in ("mxfp8_cublas", "mxfp8_cublas_rceil"):
            try:
                cfg = MXLinearConfig.from_recipe_name(rec); break
            except Exception:
                pass
        seq = torch.nn.Sequential(lin); quantize_(seq, config=cfg)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True); dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
        ta = bench(step(lambda: seq(x), [lin.weight], x, dy))
        w = lin.weight.detach().clone().requires_grad_()
        tm = bench(step(lambda: LigerMXFP8LinearFunction.apply(x, w, None), [w], x, dy))
        print(f"vs torchao {torchao.__version__} ({rec}) linear {M}x{K}->{N}: torchao {ta:.3f}ms liger {tm:.3f}ms ({ta/tm:.2f}x)", flush=True)
except Exception as e:
    print(f"torchao comparison skipped: {type(e).__name__}: {str(e)[:200]}")

# ---- 6. kernel breakdown for one MLP step ----
from torch.profiler import profile, ProfilerActivity
M, H, I = 8192, 4096, 14336
x = torch.randn(M, H, device=dev, dtype=torch.bfloat16, requires_grad=True)
ws = [(torch.randn(I, H, device=dev, dtype=torch.bfloat16)/H**0.5).requires_grad_() for _ in range(2)]
wd = (torch.randn(H, I, device=dev, dtype=torch.bfloat16)/I**0.5).requires_grad_()
dy = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
run = step(lambda: LigerMXFP8SwiGLUMLPFunction.apply(x, ws[0], ws[1], wd), ws + [wd], x, dy)
for _ in range(3): run()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5): run()
    torch.cuda.synchronize()
agg = {}
for ev in prof.key_averages():
    if ev.device_type.name == "CUDA" or getattr(ev, "self_device_time_total", 0) > 0:
        agg[ev.key] = getattr(ev, "self_device_time_total", 0) / 5
tot = sum(agg.values())
print(f"MLP step GPU time {tot/1e3:.2f} ms; top kernels:")
for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:12]:
    print(f"  {v/1e3:7.3f} ms {100*v/tot:5.1f}%  {k[:110]}")
