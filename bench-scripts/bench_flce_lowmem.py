"""Benchmark default FLCE vs accum_dtype=fp32 vs low_memory on one GPU.

Reports fwd+bwd time, peak memory above inputs, the memory held between
forward and backward, and bf16 dW / dX relative error vs an fp32 reference.
"""
import argparse
import gc
import json

import torch

from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy as flce

p = argparse.ArgumentParser()
p.add_argument("--shapes", default="8192x4096x151936,16384x4096x151936,8192x4096x128256,32768x2048x151936,8192x8192x262144")
p.add_argument("--iters", type=int, default=10)
p.add_argument("--cmc", default="1,4")
args = p.parse_args()

dev = "cuda"
print(json.dumps({"gpu": torch.cuda.get_device_name(), "cc": torch.cuda.get_device_capability(), "torch": torch.__version__}))


def run(BT, H, V, kw, x, w, y, measure_err=None):
    gc.collect()
    torch.cuda.empty_cache()
    a = x.clone().requires_grad_()
    b = w.clone().requires_grad_()
    torch.cuda.synchronize()
    # warmup
    flce(a, b, y, **kw).backward()
    a.grad = b.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss = flce(a, b, y, **kw)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    err = None
    if measure_err is not None:
        gx, gw = measure_err
        err = (
            ((b.grad.float() - gw).norm() / gw.norm()).item(),
            ((a.grad.float() - gx).norm() / gx.norm()).item(),
        )
    a.grad = b.grad = None
    del loss
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(args.iters):
        s.record()
        flce(a, b, y, **kw).backward()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
        a.grad = b.grad = None
    times.sort()
    return times[len(times) // 2], held / 2**30, peak / 2**30, err


for shape in args.shapes.split(","):
    BT, H, V = map(int, shape.split("x"))
    torch.manual_seed(0)
    x = torch.randn(BT, H, device=dev, dtype=torch.bfloat16)
    w = (torch.randn(V, H, device=dev) * H**-0.5).to(torch.bfloat16)
    y = torch.randint(0, V, (BT,), device=dev)
    y[::10] = -100
    # fp32 reference grads from the same bf16 operands, chunked to bound memory
    ref = None
    try:
        xr = x.float().requires_grad_()
        wr = w.float().requires_grad_()
        n = (y != -100).sum()
        gx = torch.zeros_like(xr)
        gw = torch.zeros_like(wr)
        step = max(1, (1 << 28) // V)
        for i in range(0, BT, step):
            xi = xr[i : i + step].detach().requires_grad_()
            l = torch.nn.functional.cross_entropy(xi @ wr.t(), y[i : i + step], ignore_index=-100, reduction="sum") / n
            g = torch.autograd.grad(l, (xi, wr))
            gx[i : i + step] = g[0]
            gw += g[1]
            del l, g
        ref = (gx, gw)
        del xr, wr
    except torch.OutOfMemoryError:
        ref = None
    gc.collect()
    torch.cuda.empty_cache()
    configs = [("default", {}), ("default_accum_fp32", {"accum_dtype": torch.float32})]
    for c in args.cmc.split(","):
        configs.append((f"low_memory_cmc{c}", {"low_memory": True, "chunk_mem_const": int(c)}))
    for name, kw in configs:
        try:
            ms, held, peak, err = run(BT, H, V, kw, x, w, y, ref)
            print(json.dumps({"BT": BT, "H": H, "V": V, "impl": name, "ms": round(ms, 2), "held_GiB": round(held, 3),
                              "peak_GiB": round(peak, 3), "dW_rel_err": err and f"{err[0]:.3e}", "dX_rel_err": err and f"{err[1]:.3e}"}), flush=True)
        except torch.OutOfMemoryError:
            print(json.dumps({"BT": BT, "H": H, "V": V, "impl": name, "oom": True}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    del ref, x, w, y
    gc.collect()
    torch.cuda.empty_cache()
