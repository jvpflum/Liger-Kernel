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
    def unfused_b():
        s = torch.sigmoid(g.float()); dg = (dh.float()*u.float()*(s + g.float()*s*(1-s))).bfloat16(); du = (dh.float()*g.float()*s).bfloat16()
        mxfp8_quantize(dg); mxfp8_quantize(du)
    t_ub = bench(unfused_b)
    print(f"swiglu->fp8 {M}x{I}: fwd fused {t_f*1e3:.0f}us vs liger-swiglu+cast {t_ul*1e3:.0f}us (torch+cast {t_u*1e3:.0f}us) | bwd fused {t_bf*1e3:.0f}us vs unfused {t_ub*1e3:.0f}us", flush=True)

if not mxfp8_supported():
    print("no MX GEMM on this device; stopping"); sys.exit(0)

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
    print(f"mlp M={M} H={H} I={I}: bf16(liger swiglu) {tb:.3f}ms ({fl/tb/1e9:.0f} TF) mxfp8 {tm:.3f}ms ({fl/tm/1e9:.0f} TF) speedup {tb/tm:.2f}x | act mem held {mems[0][0]:.0f}->{mems[1][0]:.0f} MiB, peak {mems[0][1]:.0f}->{mems[1][1]:.0f} MiB", flush=True)
