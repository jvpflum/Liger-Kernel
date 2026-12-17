# Throwaway: which cuBLAS kernels do FP4 / FP8 / bf16 GEMMs pick, and how fast are they?
import torch
from torch.profiler import ProfilerActivity, profile

from liger_kernel.ops.nvfp4_linear import nvfp4_dequantize, quantize_nvfp4
from liger_kernel.ops.nvfp4_native import _fp4, prepare_native_weights, quantize_nvfp4_swizzled

dev = "cuda"
print("gpu", torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "torch", torch.__version__,
      "cuda", torch.version.cuda, "cublasLt", torch.backends.cuda.preferred_blas_library())
for M, K, N in [(8192, 5120, 25600), (8192, 4096, 14336), (8192, 14336, 4096), (16384, 8192, 8192)]:
    w = quantize_nvfp4(torch.randn(N, K, device=dev) * 0.02)
    wd = nvfp4_dequantize(*w)
    sw, *_ = prepare_native_weights(*w)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    xq, xs, _, _ = quantize_nvfp4_swizzled(x)
    a8 = x.to(torch.float8_e4m3fn)
    b8 = wd.to(torch.float8_e4m3fn)
    one = torch.ones((), device=dev)
    runs = {
        "fp4_bf16out": lambda: torch._scaled_mm(_fp4(xq), _fp4(w[0]).t(), xs, sw, out_dtype=torch.bfloat16),
        "fp4_fp32out": lambda: torch._scaled_mm(_fp4(xq), _fp4(w[0]).t(), xs, sw, out_dtype=torch.float32),
        "fp8_tensorwise": lambda: torch._scaled_mm(a8, b8.t(), one, one, out_dtype=torch.bfloat16),
        "bf16": lambda: x @ wd.t(),
    }
    flops = 2 * M * N * K
    for name, f in runs.items():
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                f()
            torch.cuda.synchronize()
        ev = [e for e in prof.events() if e.device_type.name == "CUDA"]
        tot = {}
        for e in ev:
            tot[e.name] = tot.get(e.name, 0) + e.device_time_total
        top = sorted(tot.items(), key=lambda kv: -kv[1])[:2]
        ms = sum(tot.values()) / 10 / 1000
        print(f"M={M} K={K} N={N} {name}: {ms:.4f} ms/iter GPU, {flops / ms / 1e9:.0f} TFLOPS | "
              + " | ".join(f"{n[:110]} {t / 10 / 1000:.4f}ms" for n, t in top), flush=True)
