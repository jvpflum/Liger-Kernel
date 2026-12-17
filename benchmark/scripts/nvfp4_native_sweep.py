# Throwaway: native NVFP4 (W4A4) vs W4A16 vs FP8 vs bf16 on sm_100/103. Not for the PR.
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_nvfp4_linear import _FP8Linear  # noqa: E402

from liger_kernel.ops.nvfp4_linear import nvfp4_dequantize, quantize_nvfp4  # noqa: E402
from liger_kernel.ops.nvfp4_native import (  # noqa: E402
    native_nvfp4_linear_backward_dx, native_nvfp4_linear_forward, prepare_native_weights, quantize_nvfp4_swizzled)

dev = "cuda"


def _bwd_fp8(dy, fp8):
    from benchmark_nvfp4_linear import _to_fp8

    q, s = _to_fp8(dy)
    return q, fp8.wt_fp8.t(), s, fp8.wt_scale, None, None, torch.bfloat16
shapes = [(4096, 14336), (14336, 4096), (2048, 6144), (5120, 25600)]
Ms = [int(m) for m in os.environ.get("SWEEP_MS", "1,16,64,256,1024,2048,4096,8192").split(",")]
print("gpu", torch.cuda.get_device_name(), "cap", torch.cuda.get_device_capability())
print("K N M | fwd: native quant_only fp8 bf16 | bwd: native fp8 bf16 | rel_err fwd native vs bf16 (ms)")
t = lambda f: triton.testing.do_bench(f, warmup=10, rep=50)
for K, N in shapes:
    w = quantize_nvfp4(torch.randn(N, K, device=dev) * 0.02)
    wd = nvfp4_dequantize(*w)
    sw, wtq, wts, wtg = prepare_native_weights(*w)
    fp8 = _FP8Linear(wd.float())
    for M in Ms:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
        y = native_nvfp4_linear_forward(x, w[0], sw, w[2])
        ref = x @ wd.t()
        err = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
        r = [
            t(lambda: native_nvfp4_linear_forward(x, w[0], sw, w[2])),
            t(lambda: quantize_nvfp4_swizzled(x)),
            t(lambda: fp8(x)),
            t(lambda: x @ wd.t()),
            t(lambda: native_nvfp4_linear_backward_dx(dy, wtq, wts, wtg)),
            t(lambda: torch._scaled_mm(*_bwd_fp8(dy, fp8))),
            t(lambda: dy @ wd),
        ]
        print(K, N, M, *[f"{v:.4f}" for v in r], f"{err:.4f}", flush=True)
