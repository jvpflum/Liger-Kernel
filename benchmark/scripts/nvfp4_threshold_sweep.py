# Throwaway: pick LIGER_NVFP4_FUSED_MAX_M. Not for the PR.
import os
import torch
import triton
from liger_kernel.ops.nvfp4_linear import nvfp4_linear_forward, nvfp4_linear_backward_dx, quantize_nvfp4

dev = "cuda"
shapes = [(4096, 14336), (14336, 4096), (2048, 6144), (5120, 25600)]  # (K, N): up/down proj style
Ms = [int(m) for m in os.environ.get("SWEEP_MS", "1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192").split(",")]
print("gpu", torch.cuda.get_device_name(), "cap", torch.cuda.get_device_capability())
print("K,N,M,fwd_fused,fwd_dq,fwd_bf16,bwd_fused,bwd_dq,bwd_bf16,fwd_gemv,bwd_gemv (ms; gemv only for M<=8)")
for K, N in shapes:
    w = quantize_nvfp4(torch.randn(N, K, device=dev) * 0.02)
    wd = None
    for M in Ms:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
        from liger_kernel.ops.nvfp4_linear import nvfp4_dequantize
        if wd is None:
            wd = nvfp4_dequantize(*w)
        t = lambda f: triton.testing.do_bench(f, warmup=10, rep=50)
        r = [t(lambda: nvfp4_linear_forward(x, *w, fused=True)), t(lambda: nvfp4_linear_forward(x, *w, fused=False)),
             t(lambda: x @ wd.t()),
             t(lambda: nvfp4_linear_backward_dx(dy, *w, fused=True)), t(lambda: nvfp4_linear_backward_dx(dy, *w, fused=False)),
             t(lambda: dy @ wd)]
        if M <= 8:
            os.environ["LIGER_NVFP4_GEMV_MAX_M"] = "8"
            r += [t(lambda: nvfp4_linear_forward(x, *w, fused=True)), t(lambda: nvfp4_linear_backward_dx(dy, *w, fused=True))]
            os.environ["LIGER_NVFP4_GEMV_MAX_M"] = "0"
        print(K, N, M, *[f"{v:.4f}" for v in r], flush=True)
