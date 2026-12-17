# Throwaway: per-kernel GPU time of one native NVFP4 forward and input-gradient call.
import torch
from torch.profiler import ProfilerActivity, profile

from liger_kernel.ops.nvfp4_linear import quantize_nvfp4
from liger_kernel.ops.nvfp4_native import native_nvfp4_linear_backward_dx, native_nvfp4_linear_forward, prepare_native_weights

dev = "cuda"
for M, K, N in [(8192, 4096, 14336), (8192, 14336, 4096), (8192, 5120, 25600), (1024, 4096, 14336), (16, 4096, 14336)]:
    w = quantize_nvfp4(torch.randn(N, K, device=dev) * 0.02)
    sw, wtq, wts, wtg = prepare_native_weights(*w)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
    for name, f in [("fwd", lambda: native_nvfp4_linear_forward(x, w[0], sw, w[2])),
                    ("dx", lambda: native_nvfp4_linear_backward_dx(dy, wtq, wts, wtg))]:
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(10):
                f()
            torch.cuda.synchronize()
        tot = {}
        for e in prof.events():
            if e.device_type.name == "CUDA":
                tot[e.name] = tot.get(e.name, 0) + e.device_time_total
        gpu = sum(tot.values()) / 10 / 1000
        cpu = prof.profiler.self_cpu_time_total / 10 / 1000 if hasattr(prof, "profiler") else float("nan")
        print(f"M={M} K={K} N={N} {name}: GPU {gpu:.4f} ms/call, host {cpu:.4f} ms/call | "
              + " | ".join(f"{n[:70]} {t / 10 / 1000:.4f}" for n, t in sorted(tot.items(), key=lambda kv: -kv[1])[:6]),
              flush=True)
