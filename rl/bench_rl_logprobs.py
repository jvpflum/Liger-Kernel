"""Selected-token logprobs: Megatron native (project logits, vocab_parallel_selective_log_softmax)
vs Liger fused TP linear+CE. Single GPU (TP=1). Prints time and peak extra memory only."""
import os, sys, torch, torch.distributed as dist
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29533")
dist.init_process_group("nccl", rank=0, world_size=1)
from megatron.rl.rl_utils import vocab_parallel_selective_log_softmax
from liger_kernel.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyTPFunction as F
dev, dt = "cuda", torch.bfloat16
print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)

def native(h, w, y):
    logits = h @ w.t()
    return vocab_parallel_selective_log_softmax(logits, y, None, owns_logits=True)

def liger(h, w, y):
    return -F.apply(h, w, y, dist.group.WORLD)

def measure(fn, h, w, y, train):
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    def step():
        if train:
            out = fn(h, w, y); out.float().sum().backward(); h.grad = None; w.grad = None
        else:
            with torch.no_grad(): fn(h, w, y)
    step(); torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    for _ in range(2): step()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize(); s.record()
    for _ in range(5): step()
    e.record(); torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3): step()
        torch.cuda.synchronize()
    gpu = sum(ev.self_device_time_total for ev in prof.key_averages()) / 3 / 1000
    return s.elapsed_time(e) / 5, peak, gpu

H = int(os.environ.get("H", 4096)); V = int(os.environ.get("V", 151936))
for N in [int(x) for x in os.environ.get("NS", "4096,8192,16384").split(",")]:
    torch.manual_seed(0)
    h = (torch.randn(N, H, device=dev, dtype=dt) * 0.5).requires_grad_()
    w = (torch.randn(V, H, device=dev, dtype=dt) * 0.02).requires_grad_()
    y = torch.randint(V, (N,), device=dev)
    with torch.no_grad():
        a, b = native(h, w, y).float(), liger(h, w, y).float()
    err = (a - b).abs().max().item()
    for train in (False, True):
        for name, fn in (("native", native), ("liger", liger)):
            try:
                t, m, g = measure(fn, h, w, y, train)
                print(f"tokens={N:6d} H={H} V={V} {'train' if train else 'nograd'} {name:7s} wall {t:8.2f} ms  gpu {g:8.2f} ms  peak +{m:6.2f} GiB")
            except torch.OutOfMemoryError:
                print(f"tokens={N:6d} {'train' if train else 'nograd'} {name:7s} OOM"); torch.cuda.empty_cache()
    print(f"tokens={N:6d} max |native - liger| logprob = {err:.3g}")
    del h, w, y; torch.cuda.empty_cache()
dist.destroy_process_group()
