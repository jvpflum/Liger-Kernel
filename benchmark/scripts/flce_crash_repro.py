"""Isolate the B300 FLCE illegal memory access (Llama 8L, b4 s2048, H 2048, V 32000, bf16).

Each config runs in its own subprocess (an illegal access poisons the CUDA context).
Usage: python flce_crash_repro.py            # sweep
       python flce_crash_repro.py one BT H V PATH   # single config (used by the sweep)
PATH: hf  = transformers-style liger_fused_linear_cross_entropy (LigerFusedLinearCrossEntropyFunction)
      fn  = liger_kernel.functional.fused_linear_cross_entropy (dispatch)
      ce  = materialized logits + functional.cross_entropy (dispatch)
"""
import os, subprocess, sys

if len(sys.argv) > 1 and sys.argv[1] == "one":
    import torch
    BT, H, V, path = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    torch.manual_seed(0)
    x = torch.randn(BT, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
    y = torch.randint(0, V, (BT,), device="cuda")
    y[::7] = -100
    if path == "hf":
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy as f
        loss = f(x, w, y)
    elif path == "fn":
        import liger_kernel.functional as LF
        loss = LF.fused_linear_cross_entropy(x, w, y)[0]
    else:
        import liger_kernel.functional as LF
        loss = LF.cross_entropy(x @ w.t(), y)[0]
    loss = loss if loss.dim() == 0 else loss.mean()
    loss.backward()
    torch.cuda.synchronize()
    ref = torch.nn.functional.cross_entropy((x.float() @ w.float().t()), y, ignore_index=-100)
    print(f"OK loss={loss.item():.5f} ref={ref.item():.5f}")
    sys.exit(0)

configs = []
for path in ("hf", "fn", "ce"):
    for BT in (4096, 8192, 16384):
        configs.append((BT, 2048, 32000, path))
configs += [(8192, 4096, 128256, "hf"), (8191, 2048, 32000, "hf"), (8192, 2048, 32001, "hf")]
inner = "LIGER_KERNEL_IMPL_CROSS_ENTROPY_LOSS_AND_GRAD"
for impl in (None, "nvidia-triton"):
    for BT, H, V, path in configs:
        env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
        if impl:
            env[inner] = impl
            env["LIGER_KERNEL_IMPL_CROSS_ENTROPY"] = impl
            env["LIGER_KERNEL_IMPL_FUSED_LINEAR_CROSS_ENTROPY"] = impl
        r = subprocess.run([sys.executable, __file__, "one", str(BT), str(H), str(V), path], env=env,
                           capture_output=True, text=True, timeout=600)
        out = (r.stdout + r.stderr).strip().splitlines()
        last = [l for l in out if l.startswith("OK") or "Error" in l or "error" in l][-3:] or out[-3:]
        print(f"impl={impl or 'auto'} path={path} BT={BT} H={H} V={V} rc={r.returncode} :: " + " | ".join(last)[:400], flush=True)
        if r.returncode != 0:
            frames = [l for l in out if "liger_kernel" in l and "File" in l][-4:]
            for fr in frames:
                print("    ", fr.strip())
