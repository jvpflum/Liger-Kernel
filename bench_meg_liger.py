"""Bench Megatron-LM #9902 (Liger SwiGLU) and #9903 (Liger paired RoPE) vs Megatron native/TE.
Run with megatron (PR branch) and liger src on PYTHONPATH. Prints timings only (no tensors saved)."""
import sys, torch, torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"; dt = torch.bfloat16
print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)

def bench(fn, iters=50, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000  # us

def gpu_us(fn, iters=20, warm=5):
    """Summed device-kernel time per iteration (immune to slow-host launch gaps)."""
    from torch.profiler import profile, ProfilerActivity
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters): fn()
        torch.cuda.synchronize()
    tot = sum(e.self_device_time_total for e in prof.key_averages())
    return tot / iters

def peak(fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    fn(); torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20

mode = sys.argv[1] if len(sys.argv) > 1 else "all"

if mode in ("all", "swiglu"):
    from megatron.core.fusions import fused_bias_swiglu as fbs
    impls = {}
    impls["native_triton"] = lambda x: fbs.bias_swiglu_impl(x, None)
    def native_compile(x):
        sh = x.shape; y = fbs.SwiGLUFunction.apply(x.view(-1, sh[-1]), False, False, None, None, None)
        return y.view(*sh[:-1], -1)
    impls["native_compile"] = native_compile
    try:
        from megatron.core.ops.activation.backends import select_dense_swiglu
        impls["liger(#9902)"] = select_dense_swiglu("liger")
    except Exception as ex: print("liger swiglu unavailable:", ex)
    try:
        import transformer_engine.pytorch as te
        op = te.ops.SwiGLU()
        impls["te_ops"] = lambda x: op(x)
    except Exception as ex: print("TE swiglu unavailable:", repr(ex)[:120])
    print("\n== SwiGLU fwd+bwd, bf16, input [S,B,2F] (time us | extra peak MiB | max err vs fp32 fwd / dx)")
    for S, B, F_ in [(4096, 2, 7168), (4096, 2, 14336), (8192, 1, 28672), (16384, 1, 14336)]:
        x0 = torch.randn(S, B, 2 * F_, device=dev, dtype=dt)
        dy = torch.randn(S, B, F_, device=dev, dtype=dt)
        xf = x0.float().requires_grad_(); a, b = xf.chunk(2, -1); ref = F.silu(a) * b
        ref_dx, = torch.autograd.grad(ref, xf, dy.float())
        for name, f in impls.items():
            x = x0.clone().requires_grad_()
            def step():
                y = f(x if name != "te_ops" else x, *([] if name == "te_ops" else [None])) if name.startswith("liger") else f(x)
                y.backward(dy); x.grad = None
                return y
            try:
                if name.startswith("liger"):
                    fn = lambda: (lambda y: (y.backward(dy), setattr(x, "grad", None)))(f(x, None))
                else:
                    fn = lambda: (lambda y: (y.backward(dy), setattr(x, "grad", None)))(f(x))
                t = bench(fn); m = peak(fn); g = gpu_us(fn)
                y = f(x, None) if name.startswith("liger") else f(x)
                dx, = torch.autograd.grad(y, x, dy)
                e1 = (y.float() - ref).abs().max().item(); e2 = (dx.float() - ref_dx).abs().max().item()
                fwd = bench(lambda: f(x.detach(), None) if name.startswith("liger") else f(x.detach()))
                print(f"S={S:6d} B={B} F={F_:6d} {name:16s} gpu {g:8.1f}us fb {t:8.1f}us  fwd {fwd:7.1f}us  peak {m:7.1f}MiB  err {e1:.3g}/{e2:.3g}")
            except Exception as ex:
                print(f"S={S} F={F_} {name}: FAILED {repr(ex)[:160]}")
        del x0, dy, xf, ref, ref_dx; torch.cuda.empty_cache()

if mode in ("all", "rope"):
    from megatron.core.models.common.embeddings import rope_utils as ru
    from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
    impls = {"native_unfused": lambda q, k, fr: (_apply_rotary_pos_emb_bshd(q, fr), _apply_rotary_pos_emb_bshd(k, fr))}
    if getattr(ru, "fused_apply_rotary_pos_emb", None) is not None:
        fa = ru.fused_apply_rotary_pos_emb
        impls["native_te_fused"] = lambda q, k, fr: (fa(q, fr), fa(k, fr))
    else: print("TE fused RoPE unavailable")
    try:
        from megatron.core.ops.attention.rope.backends import select_paired_rope
        lr = select_paired_rope(True)
        impls["liger(#9903)"] = lambda q, k, fr: lr(q, k, fr, 1.0)
    except Exception as ex: print("liger rope unavailable:", ex)
    try:
        from liger_kernel.ops.rope import LigerStridedRopeFunction as LSR
        def strided(q, k, fr):
            ang = fr[:, 0, 0, : fr.size(-1) // 2].float()
            return LSR.apply(q, k, ang.cos(), ang.sin(), fr.size(-1), 0)
        impls["liger_strided"] = strided
    except Exception as ex: print("liger strided rope unavailable:", ex)
    print("\n== RoPE fwd+bwd on q,k views of one QKV tensor, bf16 [S,B,H,D] (time us | extra peak MiB | max err)")
    for S, B, H, Hkv, D in [(4096, 2, 32, 8, 128), (8192, 1, 64, 8, 128), (16384, 1, 32, 8, 128), (4096, 4, 32, 32, 128)]:
        qkv0 = torch.randn(S, B, H + 2 * Hkv, D, device=dev, dtype=dt)
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device=dev).float() / D))
        ang = torch.outer(torch.arange(S, device=dev).float(), inv)
        fr = torch.cat([ang, ang], -1)[:, None, None, :]
        gq = torch.randn(S, B, H, D, device=dev, dtype=dt); gk = torch.randn(S, B, Hkv, D, device=dev, dtype=dt)
        xf = qkv0.float().requires_grad_(); qf, kf, _ = xf.split([H, Hkv, Hkv], 2)
        rq, rk = _apply_rotary_pos_emb_bshd(qf, fr), _apply_rotary_pos_emb_bshd(kf, fr)
        rdx, = torch.autograd.grad((rq, rk), xf, (gq.float(), gk.float()))
        for name, f in impls.items():
            qkv = qkv0.clone().requires_grad_()
            def fn():
                q, k, _ = qkv.split([H, Hkv, Hkv], 2)
                oq, ok = f(q, k, fr); torch.autograd.backward((oq, ok), (gq, gk)); qkv.grad = None
            try:
                t = bench(fn); m = peak(fn); g = gpu_us(fn)
                def fw():
                    with torch.no_grad():
                        q, k, _ = qkv.split([H, Hkv, Hkv], 2); f(q, k, fr)
                fwd = bench(fw)
                q, k, _ = qkv.split([H, Hkv, Hkv], 2); oq, ok = f(q, k, fr)
                dx, = torch.autograd.grad((oq, ok), qkv, (gq, gk))
                e1 = max((oq.float() - rq).abs().max().item(), (ok.float() - rk).abs().max().item())
                e2 = (dx.float() - rdx).abs().max().item()
                print(f"S={S:6d} B={B} H={H:3d}/{Hkv:2d} {name:16s} gpu {g:8.1f}us fb {t:8.1f}us  fwd {fwd:7.1f}us  peak {m:7.1f}MiB  err {e1:.3g}/{e2:.3g}")
            except Exception as ex:
                print(f"S={S} {name}: FAILED {repr(ex)[:160]}")
        del qkv0, xf, rq, rk, rdx; torch.cuda.empty_cache()
    # Liger kernel alone on pre-laid BHSD tensors: the adapter's copy overhead is the gap to this.
    try:
        from liger_kernel.ops.rope import LigerRopeFunction
        S, B, H, Hkv, D = 4096, 2, 32, 8, 128
        q = torch.randn(B, H, S, D, device=dev, dtype=dt); k = torch.randn(B, Hkv, S, D, device=dev, dtype=dt)
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device=dev).float() / D)); ang = torch.outer(torch.arange(S, device=dev).float(), inv)
        cos, sin = torch.cat([ang.cos()] * 2, -1).to(dt), torch.cat([ang.sin()] * 2, -1).to(dt)
        with torch.no_grad():
            t = bench(lambda: LigerRopeFunction.apply(q, k, cos, sin, None, 1))
        print(f"liger kernel alone (BHSD, in place, fwd only) S={S} B={B}: {t:.1f}us")
    except Exception as ex: print("raw liger rope:", repr(ex)[:200])
