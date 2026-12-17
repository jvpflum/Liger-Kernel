## Problem

`liger_kernel.backends.dispatch.dispatch()` is decorated with `@torch.compiler.disable` (since #1416). Every op that goes through the dispatcher is therefore a graph break under `torch.compile`, whatever impl it resolves to. That covers `liger_kernel.functional.*`, `LigerLayerNorm`, `liger_rotary_pos_emb` (so every patched Llama-family attention layer), `LigerCrossEntropyLoss`, and the inner CE call inside FLCE.

The breaks cost more than the host time of one call: each break splits the Inductor graph, which blocks fusion across it and stops CUDA graphs from covering the whole step.

## Measurements (RTX 5090, sm_120, torch 2.11 + Triton 3.6, bf16, fwd+bwd, median of 30)

Single ops, `torch.compile(f)` where `f = loss(op(x))`, at main b8acbbe vs. the prototype branch:

| op (shape) | breaks main → branch | compiled ms main → branch | compiled GPU ms main → branch |
|---|---|---|---|
| rms_norm (4096×4096) | 2 → 0 | 0.550 → 0.352 | 0.093 → 0.061 |
| layer_norm (4096×4096) | 2 → 0 | 0.719 → 0.421 | 0.097 → 0.065 |
| rope (2×32/8×2048×128) | 2 → 0 | 0.651 → 0.446 | 0.177 → 0.122 |
| layer_norm (8×4096) | 2 → 0 | 0.740 → 0.409 | 0.016 → 0.012 |
| rms_norm (8×4096) | 2 → 0 | 0.735 → 0.377 | 0.011 → 0.009 |

| softmax (4096×4096) | 2 → 0 | 0.50 → 0.38 | 0.086 → 0.086 |
| fused_add_rms_norm (4096×4096) | 2 → 0 | 0.70 → 0.52 | 0.233 → 0.195 |

8-layer Llama (hidden 2048, HF `LlamaForCausalLM` + `apply_liger_kernel_to_llama(rope, rms_norm, swiglu)`), compiled train step:

| case | breaks main → branch | graphs main → branch | compiled ms main → branch | eager ms |
|---|---|---|---|---|
| b1 s512, HF CE | **10 → 0** | **15 → 1** | **20.3 → 13.8** | 15.5-18.2 |
| b4 s2048, HF CE | **10 → 0** | **15 → 1** | 224.7 → 195.2 | ≈131 |
| b1 s512, Liger FLCE | 17 → 9 | 19 → 5 | 26.3 → 22.3 | ≈21 |
| b4 s2048, Liger FLCE | 17 → 9 | 19 → 5 | 246.5 → 199.0 | ≈128-148 |

With HF CE, the branch compiles the whole model into a single graph. At small shapes the compiled step is now faster than eager; on main it was slower. The 9 breaks left on the FLCE path don't come from the dispatcher: 6 come from `getattr(LigerFusedLinearCrossEntropyFunction, "supports_inner_impl_dispatch", False)` (transformers/functional.py:123), and 3 from `target_mask.sum().item()` (ops/fused_linear_cross_entropy.py:132). Those are separate small follow-ups. At s2048 compiled is still slower than eager on both main and the branch, which is a separate investigation (the in-place SwiGLU backward clones, #1330/#1793, are one suspect).

Ops that are *not* ready to be traced (every impl forced traceable). These stay behind the boundary:

| op | breaks if traced | why | compiled ms (boundary → traced) |
|---|---|---|---|
| cross_entropy | 7 | `Tensor.item()` | ≈ same |
| fused_linear_cross_entropy | 7 | `Tensor.item()` | 16.8 → 20.2 (slower) |
| jsd | 5 | `aten.equal` (data-dependent) | ≈ same |
| kl_div | 5 | `Tensor.item()` | ≈ same |
| swiglu (functional) | 0 | Inductor adds clone/copy kernels for the in-place bwd (#1330 / #1793) | 0.78 → 1.19 (slower) |
| geglu | — | Inductor: "leaf Variable ... used in an in-place operation" (same in-place bwd issue) | fails |

## Blackwell (B300, sm_103, CuTe DSL installed)

B300 SXM6, NGC 25.10 (torch 2.9, Triton 3.4), `nvidia-cutlass-dsl` installed. With CuTe DSL present, auto-select routes almost every op to `nvidia-cutedsl` (rms_norm, layer_norm, swiglu, geglu, rope, softmax, fused_add_rms_norm, kl_div, jsd, FLCE). Making `dispatch()` traceable doesn't help here, because those impls are opaque. Wrapping the kernels as `torch.library.custom_op`s does help. Prototype for `layer_norm` (branch jvpflum:perf/cutedsl-custom-ops, `liger::layer_norm_cutedsl_fwd/bwd` with `register_fake` + `register_autograd`; eager keeps the autograd Function):

| layer_norm (cutedsl) | breaks | compiled ms | compiled GPU ms |
|---|---|---|---|
| main, 4096×4096 | 2 | 0.382 | 0.081 |
| custom op, 4096×4096 | **0** | **0.283** | 0.079 |
| main, 8×4096 | 2 | 0.396 | 0.023 |
| custom op, 8×4096 | **0** | 0.276 | 0.023 |

`torch.library.opcheck` passes (bf16/fp32, with and without bias). `fullgraph=True` compile matches eager fwd+bwd. The cutedsl suites pass (176). Applying the same wrapper to rope, rms_norm, swiglu and softmax would remove the per-layer breaks that remain in a compiled Llama on Blackwell. Rope needs care because its kernels rotate q/k in place.

## Proposal

1. **Resolve at trace time.** Under `torch.compiler.is_compiling()`, `dispatch()` reads the inputs that pick an impl in traced code: `impl=`, `LIGER_KERNEL_IMPL_<OP>`, `LIGER_KERNEL_IMPL`, and the `set_impl` pin. Dynamo guards on those reads. It then resolves the impl name once through a `torch._dynamo.assume_constant_result` helper, because the resolver's locks and import probes aren't traceable. The registry only changes at import, so the name is a true constant for a given guard set.
2. **Opt-in tracing per impl.** `register_impl(..., compile_traceable=True)` marks an impl whose code Dynamo can trace with zero breaks and with no slowdown. Every other impl keeps today's behavior, behind a `torch.compiler.disable` trampoline. The branch turns it on for Triton `rms_norm`, `layer_norm`, `rope`, `softmax` and `fused_add_rms_norm` only. The default is off, so no impl gets worse.
3. **Follow-ups this unlocks:**
   - Remove the host syncs in CE/FLCE/KL (#1292 already targets the CE ones) and in JSD, then flip them on.
   - Flip on SwiGLU after #1793, and GeGLU after the same out-of-place bwd fix.
   - **CuTe DSL / cuTile impls on Hopper and Blackwell** need a different fix. With `cutlass` installed, B200/B300/GB300 route most ops to CuTe DSL (rank 10-40 < Triton 50), and Dynamo can't trace CuTe DSL host code. The proposal is to register those kernels as `torch.library.custom_op`s with `register_fake` + `register_autograd`, as Quack does (the vendored `_cute_lib` notes say that wrapper was dropped). The custom op then becomes a single opaque node in the graph, with no break. Start with layer_norm, rope and the inner CE (`cross_entropy_loss_and_grad`). These ops mutate or reuse input storage (rope rotates q/k in place; the bwd keeps transpose-view strides), so each fake needs `mutates_args` and the right strides.

## Caveat

On torch versions whose Dynamo doesn't guard `os.environ` reads (2.11 here; 2.16 does guard them), changing `LIGER_KERNEL_IMPL*` *after* a function has been compiled doesn't take effect until recompilation (`torch._dynamo.reset()`). `set_impl()` and `impl=` changes are guarded on every version.

## Prototype

Branch: jvpflum:perf/compile-traceable-dispatch (3 commits). Benchmark: `bench_compile_dispatch.py` on jvpflum:bench/compile-dispatch. Backend tests pass, plus 4 new CPU tests for compile behavior. 593 passed on the 5090 (rope/layer_norm/CE/JSD suites included).

Happy to open the PR if this direction works for you.
