## Summary

Implements the first half of #1871. `dispatch()` was wrapped in `@torch.compiler.disable`, so every dispatched op (`liger_kernel.functional.*`, `LigerLayerNorm`, `liger_rotary_pos_emb`, `LigerCrossEntropyLoss`, the inner CE of FLCE) was a graph break under `torch.compile`, whatever impl it resolved to.

- **Resolve at trace time.** Under `torch.compiler.is_compiling()`, `dispatch()` reads `impl=`, `LIGER_KERNEL_IMPL_<OP>`, `LIGER_KERNEL_IMPL` and the `set_impl` pin in traced code, so Dynamo guards on them. It then resolves the impl name once through a `torch._dynamo.assume_constant_result` helper, because the resolver's locks and import probes can't be traced. Eager calls go through the same `resolve_impl` path as before.
- **Opt-in tracing per impl.** `register_impl(..., compile_traceable=True)` lets Dynamo trace into an impl. The default is `False`, and those impls run behind a `torch.compiler.disable` trampoline, so behavior is unchanged for anything not opted in. This PR opts in the Triton `rms_norm`, `layer_norm`, `rope`, `softmax` and `fused_add_rms_norm` impls. Each of those compiles with zero breaks and runs faster compiled.

Left behind the boundary on purpose, because tracing them made things worse (numbers in #1871): CE, FLCE and KL (`Tensor.item()`), JSD (`aten.equal`), SwiGLU (slower until #1793) and GeGLU (in-place backward on a leaf).

## Details

- Caveat: on torch versions whose Dynamo doesn't guard `os.environ` reads (2.11 here; 2.16 does), changing `LIGER_KERNEL_IMPL*` after a function was compiled takes effect only after recompilation. `set_impl()` and `impl=` are guarded everywhere. The env test skips itself when Dynamo doesn't guard environ.
- The CuTe DSL / cuTile impls stay opaque here. A follow-up PR wraps them as `torch.library` custom ops (layer_norm first).

## Testing Done

RTX 5090 (sm_120), torch 2.11 + Triton 3.6, bf16, fwd+bwd, main b8acbbe vs this branch:

| case | graph breaks | compiled ms |
|---|---|---|
| rms_norm 4096×4096 | 2 → 0 | 0.55 → 0.35 |
| layer_norm 4096×4096 | 2 → 0 | 0.72 → 0.42 |
| rope 2×32/8×2048×128 | 2 → 0 | 0.65 → 0.45 |
| softmax 4096×4096 | 2 → 0 | 0.50 → 0.38 |
| fused_add_rms_norm 4096×4096 | 2 → 0 | 0.70 → 0.52 |
| 8-layer Llama (HF CE), b1 s512 | 10 → 0 (15 graphs → 1) | 20.3 → 13.8 |

- Hardware Type: RTX 5090 (sm_120); B300 (sm_103) for the backend/cutedsl suites
- [x] `test/backends` (+4 new CPU tests in `test/backends/test_dispatch_compile.py`); on the 5090: `test/backends`, `test/transformers/test_rope.py`, `test_layer_norm.py`, `test_cross_entropy.py`, `test_jsd.py` (593 passed)
- [x] ruff check / format on the changed files
- [ ] `make test-convergence` (not run)
