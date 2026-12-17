## Summary

Second half of #1871, stacked on #PR1. **Only the last commit is new here**; the first three are #PR1.

On Hopper/Blackwell with `nvidia-cutlass-dsl` installed, auto-select routes most ops to `nvidia-cutedsl`. Dynamo can't trace CuTe DSL host code, so even with a traceable dispatcher those impls are a graph break per call. This PR wraps the CuTe DSL `layer_norm` kernels as `torch.library` custom ops (`liger::layer_norm_cutedsl_fwd` / `liger::layer_norm_cutedsl_bwd`), with `register_fake` and `register_autograd`, and uses them only under `torch.compile`. Eager keeps the existing autograd Function, which has lower host overhead. The impl is registered `compile_traceable=True`, so the wrapper's Python (shape checks, Triton fallback) is traced and the kernels show up as single opaque nodes in the graph. This is the same approach Quack takes; the vendored `_cute_lib` notes say its custom-op wrapper was dropped here.

If this shape looks right, the same pattern applies to rope (its kernels rotate q/k in place, so it needs `mutates_args` and stride-correct fakes), rms_norm, swiglu and softmax. Those would remove the per-layer breaks a compiled Llama still has on Blackwell.

## Testing Done

B300 SXM6 (sm_103), NGC 25.10 (torch 2.9, Triton 3.4), cutlass-dsl installed, bf16 fwd+bwd:

| cutedsl layer_norm | graph breaks | compiled ms | compiled GPU ms |
|---|---|---|---|
| main, 4096×4096 | 2 | 0.382 | 0.081 |
| this PR, 4096×4096 | **0** | **0.283** | 0.079 |
| main, 8×4096 | 2 | 0.396 | 0.023 |
| this PR, 8×4096 | **0** | 0.276 | 0.023 |

- Hardware Type: B300 SXM6 (sm_103)
- [x] new `test/cutedsl/test_compile_custom_ops.py`: `torch.library.opcheck` (bf16/fp32, with/without bias) and a `fullgraph=True` compile that matches eager fwd+bwd; with `test/backends`: 82 passed
- [x] `test/cutedsl/test_gap_ops.py`, `test/transformers/test_layer_norm.py`, `test/transformers/test_rope.py`: 176 passed
- [x] ruff check / format on the changed files
- [ ] `make test-convergence` (not run)
