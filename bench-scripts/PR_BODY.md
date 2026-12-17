## Summary

Adds an opt-in `low_memory=True` mode to `LigerFusedLinearCrossEntropyLoss` / `liger_fused_linear_cross_entropy` that addresses two long-standing FLCE asks:

- **#533**: nothing of size `V x H` is kept between forward and backward. Forward saves only the per-token log-sum-exp (`BT` floats). The default path keeps `grad_weight` (and `grad_input`) alive from forward to backward.
- **#512**: with bf16/fp16 weights, `grad_weight` is accumulated in fp32 and rounded to the parameter dtype **once**, without the `V x H` fp32 buffer that `accum_dtype=torch.float32` needs. The default path rounds `grad_weight` once per token chunk.

### How it works

- **Forward** tiles the **vocabulary**, not the tokens. Each tile is `X @ W[v0:v1].T` (a cuBLAS GEMM in the input dtype, the same rounding as an eager `lm_head`). A small Triton kernel folds the tile into a running max and sum-exp per row and picks up the target logit. Only `lse` is saved.
- **Backward** recomputes each logits tile and a second Triton kernel overwrites it in place with `dlogits`. That covers softmax, ignore_index, label smoothing, z-loss, the softcap chain rule and the upstream grad, including per-token `grad_output` for `reduction="none"`. Then:
  - `grad_weight[v0:v1] = dlogits.T @ X` is **one GEMM over all BT tokens**, so the reduction runs in fp32 inside the GEMM and rounds once on store.
  - `grad_input += dlogits @ W[v0:v1]` accumulates in an fp32 `BT x H` buffer (`addmm(out_dtype=float32)` on torch >= 2.8) that exists only inside backward.
- The tile width is `chunk_mem_const * H`, so the transient logits stay within the same `~chunk_mem_const * BT * H` budget as the default path.
- The mean divisor stays on device, so forward has no `.item()` host sync.

The cost is one extra `BT x H x V` GEMM (the logits recompute, four GEMMs instead of three). In practice the bigger GEMMs win that back at moderate BT (numbers below).

Supported: `ignore_index`, `reduction` mean/sum/none, `label_smoothing`, `lse_square_scale` with `return_z_loss`, `softcap`, `bias`, `chunk_mem_const`. Not supported yet (these raise `NotImplementedError`): `ce_weight`, `use_token_scaling`, `return_token_accuracy`, `return_predicted_tokens`. The default path is unchanged.

## Results

bf16, `ignore_index` on 10% of tokens, fwd+bwd median of 10. **held** = memory still allocated after forward, before backward. **peak** = peak above inputs. Errors are relative L2 against an fp32 reference computed from the same bf16 operands. Script: [`bench_flce_lowmem.py`](https://github.com/jvpflum/Liger-Kernel/blob/bench/flce-low-memory/bench-scripts/bench_flce_lowmem.py).

**B200** (torch 2.15 NGC 26.10, Triton 3.8, TF32 off)

| BT x H x V | impl | ms | held GiB | peak GiB | dW rel err |
|---|---|---|---|---|---|
| 8192 x 4096 x 151936 | default | 37.03 | 1.22 | 1.33 | 2.60e-3 |
| | default, accum fp32 | 50.70 | 1.22 | 3.54 | 2.37e-3 |
| | **low_memory** (cmc 1) | **31.76** | **0** | 1.41 | 2.37e-3 |
| 16384 x 4096 x 151936 | default | 59.78 | 1.29 | 1.46 | 2.84e-3 |
| | default, accum fp32 | 70.89 | 1.29 | 3.60 | 2.31e-3 |
| | **low_memory** (cmc 4) | 61.84 | **0** | 2.04 | 2.33e-3 |
| 8192 x 4096 x 128256 | default | 31.41 | 1.04 | 1.13 | 2.68e-3 |
| | default, accum fp32 | 43.03 | 1.04 | 3.00 | 2.36e-3 |
| | **low_memory** (cmc 1) | **27.34** | **0** | 1.23 | 2.37e-3 |
| 32768 x 2048 x 151936 | default | 63.58 | 0.71 | 0.88 | 3.81e-3 |
| | default, accum fp32 | 75.85 | 0.71 | 1.87 | 2.28e-3 |
| | **low_memory** (cmc 4) | 66.20 | **0** | 1.46 | 2.31e-3 |
| 8192 x 8192 x 262144 | default | 125.58 | 4.13 | 4.28 | 2.45e-3 |
| | default, accum fp32 | 172.91 | 4.13 | 12.13 | 2.37e-3 |
| | **low_memory** (cmc 1) | **108.91** | **0** | 4.50 | 2.38e-3 |

**B300** (sm_103) shows the same picture. At 8192 x 4096 x 151936: default 34.88 ms, accum fp32 47.64 ms, low_memory 31.97 ms (30.65 at cmc 4). At 8192 x 8192 x 262144: 118.45 / 161.19 / 107.54 ms. At 16384 and 32768 tokens low_memory is 3-6% slower than default with cmc 4.

Takeaways:
- Against `accum_dtype=torch.float32`, the current fix for #512, low_memory gives **the same dW accuracy, 1.15-1.6x faster, with 1.3-2.7x lower peak and no held memory**.
- Against the default (bf16 accumulation), dW error drops by up to 40% (3.81e-3 to 2.31e-3 at 32k tokens; the error grows with the number of chunks). It is 15-17% faster at 8k tokens. At 16-32k tokens it is 3-4% slower with `chunk_mem_const=4` (8-13% with the default 1). The memory held across the rest of the backward pass drops from `V x H` to 0.
- dX error is equal or slightly lower on every shape.

## Tests

- New `test/transformers/test_fused_linear_cross_entropy_low_mem.py`. It checks fp32 and bf16 against a torch reference across reductions, bias, z-loss, label smoothing, softcap, multi-tile and ragged vocab, `chunk_mem_const`, all-ignored batches and unsupported options. It also asserts that no vocab-sized tensor is saved for backward, and on CUDA that bf16 dW error is no worse than fp32 accumulation and better than bf16 accumulation.
- B200: 152 passed (new), 147 passed (existing FLCE tests, unchanged). B300: same. 
- Benchmark: added a `liger-low-mem` provider to `benchmark/scripts/benchmark_fused_linear_cross_entropy.py`.

Closes #533. Addresses #512.
