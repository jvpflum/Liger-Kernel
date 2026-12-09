- [ ] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds an opt-in `rl_logprobs_impl="liger"` that computes Megatron-RL's selected-token log-probabilities with Liger-Kernel's tensor-parallel fused linear cross entropy, so the `[tokens, vocab / tp]` logits and their gradient are never stored.

## Issue tracking

Linked issue: Related to #6700

## Details

- `megatron/core/ops/loss/liger_selected_logprobs.py`: a GPT `output_processor` that takes the final hidden states and the output layer's vocabulary shard and returns `log p(label)` as `[b, s]`. It handles sequence parallelism (gather with `tensor_parallel_output_grad=False`, since Liger returns a TP-reduced input gradient) and tied embeddings. It rejects MuP output scaling and a biased output layer. Liger is loaded via `megatron.core.ops._backends.require` (liger-kernel>=0.8.6), so nothing changes when it is not installed.
- On bf16 Hopper/Blackwell with `liger-cute-kernels` installed, Liger runs a native CUTLASS + NVSHMEM kernel. That kernel needs its workspace sized once, collectively, so `configure_liger_selected_logprobs(...)` is called at RL setup (after the communicator warmup) for one training micro-batch; larger calls run in capacity-sized chunks. Without `liger-cute-kernels`, Liger uses its chunked torch fallback and no setup is needed.
- `RLConfig.rl_logprobs_impl: Literal["native", "liger"] = "native"`, and `get_logprobs` passes the output processor when it is `liger`. CP and the `[:, :-1]` slicing are unchanged.

## Results

H=4096, V=151936 (Qwen-sized), bf16, NGC 26.10. GPU time in ms, with extra peak memory in parentheses.

| | tokens | no-grad native | no-grad liger | train native | train liger |
|---|---|---|---|---|---|
| H100, TP=1 | 4k | 12.1 (1.9 GiB) | 7.6 (0.0) | 38.1 (2.4) | 29.9 (1.2) |
| H100, TP=1 | 32k | 100.2 (10.0) | 62.6 (0.0) | 318.3 (10.7) | 253.8 (1.4) |
| B200, TP=1 | 4k | 6.5 (1.9) | 3.6 (0.0) | 21.5 (2.4) | 15.6 (1.2) |
| B200, TP=1 | 32k | 55.1 (10.0) | 36.9 (0.0) | 183.7 (10.7) | 140.2 (1.4) |

TP=2 at 16k tokens (CUDA-event ms): H100 no-grad 16.7 vs 25.0, train 70.7 vs 79.5. B200 no-grad 9.1 vs 14.3, train 35.5 vs 43.4.
Against an fp32 reference, the Liger logprob error is 0.001 and the native bf16-logits path's is 0.035; input-gradient error is the same.
Without `liger-cute-kernels` (torch fallback), memory is still flat (1.2 GiB no-grad at 32k), but it is about 20-50% slower than Megatron's path (H100 and RTX 5090), so the native kernel is the recommended setup.

## Testing

`tests/unit_tests/ops/test_liger_selected_logprobs.py`, 8 tests, all pass on 2x H100 with `torch.distributed.run --nproc_per_node 2`:
- logprobs and every parameter gradient match `vocab_parallel_selective_log_softmax` for TP=1, TP=1 tied, TP=2, TP=2+SP and TP=2+SP tied, in fp32 (the tolerance widens when cuBLAS TF32 is forced, as in NGC images), plus a bf16 no-grad check;
- the native path at TP=2 with 384 tokens through a 128-token capacity (three chunks) against an fp32 reference;
- a clear ImportError when Liger is missing, and MuP rejection.

## Code provenance

No copied code.

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [ ] If this PR adds or changes a GPU kernel (...), I have added or updated its bit-exact determinism test and registered it in `tests/unit_tests/determinism/kernels/manifest.py`. The path is opt-in and dispatches to an external library; happy to add a determinism entry if maintainers want one.
- [x] I have added proper typing to my code
- [x] I have added relevant documentation (the `rl_logprobs_impl` config docstring and module docstrings)
- [x] I have run the autoformatter on my PR (black, isort, ruff, pylint clean)
