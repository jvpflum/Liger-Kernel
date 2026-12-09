# Megatron x Liger: H100 and B200 validation (Dec 9, 2026)

Runpod, NGC nvcr.io/nvidia/pytorch:26.10-py3 (torch 2.15, TE 2.20), 2x H100 80GB SXM and 2x B200.
Timings are GPU kernel time from torch.profiler (the pod CPUs are slow, so wall time is launch-bound).
Cost: about $30 (H100x2 $8.78/hr and B200x2 $17.98/hr, about 66 min each). Both pods deleted. Balance now $104.96.

## 1. Strided RoPE (linkedin/Liger-Kernel#1801, 80fda27), fwd+bwd on Q/K views of one QKV tensor, bf16

GPU us | TE fused | #9903 Liger (clones) | Liger strided | strided vs TE
---|---|---|---|---
H100 S=4k B=2 H=32/8 | 257 | 678 | 198 | 1.30x faster
H100 S=8k B=1 H=64/8 | 420 | 636 | 337 | 1.25x
H100 S=16k B=1 H=32/8 | 495 | 724 | 393 | 1.26x
H100 S=4k B=4 H=32/32 | 864 | 2223 | 690 | 1.25x
B200 S=4k B=2 H=32/8 | 184 | 651 | 98 | 1.88x
B200 S=8k B=1 H=64/8 | 296 | 390 | 159 | 1.86x
B200 S=16k B=1 H=32/8 | 354 | 442 | 192 | 1.85x
B200 S=4k B=4 H=32/32 | 578 | 2143 | 318 | 1.82x

Max error equals TE (0.0156, fp32-exact rounding); #9903's path is 0.035.

## 2. SwiGLU fp32 product (jvpflum:megatron/swiglu-fp32-product, 1efda96)

Parity with Megatron native Triton and TE ops on both GPUs (within about 5%), same error as native.
torch.compile native is 2-8x slower. Liger SwiGLU is not a speed win in Megatron; the PR is about accuracy.

## 3. Megatron-RL fused selected-token logprobs (patch in rl/megatron_liger_rl_logprobs.patch)

Unit tests: 7/7 pass at TP=2 (TP1, TP1 tied, TP2, TP2+SP, TP2+SP tied) on H100, with TF32 both on and off.
The first run failed because NGC images set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 (embedding grad off by 1.9e-4).
The test now widens its fp32 tolerance when TF32 is forced (atol 1e-3, rtol 2e-2), otherwise 1e-5/1e-4.

H=4096, V=151936, bf16, single GPU, GPU ms (extra peak memory):

path | tokens | no-grad native | no-grad Liger | train native | train Liger
---|---|---|---|---|---
torch fallback, H100 | 32k | 98.8 (10.0 GiB) | 121.2 (1.16) | 320.8 (10.7) | 459.3 (3.3)
CUTLASS native, H100 | 4k | 12.1 (1.9) | 7.6 (0.0) | 38.1 (2.4) | 29.9 (1.2)
CUTLASS native, H100 | 32k | 100.2 (10.0) | 62.6 (0.0) | 318.3 (10.7) | 253.8 (1.4)
CUTLASS native, B200 | 4k | 6.5 (1.9) | 3.6 (0.0) | 21.5 (2.4) | 15.6 (1.2)
CUTLASS native, B200 | 32k | 55.1 (10.0) | 36.9 (0.0) | 183.7 (10.7) | 140.2 (1.4)

TP=2 (16k tokens, CUTLASS + NVSHMEM path vs Megatron vocab_parallel_selective_log_softmax), cuda-event ms:
- H100: no-grad 16.7 vs 25.0 (1.49x), train 70.7 vs 79.5 (1.12x)
- B200: no-grad 9.1 vs 14.3 (1.57x), train 35.5 vs 43.4 (1.22x)
- Accuracy vs an fp32 reference: Liger logprob error 0.001, native Megatron 0.035 (bf16 logits). dx error equal.

Integration requirement for the native path: call
`liger_cute_kernels.configuration.configure(process_groups={"tp": tp_group}, flsce=FusedLinearCrossEntropyConfig(max_tokens, hidden_size, local_vocab_size, group="tp"))`
once at setup, with the maximum token count (capacity cannot grow later). Without it the call raises
"cannot map torch process groups to NVSHMEM PEs". The Megatron adapter does not do this yet.
Install: `pip install "liger-cute-kernels[cu13]==0.8.6"`. Check script: rl/tp2_native_check.py.
