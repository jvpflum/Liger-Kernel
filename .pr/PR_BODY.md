## Summary

Closes #65. MXFP8 training for Blackwell: drop-in `LigerMXFP8Linear` / `LigerMXFP8SwiGLUMLP` and a one-call `apply_liger_mxfp8(model)` that moves a Hugging Face model's transformer GEMMs off bf16. On Blackwell the block-scaled FP8 tensor cores run at 2x the bf16 rate, so a bf16 training step leaves half the chip idle.

PyTorch already ships the cuBLAS MXFP8 GEMM (`torch._scaled_mm` with E8M0 scales). What this PR adds is Liger's part: fusing the FP8 casts into the surrounding ops so the cast overhead stays small.

- **One-pass dual-orientation cast.** Each tensor is read once and written row-wise (1x32 blocks, for fprop/dgrad) and column-wise transposed (32x1 blocks, for wgrad), with E8M0 scales emitted directly in the 128x4 swizzled layout cuBLAS consumes. There is no separate transpose or swizzle pass.
- **SwiGLU fused with the casts.** The forward writes `silu(gate) * up` straight to MXFP8 (computed in fp32, never stored in bf16). The backward writes `[d_gate | d_up]` straight to MXFP8.
- **Stacked gate/up.** Gate and up run as one GEMM in the forward, and their dgrad and wgrad are one GEMM each. The weights are quantized straight into one stacked buffer, with no bf16 concatenation.
- **Memory.** Only the column-wise FP8 copy of each activation is saved for backward. Weights are re-quantized in backward instead of being held as FP8 copies.

The scaling recipe is OCP MX / cuBLAS / Transformer Engine: `scale = 2^ceil(log2(amax/448))` (E8M0 round-up, no saturation). NaN/Inf poison their block, matching `F.quantize_tensor`. On unsupported hardware (pre-sm_100, ROCm) or for dimensions that aren't multiples of 32, the layers fall back to bf16. Everything is under `transformers.experimental` and opt-in.

## Results

Forward+backward vs the bf16 baseline (bf16 `F.linear` / Liger's bf16 SwiGLU MLP), `triton.testing.do_bench`, bf16 inputs.

**B300 (sm_103, the GB300 GPU)**, torch 2.16 cu132 + triton 3.9 (NGC 26.10 / torch 2.15 gives the same within 2%):

| Shape | bf16 | MXFP8 (this PR) | Speedup |
|---|---|---|---|
| Linear 8192x4096 -> 4096 | 0.585 ms | 0.462 ms | 1.27x |
| Linear 8192x14336 -> 4096 | 2.054 ms | 1.452 ms | 1.41x |
| Linear 16384x8192 -> 8192 | 4.729 ms | 3.027 ms | 1.56x |
| SwiGLU MLP, Llama-3-8B shape, 8k tokens | 6.58 ms (Liger bf16) | 4.47 ms | 1.47x |
| SwiGLU MLP, Llama-3-8B shape, 16k tokens | 12.97 ms | 8.76 ms | 1.48x |
| SwiGLU MLP, Llama-3-70B shape, 8k tokens | 25.06 ms | 15.89 ms | 1.58x |

On B300 the MXFP8 GEMMs are 61-69% of the MLP step and the fused casts are the rest (dual cast at ~2.4 TB/s). Fused SwiGLU: forward to FP8 244 us vs 303 us for Liger SwiGLU + cast; backward to FP8 492 us vs 565 us (8192x14336).

**RTX 5090 (sm_120)**, torch 2.11 cu128, triton 3.6:

| Shape | bf16 | MXFP8 (this PR) | Speedup |
|---|---|---|---|
| Linear 8192x4096 -> 4096 | 3.86 ms | 1.55 ms | 2.49x |
| Linear 8192x14336 -> 4096 | 12.57 ms | 5.33 ms | 2.36x |
| Linear 16384x8192 -> 8192 | 27.85 ms | 12.08 ms | 2.31x |
| SwiGLU MLP, Llama-3-8B shape, 8k tokens | 38.75 ms (Liger bf16) | 16.48 ms | 2.35x |
| SwiGLU MLP, Llama-3-70B shape, 8k tokens | 148.3 ms (Liger bf16) | 64.4 ms | 2.30x |

The MXFP8 MLP sustains about 530 TFLOPS. GEMMs are 86% of its GPU time and the fused casts are 14%.

Fusion alone, for the 8192x14336 SwiGLU: the forward to FP8 takes 494 us vs 805 us for Liger SwiGLU plus a cast, and the backward to FP8 takes 916 us vs 1474 us for Liger's backward plus two casts.

Memory for the Llama-8B MLP at 8k tokens: activations held between forward and backward drop from 736 to 660 MiB. Transient peak in backward rises from 1.07 to 1.52 GiB because `[d_gate | d_up]` exists in both FP8 orientations at once.

## Testing Done

- Hardware Type: NVIDIA B300 SXM6 (sm_103), RTX 5090 (sm_120)
- [ ] run `make test` to ensure correctness (ran the new `test/transformers/test_mxfp8.py`, below; the new code is opt-in and touches no existing module)
- [x] run `make checkstyle` to ensure code style
- [ ] run `make test-convergence` to ensure convergence (no model is patched by default; `apply_liger_mxfp8` has its own end-to-end Llama test)


`test/transformers/test_mxfp8.py`: 73 pass on B300 (torch 2.15 NGC and torch 2.16) and on RTX 5090 (torch 2.11 and 2.14).
- The cast is bit-exact against a PyTorch reference across bf16/fp16/fp32, ragged M, zero blocks and NaN/Inf, and against `torch.nn.functional.quantize_tensor` where available (sm_100+).
- The fused SwiGLU casts match the reference cast of the fp32 SwiGLU (allowing for 1-ulp sigmoid differences).
- All three GEMMs are within 4e-3 of an fp32 emulation of the same quantized operands.
- The modules are within 6-8% relative error of bf16, which is expected for E4M3.
- An end-to-end Llama training step through `apply_liger_mxfp8` has loss within 2% of bf16 and gradient cosine > 0.98.

Benchmark: `benchmark/scripts/benchmark_mxfp8_swiglu_mlp.py`.

## Follow-ups

- Turn it on by default for sm_100/sm_103 once more convergence data is in.
- NVFP4 recipe for B300/GB300, where FP4 tensor cores are about 3x faster than FP8.
- Faster casts on B300: the dual cast reaches ~30% of HBM bandwidth; it is now 30% of the MLP step.
- Fused RMSNorm -> MXFP8 for the attention input.
