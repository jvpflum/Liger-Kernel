"""
MXFP8 training kernels (OCP Microscaling FP8: E4M3 data, one E8M0 scale per 32 values).

MXFP8 is the native block-scaled FP8 format of Blackwell tensor cores (sm_100 B200/GB200,
sm_103 B300/GB300, sm_120 RTX 50xx). A linear layer needs each operand quantized along its
GEMM contraction dim, so a training step quantizes X, W and dY twice: row-wise (1x32 blocks)
and column-wise (32x1 blocks, stored transposed):

    fprop  Y  = X  @ W^T   X row-wise,       W row-wise
    dgrad  dX = dY @ W     dY row-wise,      W column-wise
    wgrad  dW = dY^T @ X   dY column-wise,   X column-wise

The kernels here read each bf16 element once and emit both orientations, with the E8M0 scales
already in the 128x4 swizzled layout cuBLAS expects (no separate swizzle pass). The producers
of a linear's input can be fused into the same pass, which removes a full bf16 round trip:

* ``mxfp8_quantize``: plain cast.
* ``swiglu_mxfp8_forward``: ``silu(gate) * up`` computed in fp32 and quantized directly, so the
  down projection input is never written in bf16.
* ``swiglu_mxfp8_backward``: SwiGLU backward that emits ``d_gate`` and ``d_up`` already quantized
  for the gate/up dgrad and wgrad GEMMs.

Scales follow the OCP / cuBLAS / Transformer Engine recipe: ``scale = 2^ceil(log2(amax / 448))``
(E8M0 round-up, ``ScalingAlgorithm.MXFP_E8M0_RU`` in PyTorch), so no value saturates.
"""

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous

MX_BLOCK = 32
E4M3_MAX = 448.0

# Rows of a tile. Must be a multiple of MX_BLOCK: each 32-row slab is one column-wise block.
_BLOCK_M = 64
# Columns of a tile. Multiple of 4 * MX_BLOCK so one tile covers whole swizzle column groups.
_BLOCK_K = 128

_PROLOGUE_NONE = 0
_PROLOGUE_SWIGLU = 1


def _cdiv(a, b):
    return (a + b - 1) // b


def _round_up(a, b):
    return _cdiv(a, b) * b


def swizzled_scale_numel(rows: int, cols: int) -> int:
    """Number of E8M0 scales for a row-major ``(rows, cols)`` operand blocked 1x32 along ``cols``,
    in the cuBLAS 128x4 swizzled layout (rows padded to 128, scale columns padded to 4)."""
    return _round_up(rows, 128) * _round_up(_cdiv(cols, MX_BLOCK), 4)


# -----------------------------------------------------------------------------
# Triton helpers
# -----------------------------------------------------------------------------


@triton.jit
def _e8m0_round_up(amax):
    """E8M0 biased exponent ``ceil(log2(amax / 448)) + 127`` and the fp32 inverse scale.

    Works on the fp32 bit pattern: take the exponent field of ``amax / 448`` and round it up when
    the mantissa is non-zero. ``amax == 0`` gives exponent 0 (scale 2^-127), so the block quantizes
    to zeros. NaN/Inf blocks get exponent 255 (E8M0 NaN) and quantize to NaN.
    """
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e = tl.where(exp == 0xFF, 0xFF, exp + (mant != 0).to(tl.int32))
    e = tl.minimum(e, 0xFF)
    # 1 / 2^(e - 127) = 2^(127 - e): build it from the exponent field directly.
    inv = ((254 - tl.minimum(e, 253)) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(e == 0xFF, float("nan"), inv)
    return e, inv


@triton.jit
def _nan_aware_amax(x, axis: tl.constexpr):
    # tl.max drops NaN (fmax semantics); a NaN anywhere must poison the whole block's scale.
    amax = tl.max(tl.abs(x), axis=axis)
    has_nan = tl.max((x != x).to(tl.int32), axis=axis)
    return tl.where(has_nan != 0, float("nan"), amax)


@triton.jit
def _swizzle_offset(row, kblk, n_col_groups):
    """Offset of scale (row, kblk) in the cuBLAS 128x4 block-swizzled scale layout.

    Each 128-row x 4-column scale tile is stored contiguously (512 bytes); inside it row ``r`` and
    column ``c`` land at ``(r % 32) * 16 + (r // 32) * 4 + c``.
    """
    r = row % 128
    return ((row // 128) * n_col_groups + kblk // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (kblk % 4)


@triton.jit
def _quantize_tile_store(
    x,
    offs_m,
    offs_k,
    M,
    M_pad,
    K,
    q_ptr,
    s_ptr,
    qt_ptr,
    st_ptr,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Quantize an fp32 ``[BLOCK_M, BLOCK_K]`` tile both ways and store it.

    Row-wise output: ``q[M, K]`` row-major, scales swizzled over (M, K / 32).
    Column-wise output: ``qt[K, M_pad]`` row-major (the transpose), scales swizzled over
    (K, M_pad / 32). Rows past ``M`` must already be zero in ``x``; they pad the column-wise
    output up to ``M_pad``.
    """
    if ROWWISE:
        xr = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
        amax = _nan_aware_amax(xr, 2)
        e, inv = _e8m0_round_up(amax)
        q = xr * inv[:, :, None]
        q = tl.clamp(q, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
        q = tl.reshape(q, (BLOCK_M, BLOCK_K))
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        tl.store(q_ptr + offs_m[:, None] * K + offs_k[None, :], q.to(q_ptr.dtype.element_ty), mask=mask)

        kblk = offs_k // 32
        kblk = tl.reshape(kblk, (BLOCK_K // 32, 32))
        kblk = tl.max(kblk, axis=1)
        n_groups = (K // 32 + 3) // 4
        s_off = _swizzle_offset(offs_m[:, None], kblk[None, :], n_groups)
        s_mask = (offs_m[:, None] < M) & (kblk[None, :] < K // 32)
        tl.store(s_ptr + s_off, e.to(tl.uint8), mask=s_mask)

    if COLWISE:
        xc = tl.reshape(x, (BLOCK_M // 32, 32, BLOCK_K))
        amax = _nan_aware_amax(xc, 1)
        e, inv = _e8m0_round_up(amax)
        q = xc * inv[:, None, :]
        q = tl.clamp(q, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
        q = tl.reshape(q, (BLOCK_M, BLOCK_K))
        qt = tl.trans(q)
        mask = (offs_k[:, None] < K) & (offs_m[None, :] < M_pad)
        tl.store(qt_ptr + offs_k[:, None] * M_pad + offs_m[None, :], qt.to(qt_ptr.dtype.element_ty), mask=mask)

        mblk = tl.reshape(offs_m // 32, (BLOCK_M // 32, 32))
        mblk = tl.max(mblk, axis=1)
        n_groups = (M_pad // 32 + 3) // 4
        s_off = _swizzle_offset(offs_k[None, :], mblk[:, None], n_groups)
        s_mask = (offs_k[None, :] < K) & (mblk[:, None] < M_pad // 32)
        tl.store(st_ptr + s_off, e.to(tl.uint8), mask=s_mask)


@triton.jit
def _mxfp8_quantize_kernel(
    x_ptr,
    u_ptr,
    q_ptr,
    s_ptr,
    qt_ptr,
    st_ptr,
    M,
    M_pad,
    K,
    PROLOGUE: tl.constexpr,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    offs = offs_m[:, None] * K + offs_k[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if PROLOGUE == 1:
        # SwiGLU: x is the gate, u the up projection. Kept in fp32 until the FP8 cast.
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = x * tl.sigmoid(x) * u

    _quantize_tile_store(
        x, offs_m, offs_k, M, M_pad, K, q_ptr, s_ptr, qt_ptr, st_ptr, ROWWISE, COLWISE, BLOCK_M, BLOCK_K
    )


@triton.jit
def _swiglu_mxfp8_backward_kernel(
    dh_ptr,
    g_ptr,
    u_ptr,
    dgq_ptr,
    dgs_ptr,
    dgqt_ptr,
    dgst_ptr,
    duq_ptr,
    dus_ptr,
    duqt_ptr,
    dust_ptr,
    M,
    M_pad,
    K,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    offs = offs_m[:, None] * K + offs_k[None, :]

    dh = tl.load(dh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    du = dh * silu
    dg = dh * u * (silu * (1.0 - sig) + sig)

    _quantize_tile_store(
        dg, offs_m, offs_k, M, M_pad, K, dgq_ptr, dgs_ptr, dgqt_ptr, dgst_ptr, ROWWISE, COLWISE, BLOCK_M, BLOCK_K
    )
    _quantize_tile_store(
        du, offs_m, offs_k, M, M_pad, K, duq_ptr, dus_ptr, duqt_ptr, dust_ptr, ROWWISE, COLWISE, BLOCK_M, BLOCK_K
    )


# -----------------------------------------------------------------------------
# Python wrappers
# -----------------------------------------------------------------------------


class MXFP8Operand:
    """A 2D tensor quantized to MXFP8 in one or both GEMM orientations.

    ``data`` is ``[M, K]`` E4M3 row-major with swizzled scales ``scale`` (blocked along K).
    ``data_t`` is ``[K, M_pad]`` E4M3 row-major (the transpose, M zero-padded to a multiple of 32)
    with swizzled scales ``scale_t`` (blocked along M). Either pair may be ``None``.
    """

    __slots__ = ("data", "scale", "data_t", "scale_t", "shape")

    def __init__(self, data, scale, data_t, scale_t, shape):
        self.data = data
        self.scale = scale
        self.data_t = data_t
        self.scale_t = scale_t
        self.shape = shape


def _alloc_operand(M, K, device, rowwise, colwise):
    M_pad = _round_up(M, MX_BLOCK)
    fp8 = torch.float8_e4m3fn
    if rowwise:
        q = torch.empty((M, K), dtype=fp8, device=device)
        s = torch.zeros(swizzled_scale_numel(M, K), dtype=torch.uint8, device=device)
    else:
        q = s = None
    if colwise:
        qt = torch.empty((K, M_pad), dtype=fp8, device=device)
        st = torch.zeros(swizzled_scale_numel(K, M_pad), dtype=torch.uint8, device=device)
    else:
        qt = st = None
    return MXFP8Operand(q, s, qt, st, (M, K)), M_pad


def _check_2d(x):
    if x.dim() != 2:
        raise ValueError(f"expected a 2D tensor, got shape {tuple(x.shape)}")
    if x.shape[1] % MX_BLOCK != 0:
        raise ValueError(f"MXFP8 needs the inner dim to be a multiple of {MX_BLOCK}, got {x.shape[1]}")


def _grid(M, K):
    return (triton.cdiv(M, _BLOCK_M), triton.cdiv(K, _BLOCK_K))


def _dummy(op):
    return op if op is not None else torch.empty(1, dtype=torch.uint8)


@ensure_contiguous
def mxfp8_quantize(x: torch.Tensor, rowwise: bool = True, colwise: bool = True) -> MXFP8Operand:
    """Quantize a 2D ``[M, K]`` tensor to MXFP8, row-wise and/or column-wise, in one pass."""
    _check_2d(x)
    M, K = x.shape
    out, M_pad = _alloc_operand(M, K, x.device, rowwise, colwise)
    if M == 0:
        return out
    dummy = x
    _mxfp8_quantize_kernel[_grid(M, K)](
        x,
        dummy,
        out.data if rowwise else dummy,
        out.scale if rowwise else dummy,
        out.data_t if colwise else dummy,
        out.scale_t if colwise else dummy,
        M,
        M_pad,
        K,
        PROLOGUE=_PROLOGUE_NONE,
        ROWWISE=rowwise,
        COLWISE=colwise,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
    )
    return out


@ensure_contiguous
def swiglu_mxfp8_forward(gate: torch.Tensor, up: torch.Tensor, rowwise: bool = True, colwise: bool = True):
    """``silu(gate) * up`` quantized to MXFP8 without materializing the bf16 product."""
    _check_2d(gate)
    if gate.shape != up.shape:
        raise ValueError(f"gate and up shapes differ: {tuple(gate.shape)} vs {tuple(up.shape)}")
    M, K = gate.shape
    out, M_pad = _alloc_operand(M, K, gate.device, rowwise, colwise)
    if M == 0:
        return out
    dummy = gate
    _mxfp8_quantize_kernel[_grid(M, K)](
        gate,
        up,
        out.data if rowwise else dummy,
        out.scale if rowwise else dummy,
        out.data_t if colwise else dummy,
        out.scale_t if colwise else dummy,
        M,
        M_pad,
        K,
        PROLOGUE=_PROLOGUE_SWIGLU,
        ROWWISE=rowwise,
        COLWISE=colwise,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
    )
    return out


@ensure_contiguous
def swiglu_mxfp8_backward(dh: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, rowwise=True, colwise=True):
    """SwiGLU backward that returns ``(d_gate, d_up)`` already quantized to MXFP8."""
    _check_2d(gate)
    M, K = gate.shape
    dg, M_pad = _alloc_operand(M, K, gate.device, rowwise, colwise)
    du, _ = _alloc_operand(M, K, gate.device, rowwise, colwise)
    if M == 0:
        return dg, du
    d = gate

    def pick(t):
        return t if t is not None else d

    _swiglu_mxfp8_backward_kernel[_grid(M, K)](
        dh,
        gate,
        up,
        pick(dg.data),
        pick(dg.scale),
        pick(dg.data_t),
        pick(dg.scale_t),
        pick(du.data),
        pick(du.scale),
        pick(du.data_t),
        pick(du.scale_t),
        M,
        M_pad,
        K,
        ROWWISE=rowwise,
        COLWISE=colwise,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
    )
    return dg, du


def mxfp8_mm(a_data, a_scale, b_data, b_scale, out_dtype=torch.bfloat16):
    """``a @ b^T`` for MXFP8 operands that are both row-major with the contraction dim last.

    ``a_data`` is ``[M, K]``, ``b_data`` is ``[N, K]``; scales are the swizzled E8M0 buffers.
    Runs on the cuBLAS block-scaled FP8 GEMM (sm_100+).
    """
    return torch._scaled_mm(
        a_data,
        b_data.t(),
        a_scale.view(torch.float8_e8m0fnu),
        b_scale.view(torch.float8_e8m0fnu),
        out_dtype=out_dtype,
    )


def mxfp8_supported(device=None) -> bool:
    """True when the device has block-scaled FP8 tensor cores usable through ``torch._scaled_mm``."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if not hasattr(torch, "float8_e8m0fnu"):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


# -----------------------------------------------------------------------------
# Autograd functions
# -----------------------------------------------------------------------------


class LigerMXFP8LinearFunction(torch.autograd.Function):
    """``y = x @ W^T (+ b)`` with all three GEMMs in MXFP8.

    Saves the column-wise FP8 copy of ``x`` for wgrad instead of the bf16 activation, which halves
    the activation memory held for this layer.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        out_shape = (*x.shape[:-1], weight.shape[0])
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        xq = mxfp8_quantize(x2d, rowwise=True, colwise=need_dw)
        wq = mxfp8_quantize(weight, rowwise=True, colwise=need_dx)
        y = mxfp8_mm(xq.data, xq.scale, wq.data, wq.scale, out_dtype=x.dtype)
        if bias is not None:
            y = y + bias.to(y.dtype)

        ctx.save_for_backward(
            xq.data_t if need_dw else None,
            xq.scale_t if need_dw else None,
            wq.data_t if need_dx else None,
            wq.scale_t if need_dx else None,
        )
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        return y.view(out_shape)

    @staticmethod
    def backward(ctx, dy):
        xqt, xst, wqt, wst = ctx.saved_tensors
        need_dx, need_dw, need_db = ctx.needs_input_grad
        dy2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        dyq = mxfp8_quantize(dy2d, rowwise=need_dx, colwise=need_dw)

        dx = dw = db = None
        if need_dx:
            dx = mxfp8_mm(dyq.data, dyq.scale, wqt, wst, out_dtype=ctx.x_dtype).view(ctx.x_shape)
        if need_dw:
            dw = mxfp8_mm(dyq.data_t, dyq.scale_t, xqt, xst, out_dtype=ctx.w_dtype)
        if ctx.has_bias and need_db:
            db = dy2d.sum(0)
        return dx, dw, db


class LigerMXFP8SwiGLUMLPFunction(torch.autograd.Function):
    """LLaMA-style ``down(silu(gate(x)) * up(x))`` with every GEMM in MXFP8.

    Fusions on top of the plain MXFP8 linear:
      * ``x`` is quantized once and shared by the gate and up projections.
      * SwiGLU forward writes the down-projection input straight to MXFP8 (both orientations).
      * SwiGLU backward writes ``d_gate`` / ``d_up`` straight to MXFP8 (both orientations).
    """

    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down):
        hidden = x.shape[-1]
        out_shape = x.shape
        x2d = x.reshape(-1, hidden).contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = any(ctx.needs_input_grad[1:])

        xq = mxfp8_quantize(x2d, rowwise=True, colwise=need_dw)
        wgq = mxfp8_quantize(w_gate, rowwise=True, colwise=True)
        wuq = mxfp8_quantize(w_up, rowwise=True, colwise=True)
        wdq = mxfp8_quantize(w_down, rowwise=True, colwise=True)

        gate = mxfp8_mm(xq.data, xq.scale, wgq.data, wgq.scale, out_dtype=x.dtype)
        up = mxfp8_mm(xq.data, xq.scale, wuq.data, wuq.scale, out_dtype=x.dtype)
        hq = swiglu_mxfp8_forward(gate, up, rowwise=True, colwise=need_dw)
        y = mxfp8_mm(hq.data, hq.scale, wdq.data, wdq.scale, out_dtype=x.dtype)

        ctx.save_for_backward(
            xq.data_t,
            xq.scale_t,
            gate,
            up,
            hq.data_t,
            hq.scale_t,
            wgq.data_t,
            wgq.scale_t,
            wuq.data_t,
            wuq.scale_t,
            wdq.data_t,
            wdq.scale_t,
        )
        ctx.need_dx = need_dx
        ctx.dtype = x.dtype
        ctx.w_dtype = w_gate.dtype
        return y.view(out_shape)

    @staticmethod
    def backward(ctx, dy):
        (xqt, xst, gate, up, hqt, hst, wgqt, wgst, wuqt, wust, wdqt, wdst) = ctx.saved_tensors
        dtype = ctx.dtype
        dy2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        _, need_dwg, need_dwu, need_dwd = ctx.needs_input_grad

        dyq = mxfp8_quantize(dy2d, rowwise=True, colwise=need_dwd)
        dh = mxfp8_mm(dyq.data, dyq.scale, wdqt, wdst, out_dtype=dtype)
        dw_down = mxfp8_mm(dyq.data_t, dyq.scale_t, hqt, hst, out_dtype=ctx.w_dtype) if need_dwd else None

        need_w = need_dwg or need_dwu
        dg, du = swiglu_mxfp8_backward(dh, gate, up, rowwise=ctx.need_dx, colwise=need_w)

        dx = None
        if ctx.need_dx:
            dx = mxfp8_mm(dg.data, dg.scale, wgqt, wgst, out_dtype=torch.float32)
            dx += mxfp8_mm(du.data, du.scale, wuqt, wust, out_dtype=torch.float32)
            dx = dx.to(dtype).view(dy.shape)
        dw_gate = mxfp8_mm(dg.data_t, dg.scale_t, xqt, xst, out_dtype=ctx.w_dtype) if need_dwg else None
        dw_up = mxfp8_mm(du.data_t, du.scale_t, xqt, xst, out_dtype=ctx.w_dtype) if need_dwu else None
        return dx, dw_gate, dw_up, dw_down


# -----------------------------------------------------------------------------
# Reference implementation (pure PyTorch), used by tests and as documentation of the format
# -----------------------------------------------------------------------------


def _swizzle_reference(scales_2d: torch.Tensor) -> torch.Tensor:
    """Row-major ``(rows, cols)`` scales -> flat cuBLAS 128x4 swizzled layout (zero padded)."""
    rows, cols = scales_2d.shape
    pr, pc = _round_up(rows, 128), _round_up(cols, 4)
    padded = torch.zeros((pr, pc), dtype=scales_2d.dtype, device=scales_2d.device)
    padded[:rows, :cols] = scales_2d
    blocks = padded.view(pr // 128, 128, pc // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).contiguous()


def _quantize_rows_reference(x: torch.Tensor):
    """Row-wise MXFP8 reference: returns (fp8 data [M, K], unswizzled uint8 exponents [M, K/32])."""
    M, K = x.shape
    xb = x.float().view(M, K // MX_BLOCK, MX_BLOCK)
    amax = xb.abs().amax(dim=-1)
    bits = (amax / E4M3_MAX).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e = torch.where(exp == 0xFF, exp, exp + (mant != 0).to(torch.int32)).clamp(max=0xFF)
    inv = ((254 - e.clamp(max=253)) << 23).view(torch.float32)
    inv = torch.where(e == 0xFF, torch.full_like(inv, float("nan")), inv)
    q = (xb * inv[..., None]).clamp(-E4M3_MAX, E4M3_MAX).view(M, K).to(torch.float8_e4m3fn)
    return q, e.to(torch.uint8)


def mxfp8_quantize_reference(x: torch.Tensor, rowwise: bool = True, colwise: bool = True) -> MXFP8Operand:
    """PyTorch reference for :func:`mxfp8_quantize`, bit-exact with the Triton kernel."""
    M, K = x.shape
    M_pad = _round_up(M, MX_BLOCK)
    q = s = qt = st = None
    if rowwise:
        q, e = _quantize_rows_reference(x)
        s = _swizzle_reference(e)
    if colwise:
        xt = torch.zeros((K, M_pad), dtype=x.dtype, device=x.device)
        xt[:, :M] = x.t()
        qt, et = _quantize_rows_reference(xt)
        st = _swizzle_reference(et)
    return MXFP8Operand(q, s, qt, st, (M, K))


def mxfp8_dequantize_reference(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize a row-major MXFP8 tensor with swizzled scales back to fp32."""
    rows, cols = data.shape
    kb = cols // MX_BLOCK
    pr, pc = _round_up(rows, 128), _round_up(kb, 4)
    unswz = (
        scale.view(torch.uint8)
        .view(pr // 128, pc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)  # (rb, ri//32, ri%32, cb, ci)
        .reshape(pr, pc)[:rows, :kb]
    )
    scale_f = torch.exp2(unswz.float() - 127.0)
    return (data.float().view(rows, kb, MX_BLOCK) * scale_f[..., None]).view(rows, cols)
