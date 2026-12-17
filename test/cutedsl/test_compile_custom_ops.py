"""CuTe DSL impls under ``torch.compile``: custom ops instead of graph breaks.

Skipped (never failed) without CUDA sm_90+ or the ``nvidia-cutlass-dsl`` package.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="CuTe DSL impls need CUDA sm_90+",
)


@pytest.fixture(scope="module")
def ln_mod():
    pytest.importorskip("cutlass.cute")
    from liger_kernel.ops.backends._cutedsl import layer_norm as mod

    return mod


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_bias", [True, False])
def test_layer_norm_custom_op_opcheck(ln_mod, dtype, has_bias):
    x = torch.randn(64, 1024, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(1024, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(1024, device="cuda", dtype=dtype, requires_grad=True) if has_bias else None
    torch.library.opcheck(ln_mod._ln_fwd_op, (x, w, b, 1e-6))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 128, 2048), (8, 4096)])
def test_layer_norm_compiles_fullgraph(ln_mod, dtype, shape):
    from liger_kernel.functional import layer_norm

    torch.manual_seed(0)
    H = shape[-1]
    x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(H, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(H, device="cuda", dtype=dtype, requires_grad=True)

    def f(x, w, b):
        return torch.nn.functional.gelu(layer_norm(x, w, b, 1e-6, impl="nvidia-cutedsl")).float().square().mean()

    ref = f(x, w, b)
    gref = torch.autograd.grad(ref, (x, w, b))
    torch._dynamo.reset()
    out = torch.compile(f, fullgraph=True)(x, w, b)
    g = torch.autograd.grad(out, (x, w, b))
    tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.bfloat16 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, ref, **tol)
    for a, e in zip(g, gref):
        torch.testing.assert_close(a.float(), e.float(), **tol)


def _compile_matches_eager(f, inputs, dtype):
    ref = f(*inputs)
    gref = torch.autograd.grad(ref, inputs)
    torch._dynamo.reset()
    out = torch.compile(f, fullgraph=True)(*inputs)
    g = torch.autograd.grad(out, inputs)
    tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.bfloat16 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, ref, **tol)
    for a, e in zip(g, gref):
        torch.testing.assert_close(a.float(), e.float(), **tol)


@pytest.fixture(scope="module")
def cute():
    pytest.importorskip("cutlass.cute")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("casting_mode,offset", [("llama", 0.0), ("gemma", 1.0)])
def test_rms_norm_custom_op(cute, dtype, casting_mode, offset):
    from liger_kernel.functional import rms_norm
    from liger_kernel.ops._nvidia_shared import STR_TO_CASTING_MODE
    from liger_kernel.ops.backends._cutedsl import rms_norm as mod

    torch.manual_seed(0)
    x = torch.randn(4, 128, 2048, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(2048, device="cuda", dtype=dtype, requires_grad=True)
    torch.library.opcheck(mod._rms_fwd_op, (x, w, 1e-6, offset, STR_TO_CASTING_MODE[casting_mode]))

    def f(x, w):
        y = rms_norm(x, w, 1e-6, offset=offset, casting_mode=casting_mode, impl="nvidia-cutedsl")
        return torch.nn.functional.gelu(y).float().square().mean()

    _compile_matches_eager(f, (x, w), dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_softmax_custom_op(cute, dtype):
    from liger_kernel.functional import softmax
    from liger_kernel.ops.backends._cutedsl import softmax as mod

    torch.manual_seed(0)
    x = torch.randn(512, 4096, device="cuda", dtype=dtype, requires_grad=True)
    torch.library.opcheck(mod._softmax_fwd_op, (x,))

    def f(x):
        return (softmax(x * 2, impl="nvidia-cutedsl").float() * torch.arange(4096, device="cuda")).sum()

    _compile_matches_eager(f, (x,), dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gate,down", [(1.0, 1.0), (0.5, 2.0)])
def test_swiglu_custom_op(cute, dtype, gate, down):
    from liger_kernel.functional import swiglu
    from liger_kernel.ops.backends._cutedsl import swiglu as mod

    torch.manual_seed(0)
    a = torch.randn(4, 256, 2048, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(4, 256, 2048, device="cuda", dtype=dtype, requires_grad=True)
    torch.library.opcheck(mod._swiglu_fwd_op, (a, b, gate, down))

    def f(a, b):
        return swiglu(a, b, gate, down, impl="nvidia-cutedsl").float().square().mean()

    _compile_matches_eager(f, (a, b), dtype)


def test_rope_compiles_fullgraph(cute):
    from liger_kernel.functional import rope

    torch.manual_seed(0)
    bsz, nh, nkv, S, D = 2, 32, 8, 2048, 128
    q = torch.randn(bsz, S, nh, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    k = torch.randn(bsz, S, nkv, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    pos = torch.arange(S, device="cuda")[None].float()
    inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    fr = torch.cat([pos[..., None] * inv] * 2, -1)
    cos, sin = fr.cos().bfloat16(), fr.sin().bfloat16()

    def f(q, k):
        qo, ko = rope(q * 1, k * 1, cos, sin, impl="nvidia-cutedsl")
        return qo.float().square().mean() + ko.float().square().mean()

    _compile_matches_eager(f, (q, k), torch.bfloat16)
