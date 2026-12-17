import torch
import torch.nn as nn
import torch.nn.functional as F

from liger_kernel.ops.mxfp8 import MX_BLOCK
from liger_kernel.ops.mxfp8 import LigerMXFP8LinearFunction
from liger_kernel.ops.mxfp8 import LigerMXFP8SwiGLUMLPFunction
from liger_kernel.ops.mxfp8 import mxfp8_supported


def _mx_shapes_ok(*dims):
    return all(d % MX_BLOCK == 0 for d in dims)


def _use_mxfp8(x, *dims):
    return (
        x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and _mx_shapes_ok(*dims) and mxfp8_supported(x.device)
    )


class LigerMXFP8Linear(nn.Linear):
    """Drop-in ``nn.Linear`` that trains with MXFP8 GEMMs on Blackwell (sm_100 / sm_103 / sm_120).

    Weights stay in their original precision (master weights); they and the activations are
    quantized to MXFP8 on the fly. Falls back to ``F.linear`` when MXFP8 is unavailable or a
    dimension is not a multiple of 32.
    """

    def forward(self, x):
        if not _use_mxfp8(x, self.in_features, self.out_features):
            return F.linear(x, self.weight, self.bias)
        return LigerMXFP8LinearFunction.apply(x, self.weight, self.bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "LigerMXFP8Linear":
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        new.in_features = linear.in_features
        new.out_features = linear.out_features
        new.weight = linear.weight
        new.bias = linear.bias
        return new


class LigerMXFP8SwiGLUMLP(nn.Module):
    """LLaMA-style SwiGLU MLP trained in MXFP8 with fused SwiGLU<->FP8 casts.

    Same parameters and state-dict keys as :class:`liger_kernel.transformers.LigerSwiGLUMLP`.
    """

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        if config.hidden_act not in ["silu", "swish"]:
            raise ValueError(f"Activation function {config.hidden_act} not supported.")

    def forward(self, x):
        if not _use_mxfp8(x, self.hidden_size, self.intermediate_size):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return LigerMXFP8SwiGLUMLPFunction.apply(x, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight)
