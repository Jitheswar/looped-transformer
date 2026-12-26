"""RMSNorm and SandwichNorm wrappers for stable deep recurrence."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for numerical stability."""

    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        out_dtype = torch.promote_types(x.dtype, self.weight.dtype)
        x_fp32 = x.float()
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms_inv * self.weight.float()).to(out_dtype)


class SandwichNorm(nn.Module):
    """Sandwich RMSNorm residual wrapper required for every Recurrent Core sublayer.

    Computes: ``x + norm_post(sublayer(norm_pre(x), *args, **kwargs))``.
    """

    def __init__(self, dim: int, sublayer: nn.Module, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.norm_pre = RMSNorm(dim, eps=eps)
        self.sublayer = sublayer
        self.norm_post = RMSNorm(dim, eps=eps)

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        h = self.norm_pre(x)
        h = self.sublayer(h, *args, **kwargs)
        h = self.norm_post(h)
        return x + h
