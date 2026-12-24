"""SwiGLU MLP and TransformerBlock (standard pre-RMSNorm and Core SandwichNorm variants)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention import GQAAttention, RotaryEmbedding
from .norms import RMSNorm, SandwichNorm

if TYPE_CHECKING:
    from .config import LoopedTransformerConfig
    from .kv_cache import BaseLoopedKVCache


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Transformer block supporting standard pre-RMSNorm and Sandwich RMSNorm modes.

    - Standard (`sandwich_norm=False`): used in Prelude and Coda.
        ``x = x + attn(attn_norm(x))``
        ``x = x + mlp(mlp_norm(x))``
    - Sandwich (`sandwich_norm=True`): required in Recurrent Core.
        ``x = x + norm_post(attn(norm_pre(x)))``
        ``x = x + norm_post(mlp(norm_pre(x)))``
    """

    def __init__(self, config: LoopedTransformerConfig, sandwich_norm: bool = False) -> None:
        super().__init__()
        self.sandwich_norm = sandwich_norm
        attn = GQAAttention(config)
        mlp = SwiGLUMLP(config.d_model, config.mlp_hidden_dim)

        if sandwich_norm:
            self.attn_block = SandwichNorm(config.d_model, attn, eps=config.rms_norm_eps)
            self.mlp_block = SandwichNorm(config.d_model, mlp, eps=config.rms_norm_eps)
        else:
            self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self._attn = attn
            self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self._mlp = mlp

    @property
    def attn(self) -> GQAAttention:
        if self.sandwich_norm:
            assert isinstance(self.attn_block.sublayer, GQAAttention)
            return self.attn_block.sublayer
        return self._attn

    @property
    def mlp(self) -> SwiGLUMLP:
        if self.sandwich_norm:
            assert isinstance(self.mlp_block.sublayer, SwiGLUMLP)
            return self.mlp_block.sublayer
        return self._mlp

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        layer_idx: int = 0,
        step_idx: int = 0,
        is_core: bool = False,
        cache_slot_indices: Tensor | None = None,
    ) -> Tensor:
        if self.sandwich_norm:
            x = self.attn_block(
                x,
                rope=rope,
                position_ids=position_ids,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                step_idx=step_idx,
                is_core=is_core,
                cache_slot_indices=cache_slot_indices,
            )
            x = self.mlp_block(x)
            return x

        h = self._attn(
            self.attn_norm(x),
            rope=rope,
            position_ids=position_ids,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            step_idx=step_idx,
            is_core=is_core,
            cache_slot_indices=cache_slot_indices,
        )
        x = x + h
        x = x + self._mlp(self.mlp_norm(x))
        return x
