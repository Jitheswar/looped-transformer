"""RoPE, GQA, SDPA/FlashAttention, and depth-aware KV cache hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .norms import RMSNorm

if TYPE_CHECKING:
    from .config import LoopedTransformerConfig
    from .kv_cache import BaseLoopedKVCache


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) table in float32."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _apply(self, fn, recurse: bool = True):
        was_meta = self.inv_freq.device.type == "meta"
        super()._apply(fn, recurse=recurse)
        # Keep RoPE buffers in float32 even if a parent model is cast with `.to(dtype=bf16/fp16)`,
        # and rebuild when materializing off the `meta` device (e.g. `to_empty()`).
        # Recompute `inv_freq` from `theta` so lower-precision casts cannot introduce phase drift.
        if self.inv_freq.device.type != "meta" and (
            was_meta
            or self.inv_freq.dtype != torch.float32
            or self.cos_cached.dtype != torch.float32
            or self.sin_cached.dtype != torch.float32
        ):
            seq_len = (
                self.cos_cached.shape[0]
                if self.cos_cached.ndim == 2 and self.cos_cached.shape[0] > 0
                else self.max_seq_len
            )
            self._build_cache(seq_len, device=self.inv_freq.device)
        return self

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        # Always recompute inv_freq in fp32 from theta so bf16/fp16 casts never pollute frequencies.
        inv_freq = 1.0 / (
            float(self.theta)
            ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        self.inv_freq = inv_freq
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, head_dim]
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def ensure_capacity(
        self,
        seq_len: int,
        device: torch.device,
        position_ids: Tensor | None = None,
    ) -> None:
        """Grow or move the RoPE cache outside compiled regions (avoids graph breaks)."""
        if position_ids is not None and position_ids.numel() > 0 and not torch.compiler.is_compiling():
            if bool((position_ids < 0).any().item()):
                raise ValueError("position_ids must be non-negative")
            max_pos = int(position_ids.max().item()) + 1
            needed = max(seq_len, max_pos)
        else:
            needed = seq_len

        if self.cos_cached.device != device or self.cos_cached.shape[0] < needed:
            new_len = max(needed, self.max_seq_len)
            self._build_cache(new_len, device=device)

    def get_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(cos, sin)` tensors shaped for broadcasting with `[B, H, T, D]`.

        - If `position_ids` is `None`: returns `[1, 1, seq_len, head_dim]`.
        - If `position_ids` has shape `[T]`: returns `[1, 1, T, head_dim]`.
        - If `position_ids` has shape `[B, T]`: returns `[B, 1, T, head_dim]`.
        """
        if position_ids is not None and torch.compiler.is_compiling():
            pos = position_ids.to(device=device, dtype=torch.long).float()
            if pos.ndim not in (1, 2):
                raise ValueError(f"position_ids must be 1D or 2D, got shape {tuple(pos.shape)}")
            inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
            freqs = pos.unsqueeze(-1) * inv_freq
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = emb.cos()
            sin = emb.sin()
            if pos.ndim == 1:
                return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
            return cos.unsqueeze(1), sin.unsqueeze(1)

        # Avoid Dynamo graph break (gb0124) from `Tensor.item()` inside compiled regions;
        # validate non-negative position_ids and pre-size cache in eager mode.
        if position_ids is not None and not torch.compiler.is_compiling():
            if position_ids.numel() > 0:
                if bool((position_ids < 0).any().item()):
                    raise ValueError("position_ids must be non-negative")
                max_pos = int(position_ids.max().item()) + 1
            else:
                max_pos = 1
            needed = max(seq_len, max_pos)
        else:
            needed = seq_len

        if self.cos_cached.device != device or self.cos_cached.shape[0] < needed:
            new_len = max(needed, self.max_seq_len)
            self._build_cache(new_len, device=device)

        if position_ids is None:
            cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
            return cos, sin

        pos = position_ids.to(device=device, dtype=torch.long)
        if pos.ndim == 1:
            cos = self.cos_cached[pos].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cached[pos].unsqueeze(0).unsqueeze(0)
            return cos, sin
        if pos.ndim == 2:
            cos = self.cos_cached[pos].unsqueeze(1)
            sin = self.sin_cached[pos].unsqueeze(1)
            return cos, sin
        raise ValueError(f"position_ids must be 1D or 2D, got shape {tuple(pos.shape)}")


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Apply RoPE in float32 and cast back to original query/key dtype."""
    orig_dtype = q.dtype
    q_f = q.float()
    k_f = k.float()
    cos_f = cos.float()
    sin_f = sin.float()
    q_out = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
    k_out = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
    return q_out.to(orig_dtype), k_out.to(orig_dtype)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Expand KV heads `[B, H_kv, T, D]` -> `[B, H_kv * n_rep, T, D]`."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def _merge_attn_masks(
    attn_mask: Tensor | None,
    cache_mask: Tensor | None,
    dtype: torch.dtype,
) -> Tensor | None:
    if attn_mask is None:
        if cache_mask is None or cache_mask.dtype == torch.bool:
            return cache_mask
        return cache_mask.to(dtype=dtype)
    if cache_mask is None:
        if attn_mask.dtype == torch.bool:
            return attn_mask
        return attn_mask.to(dtype=dtype)
    if attn_mask.dtype == torch.bool and cache_mask.dtype == torch.bool:
        return attn_mask & cache_mask
    if attn_mask.dtype == torch.bool:
        return cache_mask.to(dtype=dtype).masked_fill(~attn_mask, torch.finfo(dtype).min)
    if cache_mask.dtype == torch.bool:
        return attn_mask.to(dtype=dtype).masked_fill(~cache_mask, torch.finfo(dtype).min)
    return attn_mask.to(dtype=dtype) + cache_mask.to(dtype=dtype)


class GQAAttention(nn.Module):
    """Grouped-Query Attention using PyTorch SDPA (FlashAttention on CUDA, clean fallback on CPU)."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.num_kv_groups
        self.attn_dropout = config.attn_dropout

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False)

        if config.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        if config.use_gated_attn:
            self.attn_gate: nn.Linear | None = nn.Linear(self.d_model, self.n_heads, bias=False)
        else:
            self.attn_gate = None

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding,
        position_ids: Tensor | None = None,
        attn_mask: Tensor | None = None,
        kv_cache: BaseLoopedKVCache | None = None,
        layer_idx: int = 0,
        step_idx: int | Tensor = 0,
        is_core: bool = False,
        cache_slot_indices: Tensor | None = None,
    ) -> Tensor:
        bsz, q_len, _ = x.shape

        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(seq_len=q_len, device=x.device, position_ids=position_ids)
        q, k = apply_rotary_emb(q, k, cos, sin)
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        cache_attn_mask: Tensor | None = None
        out_dtype = q.dtype
        if kv_cache is not None:
            cache_dtype = getattr(kv_cache, "dtype", k.dtype)
            if k.dtype != cache_dtype:
                k = k.to(cache_dtype)
            if v.dtype != cache_dtype:
                v = v.to(cache_dtype)
            k, v, cache_attn_mask = kv_cache.update(
                layer_idx=layer_idx,
                k=k,
                v=v,
                position_ids=position_ids,
                step_idx=step_idx,
                is_core=is_core,
                slot_indices=cache_slot_indices,
            )
            if q.dtype != k.dtype:
                q = q.to(k.dtype)

        eff_mask = _merge_attn_masks(attn_mask, cache_attn_mask, dtype=q.dtype)
        # Enforce causal masking identically on every iteration.
        k_len = k.shape[2]
        use_is_causal = eff_mask is None and (kv_cache is None or (k_len == q_len and q_len > 1))

        dropout_p = self.attn_dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=eff_mask,
            dropout_p=dropout_p,
            is_causal=use_is_causal,
            enable_gqa=(self.n_rep > 1),
        )
        if out.dtype != out_dtype:
            out = out.to(out_dtype)
        if self.attn_gate is not None:
            gate = torch.sigmoid(self.attn_gate(x)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.o_proj(out)
