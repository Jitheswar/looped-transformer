"""Depth-aware KV caches: RecycledFinalStateCache, CopyOnExitCache, and ExactDepthCache."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from .config import LoopedTransformerConfig


def _normalize_positions(
    position_ids: Tensor | None,
    batch_size: int,
    q_len: int,
    device: torch.device,
    max_seq_len: int | None = None,
) -> tuple[Tensor, bool]:
    """Return `(pos_2d_or_1d, is_ragged)` where `is_ragged` means per-slot `[B, T]` positions."""
    if position_ids is None:
        if max_seq_len is not None and q_len > max_seq_len:
            raise ValueError(f"q_len ({q_len}) exceeds max_seq_len ({max_seq_len})")
        return torch.arange(q_len, device=device, dtype=torch.long), False
    pos = position_ids.to(device=device, dtype=torch.long)
    if pos.ndim == 1:
        if pos.shape[0] != q_len:
            raise ValueError(f"1D position_ids length {pos.shape[0]} != q_len {q_len}")
        if pos.numel() > 0 and bool((pos < 0).any().item()):
            raise ValueError("position_ids must be non-negative")
        if max_seq_len is not None and pos.numel() > 0 and bool((pos >= max_seq_len).any().item()):
            raise ValueError(f"position_ids out of bounds for max_seq_len={max_seq_len}")
        return pos, False
    if pos.ndim == 2:
        if pos.shape != (batch_size, q_len):
            raise ValueError(
                f"2D position_ids shape {tuple(pos.shape)} != ({batch_size}, {q_len})"
            )
        if pos.numel() > 0 and bool((pos < 0).any().item()):
            raise ValueError("position_ids must be non-negative")
        if max_seq_len is not None and pos.numel() > 0 and bool((pos >= max_seq_len).any().item()):
            raise ValueError(f"position_ids out of bounds for max_seq_len={max_seq_len}")
        return pos, True
    raise ValueError(f"position_ids must be 1D or 2D, got shape {tuple(pos.shape)}")


def _resolve_slots(
    slot_indices: Tensor | None,
    batch_size: int,
    max_batch_size: int,
    device: torch.device,
) -> Tensor:
    if slot_indices is None:
        if batch_size > max_batch_size:
            raise ValueError(f"batch_size {batch_size} exceeds cache capacity {max_batch_size}")
        return torch.arange(batch_size, device=device, dtype=torch.long)
    slots = slot_indices.to(device=device, dtype=torch.long)
    if slots.ndim != 1 or slots.shape[0] != batch_size:
        raise ValueError(
            f"slot_indices must be 1D of length {batch_size}, got {tuple(slots.shape)}"
        )
    if slots.numel() > 0 and (
        bool((slots < 0).any().item()) or bool((slots >= max_batch_size).any().item())
    ):
        raise ValueError(f"slot_indices must be in [0, {max_batch_size})")
    return slots


def _build_main_causal_mask(
    q_pos: Tensor,
    k_len: int,
    is_ragged: bool,
    device: torch.device,
    k_idx: Tensor | None = None,
) -> Tensor | None:
    """Build boolean mask `[B_or_1, 1, q_len, k_len]` where True means attend."""
    if k_idx is None:
        k_idx = torch.arange(k_len, device=device, dtype=torch.long)
    elif k_idx.shape[0] != k_len:
        k_idx = k_idx[:k_len]
    if is_ragged:
        # q_pos: [B, q_len] -> mask: [B, 1, q_len, k_len]
        return (k_idx.view(1, 1, 1, k_len) <= q_pos.unsqueeze(1).unsqueeze(-1))
    # Uniform positions: [q_len]
    q_len = q_pos.shape[0]
    if q_len == 1 and int(q_pos[0].item()) == k_len - 1:
        return None
    if q_len > 1 and q_len == k_len and torch.equal(q_pos, k_idx):
        return None
    return (k_idx.view(1, 1, 1, k_len) <= q_pos.view(1, 1, q_len, 1))


class BaseLoopedKVCache(ABC):
    """Abstract interface for depth-aware KV caches used by GQAAttention."""

    needs_commit: bool = False

    def set_step_hint(
        self,
        *,
        position_ids: Tensor | None = None,
        slot_indices: Tensor | None = None,
        max_pos: int | None = None,
        pos_val: int | None = None,
        slot_val: int | None = None,
        is_uniform_end: bool = False,
        is_contiguous_slots: bool = False,
    ) -> None:
        """Optional per-step metadata hint to avoid redundant syncs/masks across layers."""

    def clear_step_hint(self) -> None:
        """Clear any active per-step hint."""

    @property
    @abstractmethod
    def num_cached_layers(self) -> int:
        """Number of physical layer slots in the persistent main cache."""

    @abstractmethod
    def memory_footprint_bytes(self) -> int:
        """Persistent main cache footprint in bytes."""

    @abstractmethod
    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        position_ids: Tensor | None = None,
        step_idx: int | Tensor = 0,
        is_core: bool = False,
        slot_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Insert `(k, v)` and return `(k_all, v_all, optional_bool_attn_mask)`."""

    def commit_exit(
        self,
        slot_indices: Tensor | None = None,
        position_ids: Tensor | None = None,
        layers: str = "all",
        scratch_indices: Tensor | None = None,
    ) -> None:
        """Commit in-flight scratch KV states to the main cache on token exit."""

    @abstractmethod
    def reset(self) -> None:
        """Clear cached keys, values, and sequence bookkeeping."""


class RecycledFinalStateCache(BaseLoopedKVCache):
    """Default cache: each Core layer overwrites its KV slot on every loop iteration.

    Persistent memory footprint equals ``L_prelude + L_core + L_coda``, independent of `r`.
    """

    def __init__(
        self,
        config: LoopedTransformerConfig,
        batch_size: int,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.max_batch_size = batch_size
        self.max_seq_len = config.max_seq_len if max_seq_len is None else max_seq_len
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.prelude_layers = config.prelude_layers
        self.core_layers = config.core_layers
        self.device = torch.device(device)
        self.dtype = dtype

        num_layers = config.total_physical_layers
        shape = (num_layers, batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        self.k_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self._arange = torch.arange(self.max_seq_len, device=self.device, dtype=torch.long)
        self._hint: tuple[
            Tensor | None, Tensor | None, int | None, int | None, int | None, bool, bool
        ] | None = None
        self._cached_mask: Tensor | None = None
        self._cached_mask_key: tuple[Tensor | None, int] | None = None

    def _get_arange(self, length: int, device: torch.device) -> Tensor:
        if self._arange.device != device or self._arange.shape[0] < length:
            new_len = max(length, self.max_seq_len)
            self._arange = torch.arange(new_len, device=device, dtype=torch.long)
        return self._arange[:length]

    def set_step_hint(
        self,
        *,
        position_ids: Tensor | None = None,
        slot_indices: Tensor | None = None,
        max_pos: int | None = None,
        pos_val: int | None = None,
        slot_val: int | None = None,
        is_uniform_end: bool = False,
        is_contiguous_slots: bool = False,
    ) -> None:
        key = self._cached_mask_key
        eff_max = max_pos or -1
        if key is not None and (key[0] is not position_ids or key[1] != eff_max):
            self._cached_mask = None
            self._cached_mask_key = None
        self._hint = (
            position_ids,
            slot_indices,
            max_pos,
            pos_val,
            slot_val,
            is_uniform_end,
            is_contiguous_slots,
        )

    def clear_step_hint(self) -> None:
        self._hint = None
        self._cached_mask = None
        self._cached_mask_key = None

    @property
    def num_cached_layers(self) -> int:
        return self.k_cache.shape[0]

    def memory_footprint_bytes(self) -> int:
        return int(
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.clear_step_hint()

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        position_ids: Tensor | None = None,
        step_idx: int | Tensor = 0,
        is_core: bool = False,
        slot_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        del step_idx  # Always overwrites the layer slot in place.
        if layer_idx < 0 or layer_idx >= self.num_cached_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of bounds for {self.num_cached_layers} physical layers"
            )
        if is_core and not (self.prelude_layers <= layer_idx < self.prelude_layers + self.core_layers):
            raise ValueError(
                f"Core layer_idx {layer_idx} must be in [{self.prelude_layers}, "
                f"{self.prelude_layers + self.core_layers})"
            )
        bsz, _, q_len, _ = k.shape

        hint = self._hint
        use_hint = (
            hint is not None
            and hint[0] is position_ids
            and hint[1] is slot_indices
        )

        # Single-token decode fast path: zero-copy slice write/view, mask=None (all keys <= pos_i).
        if bsz == 1 and q_len == 1:
            if use_hint and hint is not None and hint[3] is not None:
                pos_i = hint[3]
                slot_i = (
                    hint[4]
                    if hint[4] is not None
                    else (0 if (slot_indices is None or self.max_batch_size == 1) else int(slot_indices.item()))
                )
            else:
                if position_ids is None:
                    pos_i = 0
                elif position_ids.ndim in (1, 2) and position_ids.numel() == 1:
                    pos_i = int(position_ids.item())
                else:
                    raise ValueError(
                        f"position_ids shape {tuple(position_ids.shape)} invalid for bsz=1, q_len=1"
                    )
                if slot_indices is None:
                    slot_i = 0
                elif slot_indices.ndim == 1 and slot_indices.shape[0] == 1:
                    slot_i = int(slot_indices.item())
                else:
                    raise ValueError(
                        f"slot_indices must be 1D of length 1, got {tuple(slot_indices.shape)}"
                    )
            if pos_i < 0 or pos_i >= self.max_seq_len:
                raise ValueError(
                    f"position_ids {pos_i} out of bounds for max_seq_len={self.max_seq_len}"
                )
            if slot_i < 0 or slot_i >= self.max_batch_size:
                raise ValueError(
                    f"slot_indices {slot_i} out of bounds for max_batch_size={self.max_batch_size}"
                )
            end_pos = pos_i + 1
            self.k_cache[layer_idx, slot_i, :, pos_i, :] = k[0, :, 0, :]
            self.v_cache[layer_idx, slot_i, :, pos_i, :] = v[0, :, 0, :]
            k_view = self.k_cache[layer_idx, slot_i : slot_i + 1, :, :end_pos, :]
            v_view = self.v_cache[layer_idx, slot_i : slot_i + 1, :, :end_pos, :]
            return k_view, v_view, None

        pos, is_ragged = _normalize_positions(
            position_ids, bsz, q_len, k.device, max_seq_len=self.max_seq_len
        )
        slots = _resolve_slots(slot_indices, bsz, self.max_batch_size, k.device)

        if is_ragged:
            hint_max_pos = hint[2] if (use_hint and hint is not None) else None
            is_uniform_end = hint[5] if (use_hint and hint is not None) else False
            is_contig = hint[6] if (use_hint and hint is not None) else False

            if q_len == 1:
                pos_1d = pos.squeeze(1)
                self.k_cache[layer_idx].permute(0, 2, 1, 3)[slots, pos_1d] = k.squeeze(2)
                self.v_cache[layer_idx].permute(0, 2, 1, 3)[slots, pos_1d] = v.squeeze(2)
            else:
                # Vectorized scatter for ragged per-slot positions (e.g. CDB).
                row_idx = slots.unsqueeze(1).expand(bsz, q_len)
                k_src = k.permute(0, 2, 1, 3)  # [B, T, H, D]
                v_src = v.permute(0, 2, 1, 3)
                self.k_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos] = k_src
                self.v_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos] = v_src

            max_pos = hint_max_pos if hint_max_pos is not None else (int(pos.max().item()) + 1)
            if is_contig:
                k_view = self.k_cache[layer_idx, :bsz, :, :max_pos, :]
                v_view = self.v_cache[layer_idx, :bsz, :, :max_pos, :]
            else:
                k_view = self.k_cache[layer_idx, slots, :, :max_pos, :]
                v_view = self.v_cache[layer_idx, slots, :, :max_pos, :]

            if q_len == 1 and is_uniform_end:
                return k_view, v_view, None
            if (
                use_hint
                and self._cached_mask_key is not None
                and self._cached_mask_key[0] is position_ids
                and self._cached_mask_key[1] == max_pos
            ):
                return k_view, v_view, self._cached_mask

            mask = _build_main_causal_mask(
                pos,
                max_pos,
                is_ragged=True,
                device=k.device,
                k_idx=self._get_arange(max_pos, k.device),
            )
            if use_hint:
                self._cached_mask = mask
                self._cached_mask_key = (position_ids, max_pos)
            return k_view, v_view, mask

        # Uniform positions across the batch.
        if slot_indices is None and bsz == self.max_batch_size:
            self.k_cache[layer_idx, :, :, pos, :] = k
            self.v_cache[layer_idx, :, :, pos, :] = v
            max_pos = int(pos.max().item()) + 1
            k_view = self.k_cache[layer_idx, :, :, :max_pos, :]
            v_view = self.v_cache[layer_idx, :, :, :max_pos, :]
        else:
            row_idx = slots.unsqueeze(1).expand(bsz, q_len)
            pos_exp = pos.unsqueeze(0).expand(bsz, q_len)
            self.k_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = k.permute(0, 2, 1, 3)
            self.v_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = v.permute(0, 2, 1, 3)
            max_pos = int(pos.max().item()) + 1
            k_view = self.k_cache[layer_idx, slots, :, :max_pos, :]
            v_view = self.v_cache[layer_idx, slots, :, :max_pos, :]

        mask = _build_main_causal_mask(
            pos,
            max_pos,
            is_ragged=False,
            device=k.device,
            k_idx=self._get_arange(max_pos, k.device),
        )
        return k_view, v_view, mask


class CopyOnExitCache(BaseLoopedKVCache):
    """Scratch-buffered KV cache that commits finalized (K, V) only when a token exits.

    Persistent main cache footprint equals ``L_prelude + L_core + L_coda``, independent of `r`.
    In-flight Core (and Coda) iterations write to a reusable scratch buffer until `commit_exit`.
    """

    needs_commit: bool = True

    def __init__(
        self,
        config: LoopedTransformerConfig,
        batch_size: int,
        max_seq_len: int | None = None,
        max_scratch_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.max_batch_size = batch_size
        self.max_seq_len = config.max_seq_len if max_seq_len is None else max_seq_len
        self.max_scratch_len = self.max_seq_len if max_scratch_len is None else max_scratch_len
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.prelude_layers = config.prelude_layers
        self.core_layers = config.core_layers
        self.coda_layers = config.coda_layers
        self.num_scratch_layers = config.core_layers + config.coda_layers
        self.device = torch.device(device)
        self.dtype = dtype

        num_layers = config.total_physical_layers
        main_shape = (num_layers, batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        scratch_shape = (
            self.num_scratch_layers,
            batch_size,
            self.n_kv_heads,
            self.max_scratch_len,
            self.head_dim,
        )
        self.k_cache = torch.zeros(main_shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(main_shape, device=self.device, dtype=self.dtype)
        self.k_scratch = torch.zeros(scratch_shape, device=self.device, dtype=self.dtype)
        self.v_scratch = torch.zeros(scratch_shape, device=self.device, dtype=self.dtype)
        self._last_scratch_len = torch.zeros(
            (self.num_scratch_layers, batch_size), device=self.device, dtype=torch.long
        )
        self._scratch_pending = torch.zeros(
            (self.num_scratch_layers, batch_size, self.max_scratch_len),
            device=self.device,
            dtype=torch.bool,
        )
        self._scratch_dirty = torch.zeros((batch_size,), device=self.device, dtype=torch.bool)
        self._layer_last_update_was_full = torch.zeros(
            (self.num_scratch_layers,), device=self.device, dtype=torch.bool
        )
        self._last_scratch_was_full = False
        self._arange = torch.arange(self.max_seq_len, device=self.device, dtype=torch.long)

    def _get_arange(self, length: int, device: torch.device) -> Tensor:
        if self._arange.device != device or self._arange.shape[0] < length:
            new_len = max(length, self.max_seq_len)
            self._arange = torch.arange(new_len, device=device, dtype=torch.long)
        return self._arange[:length]

    @property
    def num_cached_layers(self) -> int:
        return self.k_cache.shape[0]

    def memory_footprint_bytes(self) -> int:
        """Persistent main cache footprint in bytes (independent of `r`)."""
        return int(
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )

    def scratch_memory_bytes(self) -> int:
        return int(
            self.k_scratch.numel() * self.k_scratch.element_size()
            + self.v_scratch.numel() * self.v_scratch.element_size()
        )

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.k_scratch.zero_()
        self.v_scratch.zero_()
        self._last_scratch_len.zero_()
        self._scratch_pending.zero_()
        self._scratch_dirty.zero_()
        self._layer_last_update_was_full.zero_()
        self._last_scratch_was_full = False

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        position_ids: Tensor | None = None,
        step_idx: int | Tensor = 0,
        is_core: bool = False,
        slot_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        del step_idx
        if layer_idx < 0 or layer_idx >= self.num_cached_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of bounds for {self.num_cached_layers} physical layers"
            )
        if is_core and not (self.prelude_layers <= layer_idx < self.prelude_layers + self.core_layers):
            raise ValueError(
                f"Core layer_idx {layer_idx} must be in [{self.prelude_layers}, "
                f"{self.prelude_layers + self.core_layers})"
            )
        bsz, _, q_len, _ = k.shape
        pos, is_ragged = _normalize_positions(
            position_ids, bsz, q_len, k.device, max_seq_len=self.max_seq_len
        )
        if q_len > 1:
            if is_ragged:
                if not bool((pos[:, 1:] == pos[:, :-1] + 1).all().item()):
                    pos_sorted, _ = pos.sort(dim=-1)
                    if bool((pos_sorted[:, 1:] == pos_sorted[:, :-1]).any().item()):
                        raise ValueError(
                            "CopyOnExitCache.update does not allow duplicate position_ids within a row"
                        )
            else:
                if not bool((pos[1:] == pos[:-1] + 1).all().item()):
                    pos_sorted, _ = pos.sort()
                    if bool((pos_sorted[1:] == pos_sorted[:-1]).any().item()):
                        raise ValueError(
                            "CopyOnExitCache.update does not allow duplicate position_ids within a row"
                        )
        slots = _resolve_slots(slot_indices, bsz, self.max_batch_size, k.device)

        # Prelude writes directly to main cache (runs once before the loop).
        if layer_idx < self.prelude_layers:
            if is_ragged:
                row_idx = slots.unsqueeze(1).expand(bsz, q_len)
                self.k_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos] = k.permute(0, 2, 1, 3)
                self.v_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos] = v.permute(0, 2, 1, 3)
                max_pos = int(pos.max().item()) + 1
                k_view = self.k_cache[layer_idx, slots, :, :max_pos, :]
                v_view = self.v_cache[layer_idx, slots, :, :max_pos, :]
                mask = _build_main_causal_mask(
                    pos,
                    max_pos,
                    is_ragged=True,
                    device=k.device,
                    k_idx=self._get_arange(max_pos, k.device),
                )
                return k_view, v_view, mask

            row_idx = slots.unsqueeze(1).expand(bsz, q_len)
            pos_exp = pos.unsqueeze(0).expand(bsz, q_len)
            self.k_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = k.permute(0, 2, 1, 3)
            self.v_cache[layer_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = v.permute(0, 2, 1, 3)
            max_pos = int(pos.max().item()) + 1
            k_view = self.k_cache[layer_idx, slots, :, :max_pos, :]
            v_view = self.v_cache[layer_idx, slots, :, :max_pos, :]
            mask = _build_main_causal_mask(
                pos,
                max_pos,
                is_ragged=False,
                device=k.device,
                k_idx=self._get_arange(max_pos, k.device),
            )
            return k_view, v_view, mask

        # Core & Coda write to reusable scratch buffer; main cache is untouched until commit_exit.
        if q_len > self.max_scratch_len:
            raise ValueError(
                f"q_len ({q_len}) exceeds CopyOnExitCache max_scratch_len ({self.max_scratch_len})"
            )
        s_idx = layer_idx - self.prelude_layers
        if slot_indices is None and bsz == self.max_batch_size:
            self.k_scratch[s_idx, :, :, :q_len, :] = k
            self.v_scratch[s_idx, :, :, :q_len, :] = v
            self._last_scratch_len[s_idx] = q_len
            self._scratch_pending[s_idx].zero_()
            if q_len > 0:
                self._scratch_pending[s_idx, :, :q_len] = True
            self._scratch_dirty.fill_(q_len > 0)
            self._layer_last_update_was_full[s_idx] = q_len > 0
            self._last_scratch_was_full = bool(self._layer_last_update_was_full.all().item())
        else:
            self.k_scratch[s_idx, slots, :, :q_len, :] = k
            self.v_scratch[s_idx, slots, :, :q_len, :] = v
            self._last_scratch_len[s_idx, slots] = q_len
            self._scratch_pending[s_idx, slots] = False
            if q_len > 0:
                self._scratch_pending[s_idx, slots, :q_len] = True
            self._scratch_dirty[slots] = (self._last_scratch_len[:, slots] > 0).any(dim=0)
            self._layer_last_update_was_full[s_idx] = False
            self._last_scratch_was_full = False

        if is_ragged:
            # Main prefix covers strictly prior positions not duplicated in causal scratch.
            prefix_len = int(pos.max().item())
            if prefix_len == 0:
                if q_len == 1:
                    return k, v, None
                scratch_mask = pos.unsqueeze(1).unsqueeze(2) <= pos.unsqueeze(1).unsqueeze(3)
                return k, v, scratch_mask

            k_pre = self.k_cache[layer_idx, slots, :, :prefix_len, :]
            v_pre = self.v_cache[layer_idx, slots, :, :prefix_len, :]
            k_all = torch.cat([k_pre, k], dim=2)
            v_all = torch.cat([v_pre, v], dim=2)

            p_idx = self._get_arange(prefix_len, k.device)
            if q_len == 1:
                scr_mask = torch.ones((bsz, 1, 1, 1), device=k.device, dtype=torch.bool)
                pre_mask = p_idx.view(1, 1, 1, prefix_len) < pos.unsqueeze(1).unsqueeze(-1)
            elif bool((pos[:, 1:] == pos[:, :-1] + 1).all().item()):
                # Contiguous ascending chunk [start_b, ..., start_b + q_len - 1]:
                # attend to main cache strictly before start_b so scratch positions aren't doubled.
                q_idx = self._get_arange(q_len, k.device)
                scr_mask = (q_idx.view(1, 1, 1, q_len) <= q_idx.view(1, 1, q_len, 1)).expand(
                    bsz, 1, q_len, q_len
                )
                pre_mask = (
                    p_idx.view(1, 1, 1, prefix_len) < pos[:, :1].unsqueeze(1).unsqueeze(-1)
                ).expand(bsz, 1, q_len, prefix_len)
            else:
                # Non-contiguous or non-monotonic ragged positions: position-based causality.
                scr_mask = pos.unsqueeze(1).unsqueeze(2) <= pos.unsqueeze(1).unsqueeze(3)
                in_scr = torch.zeros((bsz, prefix_len), device=k.device, dtype=torch.bool)
                valid_s = pos < prefix_len
                if valid_s.any():
                    b_idx = (
                        torch.arange(bsz, device=k.device)
                        .unsqueeze(1)
                        .expand(bsz, q_len)[valid_s]
                    )
                    in_scr[b_idx, pos[valid_s]] = True
                pre_mask = (
                    p_idx.view(1, 1, 1, prefix_len) < pos.unsqueeze(1).unsqueeze(-1)
                ) & ~in_scr.view(bsz, 1, 1, prefix_len)
            return k_all, v_all, torch.cat([pre_mask, scr_mask], dim=-1)

        # Uniform positions.
        is_contig_asc = q_len == 1 or bool((pos[1:] == pos[:-1] + 1).all().item())
        if is_contig_asc:
            prefix_len = int(pos[0].item())
            if prefix_len == 0:
                # Prefill starting at position 0: SDPA can use is_causal=True when q_len > 1.
                return k, v, None

            k_pre = self.k_cache[layer_idx, slots, :, :prefix_len, :]
            v_pre = self.v_cache[layer_idx, slots, :, :prefix_len, :]
            k_all = torch.cat([k_pre, k], dim=2)
            v_all = torch.cat([v_pre, v], dim=2)

            if q_len == 1:
                return k_all, v_all, None

            pre_mask = torch.ones((1, 1, q_len, prefix_len), device=k.device, dtype=torch.bool)
            scr_mask = torch.tril(
                torch.ones((1, 1, q_len, q_len), device=k.device, dtype=torch.bool)
            )
            return k_all, v_all, torch.cat([pre_mask, scr_mask], dim=-1)

        # Non-contiguous or non-monotonic uniform 1D positions: position-based causality.
        prefix_len = int(pos.max().item())
        scr_mask = pos.view(1, 1, 1, q_len) <= pos.view(1, 1, q_len, 1)
        if prefix_len == 0:
            return k, v, scr_mask
        k_pre = self.k_cache[layer_idx, slots, :, :prefix_len, :]
        v_pre = self.v_cache[layer_idx, slots, :, :prefix_len, :]
        k_all = torch.cat([k_pre, k], dim=2)
        v_all = torch.cat([v_pre, v], dim=2)
        p_idx = self._get_arange(prefix_len, k.device)
        in_scr = torch.zeros((prefix_len,), device=k.device, dtype=torch.bool)
        valid_s = pos < prefix_len
        if valid_s.any():
            in_scr[pos[valid_s]] = True
        pre_mask = (
            p_idx.view(1, 1, 1, prefix_len) < pos.view(1, 1, q_len, 1)
        ) & ~in_scr.view(1, 1, 1, prefix_len)
        return k_all, v_all, torch.cat([pre_mask, scr_mask], dim=-1)

    def commit_exit(
        self,
        slot_indices: Tensor | None = None,
        position_ids: Tensor | None = None,
        layers: str = "all",
        scratch_indices: Tensor | None = None,
    ) -> None:
        """Atomically copy finalized Core and/or Coda scratch (K, V) into the main cache."""
        if layers == "all":
            start_s, end_s = 0, self.num_scratch_layers
        elif layers == "core":
            start_s, end_s = 0, self.core_layers
        elif layers == "coda":
            start_s, end_s = self.core_layers, self.num_scratch_layers
        else:
            raise ValueError(f"layers must be 'all', 'core', or 'coda', got {layers!r}")

        if position_ids is None:
            raise ValueError("CopyOnExitCache.commit_exit requires position_ids")
        pos = position_ids.to(device=self.device, dtype=torch.long)
        if pos.numel() > 0 and bool((pos < 0).any().item()):
            raise ValueError("position_ids must be non-negative")
        if pos.numel() > 0 and bool((pos >= self.max_seq_len).any().item()):
            raise ValueError(f"position_ids out of bounds for max_seq_len={self.max_seq_len}")
        group_is_full = start_s == end_s or (
            bool(self._layer_last_update_was_full[start_s:end_s].all().item())
            and bool((self._last_scratch_len[start_s:end_s] > 0).all().item())
            and bool(self._scratch_pending[start_s:end_s].any(dim=-1).all().item())
        )
        if pos.ndim == 1:
            q_len = pos.shape[0]
            if slot_indices is None:
                if not group_is_full:
                    raise ValueError(
                        "CopyOnExitCache.commit_exit requires explicit slot_indices when "
                        "not all cache slots were written by the latest scratch update"
                    )
                slots = torch.arange(self.max_batch_size, device=self.device, dtype=torch.long)
            else:
                slots = slot_indices.to(device=self.device, dtype=torch.long)
                if slots.ndim != 1:
                    raise ValueError(
                        f"slot_indices must be 1D, got shape {tuple(slots.shape)}"
                    )
                if slots.numel() > 0 and (
                    bool((slots < 0).any().item())
                    or bool((slots >= self.max_batch_size).any().item())
                ):
                    raise ValueError(f"slot_indices must be in [0, {self.max_batch_size})")
            bsz = slots.shape[0]
            pos_2d = pos.unsqueeze(0).expand(bsz, q_len)
        elif pos.ndim == 2:
            bsz, q_len = pos.shape
            if slot_indices is None and (not group_is_full or bsz != self.max_batch_size):
                raise ValueError(
                    "CopyOnExitCache.commit_exit requires explicit slot_indices when "
                    "not all cache slots were written by the latest scratch update"
                )
            slots = _resolve_slots(slot_indices, bsz, self.max_batch_size, self.device)
            pos_2d = pos
        else:
            raise ValueError(f"position_ids must be 1D or 2D, got shape {tuple(pos.shape)}")

        scr_idx: Tensor | None = None
        if scratch_indices is not None:
            scr_idx = scratch_indices.to(device=self.device, dtype=torch.long)
            if scr_idx.ndim != 1 or scr_idx.shape[0] != q_len:
                raise ValueError(
                    f"scratch_indices must be 1D of length {q_len}, got {tuple(scr_idx.shape)}"
                )
            if scr_idx.numel() > 0 and bool((scr_idx < 0).any().item()):
                raise ValueError("scratch_indices must be non-negative")
            if scr_idx.numel() > 1 and int(torch.unique(scr_idx).numel()) != int(scr_idx.numel()):
                raise ValueError("scratch_indices must not contain duplicates")

        if start_s < end_s and bsz > 0 and q_len > 0:
            min_written = int(self._last_scratch_len[start_s:end_s, slots].min().item())
            if scr_idx is None:
                if min_written < q_len:
                    raise ValueError(
                        f"CopyOnExitCache.commit_exit requested q_len={q_len} but slot scratch "
                        f"only holds {min_written} token(s)"
                    )
                pending_req = self._scratch_pending[start_s:end_s, slots, :q_len]
            else:
                max_scr = int(scr_idx.max().item())
                if max_scr >= min_written:
                    raise ValueError(
                        f"CopyOnExitCache.commit_exit scratch_indices max {max_scr} >= "
                        f"slot scratch length {min_written}"
                    )
                pending_req = self._scratch_pending[start_s:end_s, slots][:, :, scr_idx]
            if not bool(pending_req.all().item()):
                raise ValueError(
                    "CopyOnExitCache.commit_exit requested scratch token(s) that are not pending "
                    "(already committed or never written)"
                )

            row_idx = slots.unsqueeze(1).expand(bsz, q_len)
            for s_idx in range(start_s, end_s):
                main_idx = self.prelude_layers + s_idx
                if scr_idx is None:
                    k_src = self.k_scratch[s_idx, slots, :, :q_len, :].permute(0, 2, 1, 3)
                    v_src = self.v_scratch[s_idx, slots, :, :q_len, :].permute(0, 2, 1, 3)
                else:
                    k_src = self.k_scratch[s_idx, slots][:, :, scr_idx, :].permute(0, 2, 1, 3)
                    v_src = self.v_scratch[s_idx, slots][:, :, scr_idx, :].permute(0, 2, 1, 3)
                self.k_cache[main_idx].permute(0, 2, 1, 3)[row_idx, pos_2d] = k_src
                self.v_cache[main_idx].permute(0, 2, 1, 3)[row_idx, pos_2d] = v_src

            if scr_idx is None:
                self._scratch_pending[start_s:end_s, slots, :q_len] = False
            else:
                slot_col = slots.unsqueeze(1)
                scr_row = scr_idx.unsqueeze(0)
                for s_idx in range(start_s, end_s):
                    self._scratch_pending[s_idx, slot_col, scr_row] = False
            still_pending = self._scratch_pending[start_s:end_s, slots, :].any(dim=-1)
            sub_len = self._last_scratch_len[start_s:end_s, slots]
            self._last_scratch_len[start_s:end_s, slots] = torch.where(
                still_pending, sub_len, torch.zeros_like(sub_len)
            )
            layer_pending = self._scratch_pending[start_s:end_s]
            uniform_pending = (layer_pending == layer_pending[:, :1, :]).all(dim=(1, 2))
            any_pending_all_slots = layer_pending.any(dim=-1).all(dim=1)
            self._layer_last_update_was_full[start_s:end_s] &= (
                (self._last_scratch_len[start_s:end_s] > 0).all(dim=1)
                & any_pending_all_slots
                & uniform_pending
            )

        if bsz > 0:
            if self.num_scratch_layers > 0:
                self._scratch_dirty[slots] = (self._last_scratch_len[:, slots] > 0).any(dim=0)
            else:
                self._scratch_dirty[slots] = False
        self._last_scratch_was_full = (
            bool(self._layer_last_update_was_full.all().item())
            if self.num_scratch_layers > 0
            else False
        )


class ExactDepthCache(BaseLoopedKVCache):
    """Exact depth-indexed cache (`L_prelude + r * L_core + L_coda`) for fixed-depth parity checks."""

    def __init__(
        self,
        config: LoopedTransformerConfig,
        batch_size: int,
        num_steps: int,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.config = config
        self.max_batch_size = batch_size
        self.num_steps = num_steps
        self.max_seq_len = config.max_seq_len if max_seq_len is None else max_seq_len
        self.prelude_layers = config.prelude_layers
        self.core_layers = config.core_layers
        self.coda_layers = config.coda_layers
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        total_slots = self.prelude_layers + num_steps * self.core_layers + self.coda_layers
        shape = (total_slots, batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        self.k_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self._arange = torch.arange(self.max_seq_len, device=self.device, dtype=torch.long)

    def _get_arange(self, length: int, device: torch.device) -> Tensor:
        if self._arange.device != device or self._arange.shape[0] < length:
            new_len = max(length, self.max_seq_len)
            self._arange = torch.arange(new_len, device=device, dtype=torch.long)
        return self._arange[:length]

    @property
    def num_cached_layers(self) -> int:
        return self.k_cache.shape[0]

    def memory_footprint_bytes(self) -> int:
        return int(
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()

    def _slot_idx(self, layer_idx: int, step_idx: int | Tensor, is_core: bool) -> int:
        total_phys = self.prelude_layers + self.core_layers + self.coda_layers
        if layer_idx < 0 or layer_idx >= total_phys:
            raise ValueError(
                f"layer_idx {layer_idx} out of bounds for {total_phys} physical layers"
            )
        if is_core:
            if not (self.prelude_layers <= layer_idx < self.prelude_layers + self.core_layers):
                raise ValueError(
                    f"Core layer_idx {layer_idx} must be in [{self.prelude_layers}, "
                    f"{self.prelude_layers + self.core_layers})"
                )
            if isinstance(step_idx, Tensor):
                if step_idx.numel() != 1:
                    raise ValueError(
                        f"ExactDepthCache requires scalar step_idx, got shape {tuple(step_idx.shape)}"
                    )
                step_i = int(step_idx.item())
            else:
                step_i = int(step_idx)
            if step_i < 0 or step_i >= self.num_steps:
                raise ValueError(f"step_idx {step_i} must be in [0, {self.num_steps})")
            offset = layer_idx - self.prelude_layers
            return self.prelude_layers + step_i * self.core_layers + offset
        if layer_idx < self.prelude_layers:
            return layer_idx
        if layer_idx < self.prelude_layers + self.core_layers:
            raise ValueError(
                f"Core layer_idx {layer_idx} requires is_core=True in ExactDepthCache"
            )
        coda_offset = layer_idx - (self.prelude_layers + self.core_layers)
        return self.prelude_layers + self.num_steps * self.core_layers + coda_offset

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        position_ids: Tensor | None = None,
        step_idx: int | Tensor = 0,
        is_core: bool = False,
        slot_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, _, q_len, _ = k.shape
        pos, is_ragged = _normalize_positions(
            position_ids, bsz, q_len, k.device, max_seq_len=self.max_seq_len
        )
        slots = _resolve_slots(slot_indices, bsz, self.max_batch_size, k.device)
        buf_idx = self._slot_idx(layer_idx, step_idx, is_core)

        if is_ragged:
            row_idx = slots.unsqueeze(1).expand(bsz, q_len)
            self.k_cache[buf_idx].permute(0, 2, 1, 3)[row_idx, pos] = k.permute(0, 2, 1, 3)
            self.v_cache[buf_idx].permute(0, 2, 1, 3)[row_idx, pos] = v.permute(0, 2, 1, 3)
            max_pos = int(pos.max().item()) + 1
            k_view = self.k_cache[buf_idx, slots, :, :max_pos, :]
            v_view = self.v_cache[buf_idx, slots, :, :max_pos, :]
            mask = _build_main_causal_mask(
                pos,
                max_pos,
                is_ragged=True,
                device=k.device,
                k_idx=self._get_arange(max_pos, k.device),
            )
            return k_view, v_view, mask

        row_idx = slots.unsqueeze(1).expand(bsz, q_len)
        pos_exp = pos.unsqueeze(0).expand(bsz, q_len)
        self.k_cache[buf_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = k.permute(0, 2, 1, 3)
        self.v_cache[buf_idx].permute(0, 2, 1, 3)[row_idx, pos_exp] = v.permute(0, 2, 1, 3)
        max_pos = int(pos.max().item()) + 1
        k_view = self.k_cache[buf_idx, slots, :, :max_pos, :]
        v_view = self.v_cache[buf_idx, slots, :, :max_pos, :]
        mask = _build_main_causal_mask(
            pos,
            max_pos,
            is_ragged=False,
            device=k.device,
            k_idx=self._get_arange(max_pos, k.device),
        )
        return k_view, v_view, mask


def create_kv_cache(
    config: LoopedTransformerConfig,
    batch_size: int,
    max_seq_len: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    num_steps: int | None = None,
    mode: str | None = None,
    max_scratch_len: int | None = None,
) -> BaseLoopedKVCache:
    """Factory creating the requested depth-aware KV cache."""
    eff_mode = config.kv_cache_mode if mode is None else mode
    if eff_mode == "recycled":
        return RecycledFinalStateCache(
            config=config,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )
    if eff_mode == "copy_on_exit":
        return CopyOnExitCache(
            config=config,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            max_scratch_len=max_scratch_len,
            device=device,
            dtype=dtype,
        )
    if eff_mode == "exact_depth":
        r = config.default_r if num_steps is None else num_steps
        return ExactDepthCache(
            config=config,
            batch_size=batch_size,
            num_steps=r,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"Unknown kv_cache_mode: {eff_mode!r}")
