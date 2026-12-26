"""Zero-copy pre-tokenized binary memmap dataloader with exact distributed state serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor

_DTYPE_MAP = {
    "uint16": np.uint16,
    "uint32": np.uint32,
}

_TORCH_SHARD_DTYPE_MAP: dict[str, torch.dtype] = {}
if hasattr(torch, "uint16"):
    _TORCH_SHARD_DTYPE_MAP["uint16"] = torch.uint16
if hasattr(torch, "uint32"):
    _TORCH_SHARD_DTYPE_MAP["uint32"] = torch.uint32


def load_data_meta(data_dir: str | Path) -> dict[str, Any]:
    meta_path = Path(data_dir) / "meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"Expected JSON object in {meta_path}")
    return meta


def has_split(data_dir: str | Path, split: str) -> bool:
    """Return True if `data_dir` contains at least one non-empty `<split>_*.bin` shard."""
    root = Path(data_dir)
    if not root.is_dir():
        return False
    meta_path = root / "meta.json"
    if meta_path.is_file():
        meta = load_data_meta(root)
        key = f"{split}_shards"
        shards = meta.get(key)
        if isinstance(shards, list):
            return any((root / s["file"]).is_file() and int(s["num_tokens"]) > 0 for s in shards)
    return any(p.stat().st_size > 0 for p in root.glob(f"{split}_*.bin"))


class MemmapShardDataset:
    """Deterministic zero-copy memmap shard reader with rank sharding and exact state resume.

    Each call to `next_batch()` advances the global cursor by `world_size * batch_size * seq_len`
    tokens so rank slices are strictly disjoint, while serializing `{shard_idx, token_offset, epoch}`
    guarantees bit-exact resumption with zero skipped or repeated batches.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        batch_size: int = 4,
        seq_len: int = 128,
        rank: int = 0,
        world_size: int = 1,
        pin_memory: bool = True,
        dtype: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: rank={rank}, world_size={world_size}")

        self.data_dir = Path(data_dir)
        self.split = split
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.pin_memory = pin_memory

        self.local_tokens = batch_size * seq_len
        self.global_stride = world_size * self.local_tokens

        meta_path = self.data_dir / "meta.json"
        if meta_path.is_file():
            meta = load_data_meta(self.data_dir)
            dtype_name = str(meta["dtype"]) if dtype is None else dtype
            shard_entries = meta.get(f"{split}_shards", [])
            shard_paths = [self.data_dir / e["file"] for e in shard_entries]
            self.vocab_size: int | None = int(meta["vocab_size"]) if "vocab_size" in meta else None
            self.eos_id: int | None = int(meta["eos_id"]) if "eos_id" in meta else None
        else:
            if dtype is None:
                raise FileNotFoundError(
                    f"Missing {meta_path}; pass explicit `dtype` ('uint16' or 'uint32') to load raw shards."
                )
            dtype_name = dtype
            shard_paths = sorted(self.data_dir.glob(f"{split}_*.bin"))
            self.vocab_size = None
            self.eos_id = None

        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"Unsupported shard dtype {dtype_name!r}; expected one of {sorted(_DTYPE_MAP)}")
        self.dtype_name = dtype_name
        self.np_dtype = _DTYPE_MAP[dtype_name]

        if not shard_paths:
            raise FileNotFoundError(f"No {split} shards found in {self.data_dir}")

        self.shard_paths: list[Path] = shard_paths
        self.shards: list[np.ndarray] = [
            np.memmap(p, dtype=self.np_dtype, mode="r")
            if p.stat().st_size > 0
            else np.empty(0, dtype=self.np_dtype)
            for p in self.shard_paths
        ]
        self.shard_lengths: list[int] = [int(s.shape[0]) for s in self.shards]

        if not any(length >= self.global_stride + 1 for length in self.shard_lengths):
            raise ValueError(
                f"No {split} shard in {self.data_dir} is large enough for "
                f"global_stride + 1 = {self.global_stride + 1} tokens (lengths={self.shard_lengths})"
            )

        self.shard_idx: int = 0
        self.token_offset: int = 0
        self.epoch: int = 0

    def _advance_to_valid_position(self) -> None:
        while self.token_offset + self.global_stride + 1 > self.shard_lengths[self.shard_idx]:
            self.shard_idx += 1
            self.token_offset = 0
            if self.shard_idx >= len(self.shards):
                self.shard_idx = 0
                self.epoch += 1

    def next_batch(self, device: torch.device | str | None = None) -> tuple[Tensor, Tensor]:
        """Read the next deterministic `(input_ids, targets)` batch of shape `[B, T]` (`torch.long`)."""
        self._advance_to_valid_position()

        shard = self.shards[self.shard_idx]
        rank_base = self.token_offset + self.rank * self.local_tokens
        n_tok = self.local_tokens + 1
        src = shard[rank_base : rank_base + n_tok]
        self.token_offset += self.global_stride

        dev = torch.device(device) if device is not None else None
        is_cuda_target = dev is not None and dev.type == "cuda"
        use_pin = self.pin_memory and torch.cuda.is_available() and (dev is None or is_cuda_target)

        if is_cuda_target and self.dtype_name in _TORCH_SHARD_DTYPE_MAP:
            # Copy raw uint16/uint32 directly into a single pinned host buffer, perform one
            # async H2D DMA transfer (4x smaller than int64, 8x smaller than two overlapped slices),
            # then widen losslessly to int64 on the GPU.
            t_host = torch.empty(n_tok, dtype=_TORCH_SHARD_DTYPE_MAP[self.dtype_name], pin_memory=use_pin)
            np.copyto(t_host.numpy(), src)
            t_gpu = t_host.to(device=dev, non_blocking=use_pin).to(torch.long)
            return t_gpu[:-1].view(self.batch_size, self.seq_len), t_gpu[1:].view(self.batch_size, self.seq_len)

        # Allocate once (pinned when applicable) and widen directly into the destination buffer
        # to avoid the intermediate pageable copy + second .pin_memory() copy.
        t_buf = torch.empty(n_tok, dtype=torch.long, pin_memory=use_pin)
        np.copyto(t_buf.numpy(), src)

        if dev is not None:
            t_buf = t_buf.to(device=dev, dtype=torch.long, non_blocking=(is_cuda_target and use_pin))

        return t_buf[:-1].view(self.batch_size, self.seq_len), t_buf[1:].view(self.batch_size, self.seq_len)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        return self

    def __next__(self) -> tuple[Tensor, Tensor]:
        return self.next_batch()

    def state_dict(self) -> dict[str, int]:
        """Return exact cursor position for deterministic checkpoint resume."""
        return {
            "shard_idx": int(self.shard_idx),
            "token_offset": int(self.token_offset),
            "epoch": int(self.epoch),
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore exact cursor position saved by `state_dict()`."""
        for key in ("shard_idx", "token_offset", "epoch"):
            if key not in state:
                raise KeyError(f"Missing key {key!r} in MemmapShardDataset state_dict")
        shard_idx = int(state["shard_idx"])
        token_offset = int(state["token_offset"])
        epoch = int(state["epoch"])
        if not (0 <= shard_idx < len(self.shards)):
            raise ValueError(f"shard_idx {shard_idx} out of range [0, {len(self.shards)})")
        if token_offset < 0:
            raise ValueError(f"token_offset must be >= 0, got {token_offset}")
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self.shard_idx = shard_idx
        self.token_offset = token_offset
        self.epoch = epoch
