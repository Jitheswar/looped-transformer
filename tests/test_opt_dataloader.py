"""Regression and parity tests for optimized memmap, SFT, and ChatML data loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from looped_tf.chat_template import (
    IGNORE_INDEX,
    encode_chat_example,
    encode_chat_tokens,
    pack_chat_examples,
)
from looped_tf.data import MemmapShardDataset
from looped_tf.sft_data import SFTBatchLoader, SFTDatasetSpec
from looped_tf.tokenizer import LoopedTokenizer


def _write_raw_shards(
    out_dir: Path,
    *,
    dtype: str,
    vocab_size: int,
    shard_arrays: list[np.ndarray],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    total = 0
    for idx, arr in enumerate(shard_arrays):
        fname = f"train_{idx:04d}.bin"
        arr.astype(dtype, copy=False).tofile(out_dir / fname)
        entries.append({"file": fname, "num_tokens": int(arr.size)})
        total += int(arr.size)
    meta = {
        "dtype": dtype,
        "vocab_size": vocab_size,
        "eos_id": 0,
        "train_shards": entries,
        "val_shards": [],
        "total_train_tokens": total,
        "total_val_tokens": 0,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize(
    "dtype,high_val,vocab_size",
    [
        ("uint16", 65535, 50304),
        ("uint32", 2_200_000_000, 2_200_000_001),
    ],
)
def test_memmap_unsigned_to_int64_bit_exact_parity(
    tmp_path: Path, dtype: str, high_val: int, vocab_size: int
) -> None:
    """Verify lossless unsigned -> int64 widening across CPU and CUDA (including high-bit values)."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, min(vocab_size, 50000), size=2048, dtype=np.dtype(dtype))
    # Inject values above signed int16/int32 max to catch any signed-cast bugs.
    arr[0] = high_val
    arr[17] = high_val - 1
    arr[513] = 0
    shard_dir = tmp_path / f"shards_{dtype}"
    _write_raw_shards(shard_dir, dtype=dtype, vocab_size=vocab_size, shard_arrays=[arr])

    bs, seq = 4, 16
    devices: list[torch.device | None] = [None, torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda", 0))

    for dev in devices:
        for pin in (False, True):
            loader = MemmapShardDataset(
                shard_dir, split="train", batch_size=bs, seq_len=seq, pin_memory=pin
            )
            x, y = loader.next_batch(device=dev)
            expected_buf = np.asarray(arr[: bs * seq + 1], dtype=np.int64)
            expected_x = torch.from_numpy(expected_buf[:-1]).view(bs, seq)
            expected_y = torch.from_numpy(expected_buf[1:]).view(bs, seq)

            assert x.dtype == torch.long and y.dtype == torch.long
            if dev is not None:
                assert x.device == dev and y.device == dev
            elif pin and torch.cuda.is_available():
                assert x.is_pinned() and y.is_pinned()
            assert torch.equal(x.cpu(), expected_x)
            assert torch.equal(y.cpu(), expected_y)
            assert int(x[0, 0].item()) == high_val


class _IndexedMemmapDataset(Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, int]]]):
    """Deterministic indexed view over MemmapShardDataset positions for multi-worker testing."""

    def __init__(
        self,
        data_dir: Path,
        batch_size: int,
        seq_len: int,
        rank: int,
        world_size: int,
        positions: list[tuple[int, int, int]],
    ) -> None:
        self.data_dir = str(data_dir)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.positions = positions
        self._reader: MemmapShardDataset | None = None

    def _get_reader(self) -> MemmapShardDataset:
        if self._reader is None:
            self._reader = MemmapShardDataset(
                self.data_dir,
                split="train",
                batch_size=self.batch_size,
                seq_len=self.seq_len,
                rank=self.rank,
                world_size=self.world_size,
                pin_memory=False,
            )
        return self._reader

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        shard_idx, token_offset, epoch = self.positions[idx]
        reader = self._get_reader()
        reader.load_state_dict(
            {"shard_idx": shard_idx, "token_offset": token_offset, "epoch": epoch}
        )
        x, y = reader.next_batch(device=None)
        return x, y, reader.state_dict()


def _precompute_positions(
    data_dir: Path, batch_size: int, seq_len: int, world_size: int, num_steps: int
) -> list[tuple[int, int, int]]:
    probe = MemmapShardDataset(
        data_dir, split="train", batch_size=batch_size, seq_len=seq_len, rank=0, world_size=world_size, pin_memory=False
    )
    positions: list[tuple[int, int, int]] = []
    for _ in range(num_steps):
        probe._advance_to_valid_position()
        positions.append((probe.shard_idx, probe.token_offset, probe.epoch))
        probe.token_offset += probe.global_stride
    return positions


def test_multi_worker_dataloader_deterministic_resume(tmp_path: Path) -> None:
    """Verify exact (shard_idx, token_offset, epoch) resume across multi-worker persistent DataLoaders."""
    rng = np.random.default_rng(123)
    shards = [
        rng.integers(0, 1000, size=300, dtype=np.uint16),
        rng.integers(0, 1000, size=270, dtype=np.uint16),
    ]
    shard_dir = tmp_path / "mw_shards"
    _write_raw_shards(shard_dir, dtype="uint16", vocab_size=1024, shard_arrays=shards)

    bs, seq, world_size, total_steps, split_step = 2, 16, 2, 16, 7
    positions = _precompute_positions(shard_dir, bs, seq, world_size, total_steps)
    # Ensure the schedule crosses both a shard boundary and an epoch wraparound.
    assert any(s == 1 for s, _, _ in positions)
    assert any(e >= 1 for _, _, e in positions)

    for rank in range(world_size):
        ref_ds = _IndexedMemmapDataset(shard_dir, bs, seq, rank, world_size, positions)
        ref_dl = DataLoader(
            ref_ds,
            batch_size=None,
            num_workers=2,
            persistent_workers=True,
            pin_memory=torch.cuda.is_available(),
        )
        ref_batches = [(x.clone(), y.clone(), dict(st)) for x, y, st in ref_dl]
        assert len(ref_batches) == total_steps

        # Interrupt after `split_step` batches and save the exact next cursor state.
        it = iter(ref_dl)
        pre_state: dict[str, int] | None = None
        for _ in range(split_step):
            _, _, pre_state = next(it)
        del it, ref_dl
        assert pre_state is not None

        # Rebuild position tail starting from the exact saved cursor state (no overlap, no gap).
        probe = MemmapShardDataset(
            shard_dir, split="train", batch_size=bs, seq_len=seq, rank=rank, world_size=world_size, pin_memory=False
        )
        probe.load_state_dict(pre_state)
        resumed_positions: list[tuple[int, int, int]] = []
        for _ in range(total_steps - split_step):
            probe._advance_to_valid_position()
            resumed_positions.append((probe.shard_idx, probe.token_offset, probe.epoch))
            probe.token_offset += probe.global_stride

        res_ds = _IndexedMemmapDataset(shard_dir, bs, seq, rank, world_size, resumed_positions)
        res_dl = DataLoader(
            res_ds,
            batch_size=None,
            num_workers=2,
            persistent_workers=True,
            pin_memory=torch.cuda.is_available(),
        )
        res_batches = [(x.clone(), y.clone(), dict(st)) for x, y, st in res_dl]
        assert len(res_batches) == total_steps - split_step

        for offset, (rx, ry, rst) in enumerate(res_batches):
            ref_x, ref_y, ref_st = ref_batches[split_step + offset]
            assert torch.equal(rx, ref_x), f"rank={rank} step={split_step + offset} input mismatch"
            assert torch.equal(ry, ref_y), f"rank={rank} step={split_step + offset} target mismatch"
            assert rst == ref_st, f"rank={rank} step={split_step + offset} state mismatch: {rst} != {ref_st}"


def test_chat_template_boundary_cache_and_batched_packing_parity() -> None:
    """Verify boundary cache isolation and batched pack_chat_examples parity (incl. fallback tokenizer)."""
    tok_path = Path(__file__).resolve().parent.parent / "tokenizers" / "looped_50k" / "tokenizer.json"
    if tok_path.is_file():
        tok = LoopedTokenizer(f"hf:{tok_path}")
    else:
        tok = LoopedTokenizer("byte")

    convs = [
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 3 * 7?"},
            {"role": "assistant", "thinking": "3 * 7 = 21.", "content": "21"},
        ],
        [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Empty prompt response."},
        ],
        [
            {"role": "user", "content": "Write hello."},
            {"role": "assistant", "content": "hello"},
        ],
    ] * 12

    # Batched packing (encode_chunk_size=64) must match unbatched packing (encode_chunk_size=1) bit-for-bit.
    batched = list(pack_chat_examples(convs, tok, seq_len=48, drop_last=False, encode_chunk_size=64))
    single = list(pack_chat_examples(convs, tok, seq_len=48, drop_last=False, encode_chunk_size=1))
    assert batched == single
    assert len(batched) > 1

    # Verify duck-typed tokenizer without `encode_batch` works identically.
    class _MinimalTok:
        def __init__(self, inner: LoopedTokenizer) -> None:
            self._inner = inner
            self.eos_id = inner.eos_id
            self.pad_id = inner.pad_id

        def encode(self, text: str) -> list[int]:
            return self._inner.encode(text)

        def token_to_id(self, token: str) -> int | None:
            return self._inner.token_to_id(token)

    mini = _MinimalTok(tok)
    assert list(pack_chat_examples(convs[:4], mini, seq_len=48, drop_last=False)) == list(
        pack_chat_examples(convs[:4], tok, seq_len=48, drop_last=False)
    )

    # Distinct tokenizer instances (byte vs hf) must never collide in the boundary cache.
    byte_tok = LoopedTokenizer("byte")
    t_byte, m_byte = encode_chat_tokens(convs[0], byte_tok)
    t_tok, m_tok = encode_chat_tokens(convs[0], tok)
    assert len(t_byte) == len(m_byte) and len(t_tok) == len(m_tok)
    if tok.backend != "byte":
        assert t_byte != t_tok

    # Verify encode_chat_example consistency on repeated calls (cache hit).
    assert encode_chat_example(convs[0], tok) == encode_chat_example(convs[0], tok)


@pytest.mark.parametrize("packing", [True, False])
def test_sft_batch_loader_pinned_async_and_skip_resume(tmp_path: Path, packing: bool) -> None:
    """Verify SFTBatchLoader returns pinned CPU tensors (when CUDA present) and resumes bit-exactly."""
    tok = LoopedTokenizer("byte")
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: what is {i} + 1?"},
                {"role": "assistant", "content": f"Answer: {i + 1}."},
            ]
        }
        for i in range(40)
    ]
    jsonl_path = tmp_path / "sft.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    specs = [SFTDatasetSpec("syn", str(jsonl_path), weight=1.0)]

    ref_loader = SFTBatchLoader(
        specs, tok, batch_size=2, seq_len=128, packing=packing, seed=99, pin_memory=True
    )
    ref_batches = []
    for _ in range(8):
        x, y = ref_loader.next_batch(device=None)
        assert x.shape == (2, 128) and y.shape == (2, 128)
        assert x.dtype == torch.long and y.dtype == torch.long
        if torch.cuda.is_available():
            assert x.is_pinned() and y.is_pinned()
        ref_batches.append((x.clone(), y.clone()))

    # Save state at batch 4, restore into a brand new loader, verify batches 4..7 match identically.
    mid_loader = SFTBatchLoader(
        specs, tok, batch_size=2, seq_len=128, packing=packing, seed=99, pin_memory=True
    )
    for _ in range(4):
        mid_loader.next_batch(device=None)
    saved = mid_loader.state_dict()
    assert saved["batches_emitted"] == 4

    resumed_loader = SFTBatchLoader(
        specs, tok, batch_size=2, seq_len=128, packing=packing, seed=99, pin_memory=False
    )
    resumed_loader.load_state_dict(saved)
    assert resumed_loader.batches_emitted == 4
    assert resumed_loader.examples_consumed == saved["examples_consumed"]

    for idx in range(4, 8):
        rx, ry = resumed_loader.next_batch(device=None)
        assert not rx.is_pinned() and not ry.is_pinned()
        assert torch.equal(rx, ref_batches[idx][0])
        assert torch.equal(ry, ref_batches[idx][1])
        assert (ry != IGNORE_INDEX).any()

    if torch.cuda.is_available():
        cuda_loader = SFTBatchLoader(
            specs, tok, batch_size=2, seq_len=128, packing=packing, seed=99, pin_memory=True
        )
        cx, cy = cuda_loader.next_batch(device=torch.device("cuda", 0))
        assert cx.is_cuda and cy.is_cuda
        assert torch.equal(cx.cpu(), ref_batches[0][0])
        assert torch.equal(cy.cpu(), ref_batches[0][1])
