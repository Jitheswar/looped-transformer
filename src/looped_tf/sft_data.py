"""Lazy-import SFT chat dataset adapters, weighted mixing, and resumable batch loader.

Keep ``datasets`` lazily imported inside HF streaming iterators so offline tests and
core imports never require network access or optional HuggingFace dependencies.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor

from .chat_template import (
    IGNORE_INDEX,
    encode_chat_example,
    pack_chat_examples,
)
from .config import VALID_DTYPES, VALID_OPTIMIZERS, VALID_STRATEGIES
from .data_mix import _UniqueKeySafeLoader, split_inline_think
from .tokenizer import LoopedTokenizer

VALID_SFT_FORMATS: frozenset[str] = frozenset({"auto", "messages", "openr1_math", "sharegpt"})

_BUILTIN_ALIASES: dict[str, tuple[str, str]] = {
    "smoltalk": ("hf:HuggingFaceTB/smoltalk:all@train", "messages"),
    "HuggingFaceTB/smoltalk": ("hf:HuggingFaceTB/smoltalk:all@train", "messages"),
    "tulu3": ("hf:allenai/tulu-3-sft-mixture@train", "messages"),
    "tulu-3": ("hf:allenai/tulu-3-sft-mixture@train", "messages"),
    "allenai/tulu-3-sft-mixture": ("hf:allenai/tulu-3-sft-mixture@train", "messages"),
    "openr1_math": ("hf:open-r1/OpenR1-Math-220k:default@train", "openr1_math"),
    "open-r1/OpenR1-Math-220k": ("hf:open-r1/OpenR1-Math-220k:default@train", "openr1_math"),
}

_ROLE_MAP: dict[str, str] = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
}


@dataclass
class SFTDatasetSpec:
    """Single SFT dataset specification with normalized path/format and mixing weight."""

    name: str
    path: str
    weight: float = 1.0
    format: str = "auto"
    split: str | None = None
    config: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("SFTDatasetSpec.name must be non-empty")
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError(f"SFTDatasetSpec.path must be non-empty for {self.name!r}")
        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not (math.isfinite(self.weight) and self.weight > 0.0)
        ):
            raise ValueError(
                f"SFTDatasetSpec.weight must be finite and > 0 for {self.name!r}, got {self.weight!r}"
            )
        if not isinstance(self.format, str) or self.format not in VALID_SFT_FORMATS:
            raise ValueError(
                f"Unsupported SFT format {self.format!r} for {self.name!r}; "
                f"expected one of {sorted(VALID_SFT_FORMATS)}"
            )
        if self.split is not None and (not isinstance(self.split, str) or not self.split.strip()):
            raise ValueError(
                f"SFTDatasetSpec.split must be a non-empty string when specified for {self.name!r}, "
                f"got {self.split!r}"
            )


def resolve_sft_source(spec: SFTDatasetSpec) -> tuple[str, str]:
    """Resolve built-in aliases to ``(resolved_path, resolved_format)``."""
    raw_path = spec.path.strip()
    fmt = spec.format
    if raw_path in _BUILTIN_ALIASES:
        resolved_path, alias_fmt = _BUILTIN_ALIASES[raw_path]
        if fmt == "auto":
            fmt = alias_fmt
        # Allow explicit config/split overrides on alias specs.
        if spec.config is not None or spec.split is not None:
            ds_name, cfg_name, split = _parse_hf_spec(resolved_path)
            cfg_name = spec.config if spec.config is not None else cfg_name
            split = spec.split if spec.split is not None else split
            resolved_path = f"hf:{ds_name}" + (f":{cfg_name}" if cfg_name else "") + f"@{split}"
        return resolved_path, fmt

    if raw_path.startswith("hf:"):
        ds_name, cfg_name, split = _parse_hf_spec(raw_path)
        if spec.config is not None:
            cfg_name = spec.config
        if spec.split is not None:
            split = spec.split
        resolved_path = f"hf:{ds_name}" + (f":{cfg_name}" if cfg_name else "") + f"@{split}"
        return resolved_path, fmt

    return raw_path, fmt


def _parse_hf_spec(spec: str) -> tuple[str, str | None, str]:
    raw = spec[len("hf:") :]
    split = "train"
    if "@" in raw:
        raw, split = raw.rsplit("@", 1)
    config_name: str | None = None
    if ":" in raw:
        ds_name, config_name = raw.split(":", 1)
    else:
        ds_name = raw
    return ds_name, config_name, split


def _split_inline_think(content: str) -> tuple[str | None, str]:
    """Extract optional ``<think>...</think>`` or ``<|think|>...<|/think|>`` block."""
    return split_inline_think(content, drop_stray_close_prefix=False)


def _extract_openr1_math_messages(row: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """Convert an OpenR1-Math-220k row to a user + assistant(thinking, content) conversation."""
    problem = str(row.get("problem") or "").strip()
    if not problem:
        return None

    trace = ""
    final_ans = ""
    generations = row.get("generations")
    if isinstance(generations, list) and generations:
        chosen: str | None = None
        correctness = row.get("correctness_math_verify")
        if isinstance(correctness, list) and len(correctness) == len(generations):
            for gen, ok in zip(generations, correctness):
                if ok and isinstance(gen, str) and gen.strip():
                    chosen = gen
                    break
        if chosen is None:
            for gen in generations:
                if isinstance(gen, str) and gen.strip():
                    chosen = gen
                    break

        if chosen is not None:
            maybe_think, maybe_ans = _split_inline_think(chosen)
            if maybe_think is not None:
                trace = maybe_think
                final_ans = maybe_ans.strip()
                if not final_ans:
                    final_ans = str(row.get("answer") or row.get("solution") or "").strip()
            else:
                trace = chosen.strip()
                final_ans = str(row.get("answer") or "").strip()
    else:
        trace = str(row.get("trace") or row.get("reasoning") or row.get("solution") or "").strip()
        final_ans = str(row.get("answer") or "").strip()

    if not trace and not final_ans:
        return None

    asst_msg: dict[str, str] = {"role": "assistant", "content": final_ans}
    if trace:
        asst_msg["thinking"] = trace
    return [
        {"role": "user", "content": problem},
        asst_msg,
    ]


def _normalize_message_list(raw_messages: Any, role_key: str, content_key: str) -> list[dict[str, str]] | None:
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    normalized: list[dict[str, str]] = []
    has_assistant = False
    for entry in raw_messages:
        if not isinstance(entry, Mapping):
            return None
        raw_role = str(entry.get(role_key, "")).strip().lower()
        role = _ROLE_MAP.get(raw_role)
        if role is None:
            return None
        raw_content = entry.get(content_key)
        content = "" if raw_content is None else str(raw_content)
        msg: dict[str, str] = {"role": role, "content": content}
        if role == "assistant":
            raw_thinking = entry.get("thinking")
            if raw_thinking is not None and str(raw_thinking).strip():
                msg["thinking"] = str(raw_thinking).strip()
            else:
                parsed_think, parsed_content = _split_inline_think(content)
                if parsed_think is not None:
                    if parsed_think:
                        msg["thinking"] = parsed_think
                    msg["content"] = parsed_content
            if msg["content"].strip() or msg.get("thinking"):
                has_assistant = True
        normalized.append(msg)
    return normalized if has_assistant else None


def normalize_chat_row(row: Mapping[str, Any], fmt: str = "auto") -> list[dict[str, str]] | None:
    """Normalize a raw dataset row into ``[{"role": ..., "content": ..., ("thinking": ...)}]``."""
    if fmt == "openr1_math":
        return _extract_openr1_math_messages(row)
    if fmt == "messages":
        return _normalize_message_list(row.get("messages"), "role", "content")
    if fmt == "sharegpt":
        return _normalize_message_list(row.get("conversations"), "from", "value")
    if fmt == "auto":
        if "messages" in row:
            return _normalize_message_list(row.get("messages"), "role", "content")
        if "conversations" in row:
            return _normalize_message_list(row.get("conversations"), "from", "value")
        if "problem" in row:
            return _extract_openr1_math_messages(row)
        return None
    raise ValueError(f"Unsupported SFT format: {fmt!r}")


def _iter_local_jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                yield obj


def _iter_hf_chat_rows(path: str) -> Iterator[dict[str, Any]]:
    """Lazily import ``datasets`` and stream rows from a HuggingFace dataset."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds_name, config_name, split = _parse_hf_spec(path)
    ds = load_dataset(ds_name, config_name, split=split, streaming=True)
    for row in ds:
        if isinstance(row, dict):
            yield row


def iter_chat_examples(
    spec: SFTDatasetSpec,
    *,
    repeat: bool = False,
    _on_pass_complete: Callable[[], None] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Stream normalized chat conversations from a single ``SFTDatasetSpec``."""
    resolved_path, fmt = resolve_sft_source(spec)
    is_hf = resolved_path.startswith("hf:")
    if not is_hf:
        local_path = Path(resolved_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"SFT dataset file not found: {local_path}")

    while True:
        emitted = 0
        row_iter = _iter_hf_chat_rows(resolved_path) if is_hf else _iter_local_jsonl_rows(Path(resolved_path))
        for row in row_iter:
            messages = normalize_chat_row(row, fmt=fmt)
            if messages is not None:
                emitted += 1
                yield messages
        if _on_pass_complete is not None:
            _on_pass_complete()
        if not repeat or emitted == 0:
            break


def iter_weighted_chat_mixture(
    specs: Sequence[SFTDatasetSpec],
    *,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    repeat: bool = True,
    _pass_counts: list[int] | None = None,
    _exhausted: list[bool] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Yield conversations sampled from weighted dataset specs and sharded across ranks."""
    if not specs:
        raise ValueError("specs must be non-empty")
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"Invalid rank/world_size: rank={rank}, world_size={world_size}")

    # Every rank must draw the identical global mixture stream so `global_idx % world_size`
    # forms an exact partition with zero duplicates and zero skipped examples.
    rng = random.Random(seed)
    total_w = sum(s.weight for s in specs)
    weights = [s.weight / total_w for s in specs]

    def _make_hook(idx: int) -> Callable[[], None] | None:
        if _pass_counts is None:
            return None

        def _hook() -> None:
            _pass_counts[idx] += 1

        return _hook

    iters: list[Iterator[list[dict[str, str]]] | None] = [
        iter_chat_examples(s, repeat=repeat, _on_pass_complete=_make_hook(i))
        for i, s in enumerate(specs)
    ]

    global_idx = 0
    while any(it is not None for it in iters):
        active = [i for i, it in enumerate(iters) if it is not None]
        if not active:
            break
        if len(active) == 1:
            chosen = active[0]
        else:
            active_w = [weights[i] for i in active]
            chosen = rng.choices(active, weights=active_w, k=1)[0]
        it = iters[chosen]
        assert it is not None
        try:
            messages = next(it)
        except StopIteration:
            iters[chosen] = None
            if _exhausted is not None:
                _exhausted[chosen] = True
            continue

        if (global_idx % world_size) == rank:
            yield messages
        global_idx += 1


class SFTBatchLoader:
    """Resumable batch loader returning exact ``(batch_size, seq_len)`` ``(input_ids, labels)``."""

    def __init__(
        self,
        specs: Sequence[SFTDatasetSpec],
        tokenizer: LoopedTokenizer,
        batch_size: int,
        seq_len: int,
        *,
        packing: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        repeat: bool = True,
        pin_memory: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: rank={rank}, world_size={world_size}")
        self.specs = list(specs)
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.packing = bool(packing)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.repeat = bool(repeat)
        self.pin_memory = bool(pin_memory)
        self.batches_emitted = 0
        self.examples_consumed = 0
        self._seq_iter = self._build_sequence_iter()

    def _build_sequence_iter(self) -> Iterator[tuple[list[int], list[int]]]:
        pass_counts = [0] * len(self.specs)
        exhausted = [False] * len(self.specs)
        if self.packing:
            conv_iter = iter_weighted_chat_mixture(
                self.specs,
                seed=self.seed,
                rank=self.rank,
                world_size=self.world_size,
                repeat=self.repeat,
                _pass_counts=pass_counts,
                _exhausted=exhausted,
            )
            return pack_chat_examples(
                conv_iter,
                self.tokenizer,
                seq_len=self.seq_len,
                drop_last=False,
                skip_empty_loss=True,
            )

        # Pull the global deterministic stream and shard by global_idx % world_size here so
        # all ranks agree deterministically on whether any valid example exists (avoiding
        # false-positive crashes when valid draws hash to other ranks and avoiding hangs when
        # one dataset is empty while others are oversized).
        global_conv_iter = iter_weighted_chat_mixture(
            self.specs,
            seed=self.seed,
            rank=0,
            world_size=1,
            repeat=self.repeat,
            _pass_counts=pass_counts,
            _exhausted=exhausted,
        )

        def _probe_spec(spec: SFTDatasetSpec) -> tuple[bool, bool]:
            """Return ``(has_any_example, has_valid_example)`` for ``spec``."""
            resolved_path, _ = resolve_sft_source(spec)
            is_hf = resolved_path.startswith("hf:")
            max_rows = 256 if is_hf else None
            has_any = False
            for idx, messages in enumerate(iter_chat_examples(spec, repeat=False)):
                has_any = True
                p_inp, p_lbl = encode_chat_example(
                    messages,
                    self.tokenizer,
                    seq_len=self.seq_len,
                    pad_to_seq_len=True,
                )
                if len(p_inp) == self.seq_len and any(y != IGNORE_INDEX for y in p_lbl):
                    return True, True
                if max_rows is not None and idx + 1 >= max_rows:
                    return True, True
            return has_any, False

        def _padded_iter() -> Iterator[tuple[list[int], list[int]]]:
            yielded_any = False
            global_valid_seen = False
            probed: list[tuple[bool, bool] | None] = [None] * len(self.specs)
            consecutive_invalid = 0
            max_unprobed_invalid = max(64, len(self.specs) * self.world_size * 16)
            for global_idx, messages in enumerate(global_conv_iter):
                is_my_rank = (global_idx % self.world_size) == self.rank
                if not is_my_rank and global_valid_seen:
                    continue
                inp, lbl = encode_chat_example(
                    messages,
                    self.tokenizer,
                    seq_len=self.seq_len,
                    pad_to_seq_len=True,
                )
                is_valid = len(inp) == self.seq_len and any(y != IGNORE_INDEX for y in lbl)
                if is_valid:
                    global_valid_seen = True
                    if is_my_rank:
                        yielded_any = True
                        consecutive_invalid = 0
                        yield inp, lbl
                elif self.repeat and not yielded_any:
                    consecutive_invalid += 1
                    if not global_valid_seen:
                        if any(c >= 1 for c in pass_counts) or consecutive_invalid >= max_unprobed_invalid:
                            for i, spec in enumerate(self.specs):
                                if pass_counts[i] == 0 and not exhausted[i] and probed[i] is None:
                                    probed[i] = _probe_spec(spec)
                        if all(
                            c >= 1 or ex or (pr is not None and not pr[1])
                            for c, ex, pr in zip(pass_counts, exhausted, probed)
                        ):
                            raise RuntimeError(
                                f"SFTBatchLoader produced zero valid examples with unmasked assistant "
                                f"tokens after completing full passes over all datasets "
                                f"(seq_len={self.seq_len}, packing={self.packing})."
                            )
                    if any(c >= self.world_size for c in pass_counts):
                        for i, spec in enumerate(self.specs):
                            if pass_counts[i] == 0 and not exhausted[i] and probed[i] is None:
                                probed[i] = _probe_spec(spec)
                    active_indices = [
                        i
                        for i, (ex, pr) in enumerate(zip(exhausted, probed))
                        if not ex and (pr is None or pr[0])
                    ]
                    if (
                        len(active_indices) == 1
                        and pass_counts[active_indices[0]] >= self.world_size
                    ):
                        raise RuntimeError(
                            f"SFTBatchLoader produced zero valid examples with unmasked assistant "
                            f"tokens for rank {self.rank}/{self.world_size} after {self.world_size} "
                            f"passes over the sole active dataset "
                            f"(seq_len={self.seq_len}, packing={self.packing})."
                        )

        return _padded_iter()

    def next_batch(self, device: torch.device | str | None = None) -> tuple[Tensor, Tensor]:
        inp_rows: list[list[int]] = []
        lbl_rows: list[list[int]] = []
        while len(inp_rows) < self.batch_size:
            try:
                inp, lbl = next(self._seq_iter)
            except StopIteration:
                if not self.repeat:
                    raise
                self._seq_iter = self._build_sequence_iter()
                inp, lbl = next(self._seq_iter)
            inp_rows.append(inp)
            lbl_rows.append(lbl)
            self.examples_consumed += 1

        self.batches_emitted += 1
        dev = torch.device(device) if device is not None else None
        is_cuda_target = dev is not None and dev.type == "cuda"
        use_pin = self.pin_memory and torch.cuda.is_available() and (dev is None or is_cuda_target)

        # Fill a single contiguous (2, B, T) buffer directly via NumPy (avoids slow
        # torch.tensor(list[list[int]]) and guarantees pinned memory for async H2D).
        buf = torch.empty((2, self.batch_size, self.seq_len), dtype=torch.long, pin_memory=use_pin)
        np_buf = buf.numpy()
        np_buf[0] = inp_rows
        np_buf[1] = lbl_rows
        if dev is not None:
            buf = buf.to(device=dev, non_blocking=(is_cuda_target and use_pin))
        return buf[0], buf[1]

    def state_dict(self) -> dict[str, Any]:
        return {
            "batches_emitted": self.batches_emitted,
            "examples_consumed": self.examples_consumed,
            "seed": self.seed,
            "packing": self.packing,
            "world_size": self.world_size,
            "rank": self.rank,
            "seq_len": self.seq_len,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "seed" in state and int(state["seed"]) != self.seed:
            raise ValueError(
                f"SFT resume seed mismatch: checkpoint has seed={state['seed']!r}, "
                f"current config has seed={self.seed!r}. Use the matching --seed or start fresh."
            )
        if "packing" in state and bool(state["packing"]) != self.packing:
            raise ValueError(
                f"SFT resume packing mismatch: checkpoint has packing={state['packing']!r}, "
                f"current config has packing={self.packing!r}. Use the matching packing setting or start fresh."
            )
        if "world_size" in state and int(state["world_size"]) != self.world_size:
            raise ValueError(
                f"SFT resume world_size mismatch: checkpoint has world_size={state['world_size']!r}, "
                f"current config has world_size={self.world_size!r}. Use the matching world_size or start fresh."
            )
        if "rank" in state and int(state["rank"]) != self.rank:
            raise ValueError(
                f"SFT resume rank mismatch: checkpoint has rank={state['rank']!r}, "
                f"current config has rank={self.rank!r}."
            )
        if "seq_len" in state and int(state["seq_len"]) != self.seq_len:
            raise ValueError(
                f"SFT resume seq_len mismatch: checkpoint has seq_len={state['seq_len']!r}, "
                f"current config has seq_len={self.seq_len!r}. Use the matching --seq-len or start fresh."
            )
        target_batches = int(state.get("batches_emitted", 0))
        to_skip = int(state.get("examples_consumed", target_batches * self.batch_size))
        if to_skip < 0:
            raise ValueError(f"examples_consumed must be >= 0, got {to_skip}")
        self.batches_emitted = 0
        self.examples_consumed = 0
        self._seq_iter = self._build_sequence_iter()
        # Advance the sequence iterator directly without allocating unused tensors.
        for _ in range(to_skip):
            try:
                _ = next(self._seq_iter)
            except StopIteration:
                if not self.repeat:
                    raise
                self._seq_iter = self._build_sequence_iter()
                _ = next(self._seq_iter)
            self.examples_consumed += 1
        self.batches_emitted = target_batches


@dataclass
class SFTConfig:
    """Hyperparameters and dataset specs loaded from an SFT YAML file."""

    tokenizer: str = "hf:tokenizers/looped_50k/tokenizer.json"
    datasets: list[SFTDatasetSpec] = field(default_factory=list)
    val_datasets: list[SFTDatasetSpec] = field(default_factory=list)

    # Training
    batch_size: int = 4
    seq_len: int = 2048
    lr: float = 3.0e-5
    muon_lr: float | None = 3.0e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    muon_weight_decay: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    optimizer: str = "muon"
    warmup_steps: int = 100
    max_steps: int = 2000
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    distributed_strategy: str = "fsdp"
    compile_model: bool = True
    compile_mode: str = "default"
    activation_checkpointing: bool = True
    packing: bool = True
    disable_mtp: bool = True
    core_norm_post_lr_mult: float = 1.0

    # Randomized Core depth overrides
    r_min: int | None = 1
    r_max: int | None = 64
    r_mean: float | None = 16.0
    r_sigma: float | None = 0.5
    k_bptt: int | None = 8
    aux_depth_loss_weight: float | None = 0.1

    # Logging, eval & checkpointing
    eval_interval: int = 100
    eval_batches: int = 8
    checkpoint_interval: int = 500
    keep_last_n: int = 3
    log_interval: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        def _require_bool(val: Any, name: str) -> None:
            if not isinstance(val, bool):
                raise ValueError(f"{name} must be a bool, got {val!r}")

        def _require_int(val: Any, name: str, min_val: int | None = None) -> None:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an integer, got {val!r}")
            if min_val is not None and val < min_val:
                raise ValueError(f"{name} must be >= {min_val}, got {val!r}")

        def _require_float(val: Any, name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
            return float(val)

        if not isinstance(self.tokenizer, str) or not self.tokenizer.strip():
            raise ValueError(f"tokenizer must be a non-empty string, got {self.tokenizer!r}")
        _require_int(self.batch_size, "batch_size", 1)
        _require_int(self.seq_len, "seq_len", 1)
        if not (_require_float(self.lr, "lr") > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr!r}")
        if self.muon_lr is not None and not (_require_float(self.muon_lr, "muon_lr") > 0.0):
            raise ValueError(f"muon_lr must be finite and > 0, got {self.muon_lr!r}")
        min_lr_ratio = _require_float(self.min_lr_ratio, "min_lr_ratio")
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be finite and in [0.0, 1.0], got {self.min_lr_ratio!r}")
        if not (_require_float(self.weight_decay, "weight_decay") >= 0.0):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if self.muon_weight_decay is not None and not (
            _require_float(self.muon_weight_decay, "muon_weight_decay") >= 0.0
        ):
            raise ValueError(
                f"muon_weight_decay must be finite and >= 0, got {self.muon_weight_decay!r}"
            )
        muon_momentum = _require_float(self.muon_momentum, "muon_momentum")
        if not (0.0 <= muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be finite and in [0, 1), got {self.muon_momentum!r}")
        _require_int(self.muon_ns_steps, "muon_ns_steps", 1)
        beta1 = _require_float(self.beta1, "beta1")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"beta1 must be finite and in [0, 1), got {self.beta1!r}")
        beta2 = _require_float(self.beta2, "beta2")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"beta2 must be finite and in [0, 1), got {self.beta2!r}")
        if not isinstance(self.optimizer, str) or self.optimizer not in VALID_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {sorted(VALID_OPTIMIZERS)}, got {self.optimizer!r}"
            )
        _require_int(self.warmup_steps, "warmup_steps", 0)
        _require_int(self.max_steps, "max_steps", 1)
        if not (_require_float(self.grad_clip, "grad_clip") >= 0.0):
            raise ValueError(f"grad_clip must be finite and >= 0, got {self.grad_clip!r}")
        if self.dtype == "float16":
            raise ValueError(
                "dtype 'float16' is not supported for training (no GradScaler / loss scaling is "
                f"wired); use one of {sorted(VALID_DTYPES)}"
            )
        if not isinstance(self.dtype, str) or self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        if not isinstance(self.distributed_strategy, str) or self.distributed_strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"distributed_strategy must be one of {sorted(VALID_STRATEGIES)}, "
                f"got {self.distributed_strategy!r}"
            )
        _require_bool(self.compile_model, "compile_model")
        if not isinstance(self.compile_mode, str) or not self.compile_mode.strip():
            raise ValueError(f"compile_mode must be a non-empty string, got {self.compile_mode!r}")
        _require_bool(self.activation_checkpointing, "activation_checkpointing")
        _require_bool(self.packing, "packing")
        _require_bool(self.disable_mtp, "disable_mtp")
        if not (_require_float(self.core_norm_post_lr_mult, "core_norm_post_lr_mult") > 0.0):
            raise ValueError(
                f"core_norm_post_lr_mult must be finite and > 0, got {self.core_norm_post_lr_mult!r}"
            )
        if self.r_min is not None:
            _require_int(self.r_min, "r_min", 1)
        if self.r_max is not None:
            _require_int(self.r_max, "r_max", 1)
        if self.r_min is not None and self.r_max is not None and self.r_max < self.r_min:
            raise ValueError(f"r_max ({self.r_max}) must be >= r_min ({self.r_min})")
        if self.r_mean is not None and not (_require_float(self.r_mean, "r_mean") > 0.0):
            raise ValueError(f"r_mean must be finite and > 0, got {self.r_mean!r}")
        if self.r_sigma is not None and not (_require_float(self.r_sigma, "r_sigma") >= 0.0):
            raise ValueError(f"r_sigma must be finite and >= 0, got {self.r_sigma!r}")
        if self.k_bptt is not None:
            _require_int(self.k_bptt, "k_bptt", 1)
        if self.aux_depth_loss_weight is not None and not (
            _require_float(self.aux_depth_loss_weight, "aux_depth_loss_weight") >= 0.0
        ):
            raise ValueError(
                f"aux_depth_loss_weight must be finite and >= 0, got {self.aux_depth_loss_weight!r}"
            )
        _require_int(self.eval_interval, "eval_interval", 0)
        _require_int(self.eval_batches, "eval_batches", 1)
        _require_int(self.checkpoint_interval, "checkpoint_interval", 0)
        _require_int(self.keep_last_n, "keep_last_n", 1)
        _require_int(self.log_interval, "log_interval", 1)
        _require_int(self.seed, "seed")


_ALLOWED_SFT_DATASET_KEYS: frozenset[str] = frozenset(SFTDatasetSpec.__dataclass_fields__.keys())


def _parse_dataset_specs(raw_list: Any, label: str) -> list[SFTDatasetSpec]:
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ValueError(f"Expected list for '{label}', got {type(raw_list).__name__}")
    specs: list[SFTDatasetSpec] = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Each entry in '{label}' must be a mapping, got {entry!r}")
        unknown = sorted(set(entry.keys()) - _ALLOWED_SFT_DATASET_KEYS)
        if unknown:
            raise ValueError(f"Unknown keys in '{label}' entry: {unknown}")
        if "name" not in entry or "path" not in entry:
            raise ValueError(f"Each entry in '{label}' requires 'name' and 'path', got {entry!r}")
        raw_name = entry["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Entry 'name' in '{label}' must be a non-empty string, got {raw_name!r}")
        raw_path = entry["path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Entry 'path' in '{label}' must be a non-empty string, got {raw_path!r}")
        raw_w = entry.get("weight", 1.0)
        if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
            raise ValueError(f"Entry 'weight' in '{label}' must be a number, got {raw_w!r}")
        raw_fmt = entry.get("format", "auto")
        if not isinstance(raw_fmt, str):
            raise ValueError(f"Entry 'format' in '{label}' must be a string, got {raw_fmt!r}")
        raw_split = entry.get("split")
        if raw_split is not None and (not isinstance(raw_split, str) or not raw_split.strip()):
            raise ValueError(
                f"Entry 'split' in '{label}' must be a non-empty string, got {raw_split!r}"
            )
        raw_cfg = entry.get("config")
        if raw_cfg is not None and not isinstance(raw_cfg, str):
            raise ValueError(f"Entry 'config' in '{label}' must be a string, got {raw_cfg!r}")
        specs.append(
            SFTDatasetSpec(
                name=raw_name.strip(),
                path=raw_path.strip(),
                weight=float(raw_w),
                format=raw_fmt.strip(),
                split=raw_split.strip() if raw_split is not None else None,
                config=raw_cfg.strip() if raw_cfg is not None else None,
            )
        )
    return specs


def load_sft_config(path: str | Path) -> SFTConfig:
    """Load an ``SFTConfig`` from YAML without importing ``datasets``."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        loaded = yaml.load(f, Loader=_UniqueKeySafeLoader)
    raw = {} if loaded is None else loaded
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")

    all_sft_fields = set(SFTConfig.__dataclass_fields__.keys())
    allowed_hparams = all_sft_fields - {"datasets", "val_datasets", "tokenizer"}

    if "sft" in raw:
        extra_top = sorted(set(raw.keys()) - {"sft", "datasets", "val_datasets", "tokenizer"})
        if extra_top:
            raise ValueError(f"Unknown top-level YAML keys in {cfg_path}: {extra_top}")
        sft_raw = raw["sft"]
        if sft_raw is None:
            sft_section: dict[str, Any] = {}
        elif not isinstance(sft_raw, dict):
            raise ValueError(
                f"YAML section 'sft' in {cfg_path} must be a mapping, got {type(sft_raw).__name__}"
            )
        else:
            sft_section = sft_raw
        unknown_sft = sorted(set(sft_section.keys()) - (allowed_hparams | {"tokenizer"}))
        if unknown_sft:
            raise ValueError(f"Unknown keys in YAML 'sft' section of {cfg_path}: {unknown_sft}")
    else:
        unknown_flat = sorted(set(raw.keys()) - all_sft_fields)
        if unknown_flat:
            raise ValueError(f"Unknown keys in SFT YAML {cfg_path}: {unknown_flat}")
        sft_section = raw

    kwargs: dict[str, Any] = {k: v for k, v in sft_section.items() if k in allowed_hparams}
    if "tokenizer" in raw and "tokenizer" in sft_section and sft_section is not raw:
        if raw["tokenizer"] != sft_section["tokenizer"]:
            raise ValueError(
                f"Conflicting 'tokenizer' values at top-level ({raw['tokenizer']!r}) and "
                f"'sft' section ({sft_section['tokenizer']!r}) in {cfg_path}"
            )
    if "tokenizer" in raw:
        if not isinstance(raw["tokenizer"], str) or not raw["tokenizer"].strip():
            raise ValueError(f"'tokenizer' in {cfg_path} must be a non-empty string, got {raw['tokenizer']!r}")
        kwargs["tokenizer"] = raw["tokenizer"]
    elif "tokenizer" in sft_section:
        if not isinstance(sft_section["tokenizer"], str) or not sft_section["tokenizer"].strip():
            raise ValueError(
                f"'tokenizer' in {cfg_path} must be a non-empty string, got {sft_section['tokenizer']!r}"
            )
        kwargs["tokenizer"] = sft_section["tokenizer"]

    datasets_specs = _parse_dataset_specs(raw.get("datasets"), "datasets")
    val_specs = _parse_dataset_specs(raw.get("val_datasets"), "val_datasets")
    return SFTConfig(datasets=datasets_specs, val_datasets=val_specs, **kwargs)
