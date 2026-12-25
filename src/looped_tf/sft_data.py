"""Lazy-import SFT chat dataset adapters, weighted mixing, and resumable batch loader.

Keep ``datasets`` lazily imported inside HF streaming iterators so offline tests and
core imports never require network access or optional HuggingFace dependencies.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor

from .chat_template import (
    IGNORE_INDEX,
    encode_chat_example,
    pack_chat_examples,
)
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
        if not self.name or not self.name.strip():
            raise ValueError("SFTDatasetSpec.name must be non-empty")
        if not self.path or not self.path.strip():
            raise ValueError(f"SFTDatasetSpec.path must be non-empty for {self.name!r}")
        if self.weight <= 0.0:
            raise ValueError(
                f"SFTDatasetSpec.weight must be > 0 for {self.name!r}, got {self.weight}"
            )
        if self.format not in VALID_SFT_FORMATS:
            raise ValueError(
                f"Unsupported SFT format {self.format!r} for {self.name!r}; "
                f"expected one of {sorted(VALID_SFT_FORMATS)}"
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
    for open_tag, close_tag in (("<|think|>", "<|/think|>"), ("<think>", "</think>")):
        open_idx = content.find(open_tag)
        if open_idx == -1:
            continue
        close_idx = content.find(close_tag, open_idx + len(open_tag))
        if close_idx == -1:
            continue
        before = content[:open_idx]
        think_part = content[open_idx + len(open_tag) : close_idx]
        rest = content[close_idx + len(close_tag) :]
        thinking = think_part.strip()
        answer = (before.strip() + "\n" + rest.strip()).strip() if before.strip() else rest.strip()
        if thinking:
            return thinking, answer
    return None, content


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
    opener = gzip.open if path.suffix == ".gz" else open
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
        if not repeat or emitted == 0:
            break


def iter_weighted_chat_mixture(
    specs: Sequence[SFTDatasetSpec],
    *,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    repeat: bool = True,
) -> Iterator[list[dict[str, str]]]:
    """Yield conversations sampled from weighted dataset specs and sharded across ranks."""
    if not specs:
        raise ValueError("specs must be non-empty")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    # Every rank must draw the identical global mixture stream so `global_idx % world_size`
    # forms an exact partition with zero duplicates and zero skipped examples.
    rng = random.Random(seed)
    total_w = sum(s.weight for s in specs)
    weights = [s.weight / total_w for s in specs]
    iters: list[Iterator[list[dict[str, str]]] | None] = [
        iter_chat_examples(s, repeat=repeat) for s in specs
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
        conv_iter = iter_weighted_chat_mixture(
            self.specs,
            seed=self.seed,
            rank=self.rank,
            world_size=self.world_size,
            repeat=self.repeat,
        )
        if self.packing:
            return pack_chat_examples(
                conv_iter,
                self.tokenizer,
                seq_len=self.seq_len,
                drop_last=False,
                skip_empty_loss=True,
            )

        def _padded_iter() -> Iterator[tuple[list[int], list[int]]]:
            for messages in conv_iter:
                inp, lbl = encode_chat_example(
                    messages,
                    self.tokenizer,
                    seq_len=self.seq_len,
                    pad_to_seq_len=True,
                )
                if len(inp) == self.seq_len and any(y != IGNORE_INDEX for y in lbl):
                    yield inp, lbl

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
        target_batches = int(state.get("batches_emitted", 0))
        self.batches_emitted = 0
        self.examples_consumed = 0
        self._seq_iter = self._build_sequence_iter()
        # Advance the sequence iterator directly without allocating unused tensors.
        to_skip = target_batches * self.batch_size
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


def _parse_dataset_specs(raw_list: Any, label: str) -> list[SFTDatasetSpec]:
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ValueError(f"Expected list for '{label}', got {type(raw_list).__name__}")
    specs: list[SFTDatasetSpec] = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Each entry in '{label}' must be a mapping, got {entry!r}")
        if "name" not in entry or "path" not in entry:
            raise ValueError(f"Each entry in '{label}' requires 'name' and 'path', got {entry!r}")
        specs.append(
            SFTDatasetSpec(
                name=str(entry["name"]).strip(),
                path=str(entry["path"]).strip(),
                weight=float(entry.get("weight", 1.0)),
                format=str(entry.get("format", "auto")).strip(),
                split=str(entry["split"]).strip() if entry.get("split") is not None else None,
                config=str(entry["config"]).strip() if entry.get("config") is not None else None,
            )
        )
    return specs


def load_sft_config(path: str | Path) -> SFTConfig:
    """Load an ``SFTConfig`` from YAML without importing ``datasets``."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")

    sft_section = raw.get("sft") if isinstance(raw.get("sft"), dict) else raw
    allowed = {f.name for f in SFTConfig.__dataclass_fields__.values()} - {
        "datasets",
        "val_datasets",
        "tokenizer",
    }
    kwargs: dict[str, Any] = {k: v for k, v in sft_section.items() if k in allowed}
    if "tokenizer" in raw:
        kwargs["tokenizer"] = str(raw["tokenizer"])
    elif "tokenizer" in sft_section:
        kwargs["tokenizer"] = str(sft_section["tokenizer"])

    datasets_specs = _parse_dataset_specs(raw.get("datasets"), "datasets")
    val_specs = _parse_dataset_specs(raw.get("val_datasets"), "val_datasets")
    return SFTConfig(datasets=datasets_specs, val_datasets=val_specs, **kwargs)
