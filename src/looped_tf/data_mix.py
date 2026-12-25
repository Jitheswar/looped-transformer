"""Shared streaming document iterators and YAML data-mix config helpers.

Keep `datasets` and `pyarrow` lazily imported inside iterator functions so core
training and test imports never require network access or optional packages.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import yaml

SUPPORTED_DECONTAM_BENCHMARKS: tuple[str, ...] = ("arc_challenge", "hellaswag", "gsm8k")
SUPPORTED_DTYPES: frozenset[str] = frozenset({"uint16", "uint32"})
SUPPORTED_DOC_FORMATS: frozenset[str] = frozenset({"openr1_math"})


@dataclass
class DomainSpec:
    """Single domain input specification with mixing weight."""

    name: str
    path: str
    weight: float = 1.0
    text_field: str = "text"
    data_dirs: tuple[str, ...] = ()
    doc_format: str | None = None


@dataclass
class MixConfig:
    """Unified dataset mixing, tokenization, sharding, and decontamination configuration."""

    domains: list[DomainSpec]
    tokenizer: str | None = None
    dtype: str | None = None
    shard_size_tokens: int | None = None
    val_tokens: int | None = None
    val_ratio: float | None = None
    seed: int | None = None
    output_dir: str | None = None
    decontaminate_benchmarks: list[str] = field(default_factory=list)
    decontaminate_index: str | None = None


def format_openr1_math_row(row: dict[str, Any]) -> str | None:
    """Format an OpenR1-Math-220k row into `Problem: ... <|think|> ... <|/think|> ...`."""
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
            open_idx = chosen.find("<think>")
            close_idx = (
                chosen.find("</think>", open_idx + len("<think>"))
                if open_idx != -1
                else -1
            )
            if open_idx != -1 and close_idx != -1:
                trace = chosen[open_idx + len("<think>") : close_idx].strip()
                final_ans = chosen[close_idx + len("</think>") :].strip()
                if not final_ans:
                    final_ans = str(row.get("answer") or row.get("solution") or "").strip()
            else:
                trace = chosen.strip()
                final_ans = str(row.get("answer") or "").strip()
    else:
        trace = str(row.get("trace") or row.get("reasoning") or row.get("solution") or "").strip()
        final_ans = str(row.get("answer") or "").strip()

    formatted = f"Problem: {problem}\n\n<|think|>\n{trace}\n<|/think|>"
    if final_ans:
        formatted = f"{formatted}\n{final_ans}"
    return formatted


def _extract_row_text(row: dict[str, Any], text_field: str, doc_format: str | None) -> str | None:
    if doc_format == "openr1_math":
        return format_openr1_math_row(row)
    val = row.get(text_field)
    if isinstance(val, str) and val:
        return val
    return None


def _iter_txt_documents(path: Path) -> Iterator[str]:
    """Stream non-empty lines from a plain text file."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield stripped


def _iter_jsonl_documents(
    path: Path,
    text_field: str,
    doc_format: str | None = None,
) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                text = _extract_row_text(obj, text_field=text_field, doc_format=doc_format)
                if text:
                    yield text


def _iter_parquet_documents(
    path: Path,
    text_field: str,
    doc_format: str | None = None,
) -> Iterator[str]:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(path)
    columns = None if doc_format == "openr1_math" else [text_field]
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=columns)
        if doc_format == "openr1_math":
            for row in table.to_pylist():
                text = _extract_row_text(row, text_field=text_field, doc_format=doc_format)
                if text:
                    yield text
        else:
            for val in table.column(text_field).to_pylist():
                if isinstance(val, str) and val:
                    yield val


def _parse_hf_spec(spec: str) -> tuple[str, str | None, str]:
    """Parse `hf:<name>[:<config>][@<split>]` into `(dataset_name, config_name, split)`."""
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


def _iter_hf_documents(
    spec: str,
    text_field: str,
    data_dirs: Sequence[str] = (),
    doc_format: str | None = None,
) -> Iterator[str]:
    """Stream a HuggingFace dataset specified as `hf:<name>[:<config>][@<split>]`."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds_name, config_name, split = _parse_hf_spec(spec)
    if not data_dirs:
        ds = load_dataset(ds_name, config_name, split=split, streaming=True)
        for row in ds:
            text = _extract_row_text(row, text_field=text_field, doc_format=doc_format)
            if text:
                yield text
        return

    # Round-robin across requested subdirectories so languages mix evenly from token 0.
    active_iters: list[Iterator[dict[str, Any]]] = [
        iter(
            load_dataset(
                ds_name,
                config_name,
                data_dir=sub_dir,
                split=split,
                streaming=True,
            )
        )
        for sub_dir in data_dirs
    ]
    while active_iters:
        next_active: list[Iterator[dict[str, Any]]] = []
        for it in active_iters:
            try:
                row = next(it)
            except StopIteration:
                continue
            next_active.append(it)
            text = _extract_row_text(row, text_field=text_field, doc_format=doc_format)
            if text:
                yield text
        active_iters = next_active


def iter_documents(
    source: str,
    text_field: str = "text",
    data_dirs: Sequence[str] = (),
    doc_format: str | None = None,
) -> Iterator[str]:
    """Yield text documents from a local file (.txt/.jsonl/.jsonl.gz/.parquet) or `hf:` dataset."""
    if source.startswith("hf:"):
        yield from _iter_hf_documents(
            source,
            text_field=text_field,
            data_dirs=data_dirs,
            doc_format=doc_format,
        )
        return

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Input source not found: {source}")

    name_lower = path.name.lower()
    if name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz"):
        yield from _iter_jsonl_documents(path, text_field=text_field, doc_format=doc_format)
    elif name_lower.endswith(".parquet"):
        yield from _iter_parquet_documents(path, text_field=text_field, doc_format=doc_format)
    else:
        yield from _iter_txt_documents(path)


def load_mix_config(path: str | Path) -> MixConfig:
    """Load a YAML data-mix config (supporting both full schema and legacy domain-only YAML)."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if isinstance(raw, list):
        entries = raw
        meta_dict: dict[str, Any] = {}
    elif isinstance(raw, dict):
        entries = raw.get("domains")
        meta_dict = raw
    else:
        raise ValueError(f"Expected YAML mapping or list in {cfg_path}, got {type(raw).__name__}")

    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Expected non-empty 'domains' list in {cfg_path}")

    domains: list[DomainSpec] = []
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry or "path" not in entry:
            raise ValueError(f"Each domain entry needs 'name' and 'path', got {entry!r}")
        w = float(entry.get("weight", 1.0))
        if w <= 0.0:
            raise ValueError(f"Domain weight must be > 0 for {entry['name']!r}, got {w}")

        raw_dirs = entry.get("data_dirs")
        if raw_dirs is None:
            data_dirs: tuple[str, ...] = ()
        elif isinstance(raw_dirs, list) and all(isinstance(x, str) and x for x in raw_dirs):
            data_dirs = tuple(raw_dirs)
        else:
            raise ValueError(
                f"Domain 'data_dirs' must be a list of non-empty strings for {entry['name']!r}, got {raw_dirs!r}"
            )

        raw_fmt = entry.get("format")
        doc_format = str(raw_fmt).strip() if raw_fmt is not None else None
        if doc_format is not None and doc_format not in SUPPORTED_DOC_FORMATS:
            raise ValueError(
                f"Unsupported domain format {doc_format!r} for {entry['name']!r}; "
                f"expected one of {sorted(SUPPORTED_DOC_FORMATS)}"
            )

        domains.append(
            DomainSpec(
                name=str(entry["name"]).strip(),
                path=str(entry["path"]).strip(),
                weight=w,
                text_field=str(entry.get("text_field", "text")),
                data_dirs=data_dirs,
                doc_format=doc_format,
            )
        )

    shard_size_raw = meta_dict.get("shard_size_tokens", meta_dict.get("shard_size"))
    shard_size_tokens = int(shard_size_raw) if shard_size_raw is not None else None

    val_tokens_raw = meta_dict.get("val_tokens")
    val_tokens = int(val_tokens_raw) if val_tokens_raw is not None else None

    val_ratio_raw = meta_dict.get("val_ratio")
    val_ratio = float(val_ratio_raw) if val_ratio_raw is not None else None

    seed_raw = meta_dict.get("seed")
    seed = int(seed_raw) if seed_raw is not None else None

    raw_benches = meta_dict.get("decontaminate_benchmarks")
    if raw_benches is None:
        benches: list[str] = []
    elif isinstance(raw_benches, list) and all(isinstance(b, str) and b.strip() for b in raw_benches):
        benches = [b.strip() for b in raw_benches]
    elif isinstance(raw_benches, str):
        benches = [b.strip() for b in raw_benches.split(",") if b.strip()]
    else:
        raise ValueError(f"Invalid 'decontaminate_benchmarks' value: {raw_benches!r}")

    tok_raw = meta_dict.get("tokenizer")
    tokenizer = str(tok_raw).strip() if tok_raw is not None else None

    dtype_raw = meta_dict.get("dtype")
    dtype = str(dtype_raw).strip() if dtype_raw is not None else None

    out_raw = meta_dict.get("output_dir")
    output_dir = str(out_raw).strip() if out_raw is not None else None

    decontam_idx_raw = meta_dict.get("decontaminate_index")
    decontam_index = str(decontam_idx_raw).strip() if decontam_idx_raw is not None else None

    return MixConfig(
        domains=domains,
        tokenizer=tokenizer,
        dtype=dtype,
        shard_size_tokens=shard_size_tokens,
        val_tokens=val_tokens,
        val_ratio=val_ratio,
        seed=seed,
        output_dir=output_dir,
        decontaminate_benchmarks=benches,
        decontaminate_index=decontam_index,
    )


def validate_mix_config(
    cfg: MixConfig,
    *,
    require_weights_sum_one: bool = True,
    strict_paths: bool = False,
) -> dict[str, Any]:
    """Validate schema, weights, tokenizer spec, dtype, and decontamination settings without network calls."""
    if not cfg.domains:
        raise ValueError("MixConfig must contain at least one domain")

    seen_names: set[str] = set()
    weight_sum = 0.0
    for dom in cfg.domains:
        if not dom.name:
            raise ValueError("Domain name must be non-empty")
        if dom.name in seen_names:
            raise ValueError(f"Duplicate domain name: {dom.name!r}")
        seen_names.add(dom.name)
        if not dom.path:
            raise ValueError(f"Domain path must be non-empty for {dom.name!r}")
        if dom.weight <= 0.0:
            raise ValueError(f"Domain weight must be > 0 for {dom.name!r}, got {dom.weight}")
        if dom.doc_format is not None and dom.doc_format not in SUPPORTED_DOC_FORMATS:
            raise ValueError(
                f"Unsupported format {dom.doc_format!r} for domain {dom.name!r}; "
                f"expected one of {sorted(SUPPORTED_DOC_FORMATS)}"
            )
        weight_sum += dom.weight

    if require_weights_sum_one and abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Domain weights must sum to 1.0, got {weight_sum:.8f} "
            f"({{d.name: d.weight for d in cfg.domains}} = "
            f"{ {d.name: d.weight for d in cfg.domains} })"
        )

    if cfg.dtype is not None and cfg.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(SUPPORTED_DTYPES)}, got {cfg.dtype!r}")

    if cfg.shard_size_tokens is not None and cfg.shard_size_tokens < 1:
        raise ValueError(f"shard_size_tokens must be >= 1, got {cfg.shard_size_tokens}")

    if cfg.val_tokens is not None and cfg.val_tokens < 0:
        raise ValueError(f"val_tokens must be >= 0, got {cfg.val_tokens}")

    if cfg.val_ratio is not None and not (0.0 <= cfg.val_ratio <= 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0], got {cfg.val_ratio}")

    for bench in cfg.decontaminate_benchmarks:
        if bench not in SUPPORTED_DECONTAM_BENCHMARKS and not Path(bench).is_file():
            raise ValueError(
                f"Unknown decontamination benchmark or missing local file: {bench!r}. "
                f"Supported built-ins: {list(SUPPORTED_DECONTAM_BENCHMARKS)}"
            )

    tokenizer_status = "unspecified"
    tokenizer_vocab_size: int | None = None
    if cfg.tokenizer is not None:
        spec = cfg.tokenizer.strip()
        if not spec:
            raise ValueError("tokenizer spec must be non-empty")
        if spec == "byte":
            tokenizer_status = "builtin_byte"
            tokenizer_vocab_size = 257
        elif spec.startswith("hf:") or spec.lower().endswith(".json"):
            raw_path = spec[3:] if spec.startswith("hf:") else spec
            if not raw_path.strip():
                raise ValueError(f"Invalid hf tokenizer spec (empty path): {spec!r}")
            tok_path = Path(raw_path)
            if tok_path.is_file():
                from tokenizers import Tokenizer

                loaded = Tokenizer.from_file(str(tok_path))
                tokenizer_vocab_size = int(loaded.get_vocab_size())
                tokenizer_status = "ready"
            else:
                if strict_paths:
                    raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
                tokenizer_status = "pending_training"
        else:
            import tiktoken

            enc = tiktoken.get_encoding(spec)
            tokenizer_vocab_size = int(enc.n_vocab)
            tokenizer_status = "builtin_tiktoken"

    if (
        cfg.dtype == "uint16"
        and tokenizer_vocab_size is not None
        and tokenizer_vocab_size > 65535
    ):
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer_vocab_size}) exceeds uint16 max (65535); "
            "use dtype: uint32."
        )

    decontam_index_exists: bool | None = None
    if cfg.decontaminate_index is not None:
        if not cfg.decontaminate_index.strip():
            raise ValueError("decontaminate_index must be non-empty if specified")
        decontam_index_exists = Path(cfg.decontaminate_index).is_file()

    return {
        "valid": True,
        "num_domains": len(cfg.domains),
        "weight_sum": round(weight_sum, 8),
        "domains": [
            {
                "name": d.name,
                "weight": d.weight,
                "path": d.path,
                "text_field": d.text_field,
                "data_dirs": list(d.data_dirs),
                "format": d.doc_format,
            }
            for d in cfg.domains
        ],
        "tokenizer": cfg.tokenizer,
        "tokenizer_status": tokenizer_status,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "dtype": cfg.dtype,
        "shard_size_tokens": cfg.shard_size_tokens,
        "val_tokens": cfg.val_tokens,
        "val_ratio": cfg.val_ratio,
        "decontaminate_benchmarks": list(cfg.decontaminate_benchmarks),
        "decontaminate_index": cfg.decontaminate_index,
        "decontaminate_index_exists": decontam_index_exists,
        "output_dir": cfg.output_dir,
    }
