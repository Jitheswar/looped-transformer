"""Configuration dataclasses and YAML/JSON serialization for Prelude-Core-Coda Looped Transformer."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VALID_KV_CACHE_MODES = frozenset({"recycled", "copy_on_exit", "exact_depth"})
VALID_STRATEGIES = frozenset({"single", "ddp", "fsdp"})
# Training supports fp32 or bf16 autocast only. fp16 would require a GradScaler (and Muon/FSDP
# have no loss-scaling path), so it is rejected rather than silently training unscaled.
VALID_DTYPES = frozenset({"float32", "bfloat16"})
VALID_OPTIMIZERS = frozenset({"adamw", "muon"})
VALID_HALTING_PROBES = frozenset({"coda", "logit_lens"})


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(
                f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _require_float(name: str, value: Any, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be a finite float{suffix}, got {value!r}")
    return value


@dataclass
class LoopedTransformerConfig:
    """Architecture, recurrence, training, and inference config for PreludeCoreCodaLM."""

    # Model architecture
    vocab_size: int = 2048
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: int = 2
    mlp_hidden_dim: int = 688
    prelude_layers: int = 2
    core_layers: int = 4
    coda_layers: int = 2
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1.0e-6
    attn_dropout: float = 0.0
    tie_word_embeddings: bool = False
    use_step_embeddings: bool = False
    use_qk_norm: bool = False
    use_gated_attn: bool = False
    use_stateloop: bool = False
    stateloop_dim_ratio: float = 0.5
    use_mtp: bool = False
    mtp_loss_weight: float = 0.3
    init_state_scale: float = 1.0
    core_norm_post_init_scale: float = 0.02
    # Dory 2.0 Adaptive-Delta loop update: s_i = s_{i-1} + beta_i * (core(s_{i-1}) - s_{i-1}),
    # beta_i = sigmoid(Linear([s_{i-1}, core_out])). Off by default (backward compatible).
    use_adaptive_delta: bool = False
    adaptive_delta_init_bias: float = 3.0
    # Dory 2.0 zero-init loop conditioning on (loop index i, loop budget R). Off by default.
    use_loop_conditioning: bool = False
    loop_cond_rank: int = 32
    loop_cond_num_freqs: int = 8

    # Recurrence & TBPTT
    r_min: int = 1
    r_max: int = 64
    r_mean: float = 8.0
    r_sigma: float = 0.5
    default_r: int = 8
    k_bptt: int = 8
    aux_depth_loss_weight: float = 0.1

    # Inference & KV cache
    kv_cache_mode: str = "recycled"
    halting_probe: str = "coda"
    halting_tau: float = 5.0e-4
    cdb_min_batch: int = 4

    def __post_init__(self) -> None:
        for _iname in (
            "vocab_size",
            "d_model",
            "n_heads",
            "n_kv_heads",
            "mlp_hidden_dim",
            "prelude_layers",
            "core_layers",
            "coda_layers",
            "max_seq_len",
            "r_min",
            "r_max",
            "default_r",
            "k_bptt",
            "cdb_min_batch",
            "loop_cond_rank",
            "loop_cond_num_freqs",
        ):
            _require_int(_iname, getattr(self, _iname))
        for _bname in (
            "tie_word_embeddings",
            "use_step_embeddings",
            "use_qk_norm",
            "use_gated_attn",
            "use_stateloop",
            "use_mtp",
            "use_adaptive_delta",
            "use_loop_conditioning",
        ):
            _require_bool(_bname, getattr(self, _bname))
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.d_model // self.n_heads}) must be even for RoPE"
            )
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.mlp_hidden_dim <= 0:
            raise ValueError(f"mlp_hidden_dim must be positive, got {self.mlp_hidden_dim}")
        if self.prelude_layers < 0 or self.core_layers < 1 or self.coda_layers < 0:
            raise ValueError(
                "Layer counts must satisfy prelude>=0, core>=1, coda>=0; "
                f"got ({self.prelude_layers}, {self.core_layers}, {self.coda_layers})"
            )
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        for _fname in (
            "rope_theta",
            "rms_norm_eps",
            "attn_dropout",
            "stateloop_dim_ratio",
            "mtp_loss_weight",
            "init_state_scale",
            "core_norm_post_init_scale",
            "r_mean",
            "r_sigma",
            "aux_depth_loss_weight",
            "halting_tau",
            "adaptive_delta_init_bias",
        ):
            _require_float(_fname, getattr(self, _fname))
        if self.loop_cond_rank < 1:
            raise ValueError(f"loop_cond_rank must be >= 1, got {self.loop_cond_rank}")
        if self.loop_cond_num_freqs < 1:
            raise ValueError(f"loop_cond_num_freqs must be >= 1, got {self.loop_cond_num_freqs}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")
        if not (0.0 <= self.attn_dropout < 1.0):
            raise ValueError(f"attn_dropout must be in [0.0, 1.0), got {self.attn_dropout}")
        if self.r_min < 1:
            raise ValueError(f"r_min must be >= 1, got {self.r_min}")
        if self.r_max < self.r_min:
            raise ValueError(f"r_max ({self.r_max}) must be >= r_min ({self.r_min})")
        if self.default_r < 1:
            raise ValueError(f"default_r must be >= 1, got {self.default_r}")
        if self.r_mean <= 0:
            raise ValueError(f"r_mean must be > 0, got {self.r_mean}")
        if self.r_sigma < 0:
            raise ValueError(f"r_sigma must be >= 0, got {self.r_sigma}")
        if self.k_bptt < 1:
            raise ValueError(f"k_bptt must be >= 1, got {self.k_bptt}")
        if self.aux_depth_loss_weight < 0.0:
            raise ValueError(
                f"aux_depth_loss_weight must be >= 0.0, got {self.aux_depth_loss_weight}"
            )
        if self.kv_cache_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {sorted(VALID_KV_CACHE_MODES)}, "
                f"got {self.kv_cache_mode!r}"
            )
        if self.halting_probe not in VALID_HALTING_PROBES:
            raise ValueError(
                f"halting_probe must be one of {sorted(VALID_HALTING_PROBES)}, "
                f"got {self.halting_probe!r}"
            )
        if self.halting_tau < 0.0:
            raise ValueError(f"halting_tau must be >= 0.0, got {self.halting_tau}")
        if self.cdb_min_batch < 1:
            raise ValueError(f"cdb_min_batch must be >= 1, got {self.cdb_min_batch}")
        if self.init_state_scale <= 0.0:
            raise ValueError(f"init_state_scale must be > 0.0, got {self.init_state_scale}")
        if self.core_norm_post_init_scale <= 0.0:
            raise ValueError(
                f"core_norm_post_init_scale must be > 0.0, got {self.core_norm_post_init_scale}"
            )
        if self.stateloop_dim_ratio <= 0.0:
            raise ValueError(
                f"stateloop_dim_ratio must be > 0.0, got {self.stateloop_dim_ratio}"
            )
        if self.mtp_loss_weight < 0.0:
            raise ValueError(
                f"mtp_loss_weight must be >= 0.0, got {self.mtp_loss_weight}"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def total_physical_layers(self) -> int:
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def num_kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def effective_depth(self, num_steps: int | None = None) -> int:
        r = self.default_r if num_steps is None else num_steps
        return r * self.core_layers

    def to_dict(self) -> dict[str, Any]:
        """Serialize config with required top-level checkpoint keys."""
        data = asdict(self)
        # Ensure required keys are always explicitly present at top level.
        data["prelude_layers"] = self.prelude_layers
        data["core_layers"] = self.core_layers
        data["coda_layers"] = self.coda_layers
        data["default_r"] = self.default_r
        data["kv_cache_mode"] = self.kv_cache_mode
        return data

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopedTransformerConfig:
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> LoopedTransformerConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> LoopedTransformerConfig:
        model_cfg, _ = load_yaml_config(path)
        return model_cfg


_TRAIN_ALIASES = ("micro_batch_size", "total_steps")


@dataclass
class TrainConfig:
    """Training hyperparameters loaded alongside LoopedTransformerConfig."""

    batch_size: int = 4
    grad_accum: int = 1
    seq_len: int = 128
    lr: float = 3.0e-4
    weight_decay: float = 0.01
    warmup_steps: int = 5
    max_steps: int = 30
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    distributed_strategy: str = "ddp"
    use_sdpa: bool = True
    seed: int = 42
    log_interval: int = 5
    compile_model: bool = False
    compile_mode: str = "default"
    data_dir: str | None = None
    tokenizer: str | None = None
    eval_interval: int = 0
    eval_batches: int = 4
    eval_depths: list[int] = field(default_factory=lambda: [4, 8, 16, 32])
    peak_tflops: float | None = None
    checkpoint_interval: int = 0
    keep_last_n: int = 3
    activation_checkpointing: bool = False
    beta1: float = 0.9
    beta2: float = 0.95
    min_lr_ratio: float = 0.1
    optimizer: str = "adamw"
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float | None = None
    core_norm_post_lr_mult: float = 1.0

    def __post_init__(self) -> None:
        for _iname in (
            "batch_size",
            "grad_accum",
            "seq_len",
            "warmup_steps",
            "max_steps",
            "seed",
            "log_interval",
            "eval_interval",
            "eval_batches",
            "checkpoint_interval",
            "keep_last_n",
            "muon_ns_steps",
        ):
            _require_int(_iname, getattr(self, _iname))
        for _bname in ("use_sdpa", "compile_model", "activation_checkpointing"):
            _require_bool(_bname, getattr(self, _bname))
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        for _fname in (
            "lr",
            "weight_decay",
            "grad_clip",
            "beta1",
            "beta2",
            "min_lr_ratio",
            "muon_momentum",
            "core_norm_post_lr_mult",
        ):
            _require_float(_fname, getattr(self, _fname))
        for _fname in ("peak_tflops", "muon_lr", "muon_weight_decay"):
            _require_float(_fname, getattr(self, _fname), allow_none=True)
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if not (0.0 <= self.beta1 < 1.0):
            raise ValueError(f"beta1 must be in [0.0, 1.0), got {self.beta1}")
        if not (0.0 <= self.beta2 < 1.0):
            raise ValueError(f"beta2 must be in [0.0, 1.0), got {self.beta2}")
        if self.eval_batches < 1:
            raise ValueError(f"eval_batches must be >= 1, got {self.eval_batches}")
        if (
            not isinstance(self.eval_depths, (list, tuple))
            or len(self.eval_depths) == 0
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.eval_depths)
        ):
            raise ValueError(
                f"eval_depths must be a non-empty list or tuple of positive integers, got {self.eval_depths!r}"
            )
        if self.peak_tflops is not None and self.peak_tflops <= 0.0:
            raise ValueError(f"peak_tflops must be > 0, got {self.peak_tflops}")
        if self.dtype == "float16":
            raise ValueError(
                "dtype 'float16' is not supported for training (no GradScaler / loss scaling is "
                f"wired); use one of {sorted(VALID_DTYPES)}"
            )
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        if self.log_interval < 1:
            raise ValueError(f"log_interval must be a positive integer, got {self.log_interval!r}")
        if self.distributed_strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"distributed_strategy must be one of {sorted(VALID_STRATEGIES)}, "
                f"got {self.distributed_strategy!r}"
            )
        if self.keep_last_n < 1:
            raise ValueError(f"keep_last_n must be >= 1, got {self.keep_last_n}")
        if self.eval_interval < 0:
            raise ValueError(f"eval_interval must be >= 0, got {self.eval_interval}")
        if self.checkpoint_interval < 0:
            raise ValueError(
                f"checkpoint_interval must be >= 0, got {self.checkpoint_interval}"
            )
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(
                f"min_lr_ratio must be in [0.0, 1.0], got {self.min_lr_ratio}"
            )
        if self.optimizer not in VALID_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {sorted(VALID_OPTIMIZERS)}, got {self.optimizer!r}"
            )
        if self.muon_lr is not None and self.muon_lr <= 0.0:
            raise ValueError(f"muon_lr must be > 0, got {self.muon_lr}")
        if not (0.0 <= self.muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1), got {self.muon_momentum}")
        if self.muon_ns_steps < 1:
            raise ValueError(f"muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.muon_weight_decay is not None and self.muon_weight_decay < 0.0:
            raise ValueError(f"muon_weight_decay must be >= 0, got {self.muon_weight_decay}")
        if self.core_norm_post_lr_mult <= 0.0:
            raise ValueError(
                f"core_norm_post_lr_mult must be > 0, got {self.core_norm_post_lr_mult}"
            )

    @property
    def micro_batch_size(self) -> int:
        return self.batch_size

    @micro_batch_size.setter
    def micro_batch_size(self, value: int) -> None:
        val = _require_int("micro_batch_size", value)
        if val < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {value!r}")
        self.batch_size = val

    @property
    def total_steps(self) -> int:
        return self.max_steps

    @total_steps.setter
    def total_steps(self, value: int) -> None:
        val = _require_int("total_steps", value)
        if val < 1:
            raise ValueError(f"total_steps must be >= 1, got {value!r}")
        self.max_steps = val

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        mapped = dict(data)
        if "micro_batch_size" in mapped and "batch_size" in mapped:
            a, b = mapped["micro_batch_size"], mapped["batch_size"]
            if not (type(a) is type(b) and a == b):
                raise ValueError(
                    f"Conflicting values for micro_batch_size ({a!r}) "
                    f"and batch_size ({b!r})"
                )
        elif "micro_batch_size" in mapped:
            mapped["batch_size"] = mapped["micro_batch_size"]
        if "total_steps" in mapped and "max_steps" in mapped:
            a, b = mapped["total_steps"], mapped["max_steps"]
            if not (type(a) is type(b) and a == b):
                raise ValueError(
                    f"Conflicting values for total_steps ({a!r}) "
                    f"and max_steps ({b!r})"
                )
        elif "total_steps" in mapped:
            mapped["max_steps"] = mapped["total_steps"]
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in mapped.items() if k in valid_names}
        return cls(**filtered)


def load_yaml_config(path: str | Path) -> tuple[LoopedTransformerConfig, TrainConfig]:
    """Load `(LoopedTransformerConfig, TrainConfig)` from a YAML file.

    Supports either nested (`model:` / `train:`) or flat YAML schemas. Unknown keys are
    rejected (a typo such as `grad_acum` must not silently fall back to a default).
    """
    with Path(path).open("r", encoding="utf-8") as f:
        loaded = yaml.load(f, Loader=_UniqueKeySafeLoader)
    raw = {} if loaded is None else loaded
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    model_names = {f.name for f in fields(LoopedTransformerConfig)}
    train_names = {f.name for f in fields(TrainConfig)} | set(_TRAIN_ALIASES)
    if "model" in raw or "train" in raw:
        extra_top = sorted(set(raw) - {"model", "train"})
        if extra_top:
            raise ValueError(f"Unknown top-level YAML keys in {path}: {extra_top}")
        m_val = raw.get("model")
        t_val = raw.get("train")
        model_raw = {} if m_val is None else m_val
        train_raw = {} if t_val is None else t_val
        for section, sec_raw in (("model", model_raw), ("train", train_raw)):
            if not isinstance(sec_raw, dict):
                raise ValueError(f"YAML section '{section}' in {path} must be a mapping")
        unknown_model = sorted(set(model_raw) - model_names)
        unknown_train = sorted(set(train_raw) - train_names)
        if unknown_model:
            raise ValueError(f"Unknown keys in YAML 'model' section of {path}: {unknown_model}")
        if unknown_train:
            raise ValueError(f"Unknown keys in YAML 'train' section of {path}: {unknown_train}")
    else:
        model_raw = raw
        train_raw = raw
        unknown = sorted(set(raw) - model_names - train_names)
        if unknown:
            raise ValueError(f"Unknown keys in YAML {path}: {unknown}")
    model_cfg = LoopedTransformerConfig.from_dict(model_raw)
    train_cfg = TrainConfig.from_dict(train_raw)
    if train_cfg.seq_len > model_cfg.max_seq_len:
        raise ValueError(
            f"train.seq_len ({train_cfg.seq_len}) must be <= model.max_seq_len "
            f"({model_cfg.max_seq_len}) in {path}"
        )
    return model_cfg, train_cfg
