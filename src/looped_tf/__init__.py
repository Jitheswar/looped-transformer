"""Prelude-Core-Coda Looped Transformer package."""

from .attention import GQAAttention, RotaryEmbedding, apply_rotary_emb, repeat_kv
from .blocks import SwiGLUMLP, TransformerBlock
from .checkpoint import (
    capture_rng_state,
    find_latest_checkpoint,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
)
from .config import LoopedTransformerConfig, TrainConfig, load_yaml_config
from .data import MemmapShardDataset, has_split, load_data_meta
from .decontaminate import DecontaminationIndex, build_decontamination_index
from .halting import (
    AdaptiveHaltingOutput,
    CDBRequest,
    CDBResult,
    ContinuousDepthBatcher,
    adaptive_halting_step,
    compute_step_kl,
)
from .kv_cache import (
    BaseLoopedKVCache,
    CopyOnExitCache,
    ExactDepthCache,
    RecycledFinalStateCache,
    create_kv_cache,
)
from .model import ModelOutput, PreludeCoreCodaLM
from .norms import RMSNorm, SandwichNorm
from .optim import HybridMuonAdamW, build_optimizer
from .stateloop import StateLoopCell
from .tokenizer import LoopedTokenizer
from .telemetry import (
    TelemetryLogger,
    check_contraction_health,
    estimate_peak_tflops,
    estimate_tbptt_step_flops,
    evaluate_contraction_and_depths,
)

__all__ = [
    "AdaptiveHaltingOutput",
    "BaseLoopedKVCache",
    "CDBRequest",
    "CDBResult",
    "ContinuousDepthBatcher",
    "CopyOnExitCache",
    "DecontaminationIndex",
    "ExactDepthCache",
    "GQAAttention",
    "HybridMuonAdamW",
    "LoopedTokenizer",
    "LoopedTransformerConfig",
    "MemmapShardDataset",
    "ModelOutput",
    "PreludeCoreCodaLM",
    "RMSNorm",
    "RecycledFinalStateCache",
    "RotaryEmbedding",
    "SandwichNorm",
    "StateLoopCell",
    "SwiGLUMLP",
    "TelemetryLogger",
    "TrainConfig",
    "TransformerBlock",
    "adaptive_halting_step",
    "apply_rotary_emb",
    "build_decontamination_index",
    "build_optimizer",
    "capture_rng_state",
    "check_contraction_health",
    "compute_step_kl",
    "create_kv_cache",
    "estimate_peak_tflops",
    "estimate_tbptt_step_flops",
    "evaluate_contraction_and_depths",
    "find_latest_checkpoint",
    "has_split",
    "load_data_meta",
    "load_training_checkpoint",
    "load_yaml_config",
    "repeat_kv",
    "restore_rng_state",
    "save_training_checkpoint",
]
