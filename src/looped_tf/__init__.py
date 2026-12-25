"""Prelude-Core-Coda Looped Transformer package."""

from .attention import GQAAttention, RotaryEmbedding, apply_rotary_emb, repeat_kv
from .blocks import SwiGLUMLP, TransformerBlock
from .chat_template import (
    ENDOFTEXT_TOKEN,
    IGNORE_INDEX,
    IM_END_TOKEN,
    IM_START_TOKEN,
    PAD_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VALID_ROLES,
    encode_chat_example,
    encode_chat_prompt,
    encode_chat_tokens,
    format_assistant_content,
    format_chat,
    format_message,
    pack_chat_examples,
)
from .checkpoint import (
    PreemptionSignalHandler,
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
from .serving import CDBStreamingEngine, GenerationStats, StreamChunk, sample_next_token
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
    "CDBStreamingEngine",
    "ContinuousDepthBatcher",
    "CopyOnExitCache",
    "DecontaminationIndex",
    "ENDOFTEXT_TOKEN",
    "ExactDepthCache",
    "GQAAttention",
    "GenerationStats",
    "HybridMuonAdamW",
    "IGNORE_INDEX",
    "IM_END_TOKEN",
    "IM_START_TOKEN",
    "LoopedTokenizer",
    "LoopedTransformerConfig",
    "MemmapShardDataset",
    "ModelOutput",
    "PAD_TOKEN",
    "PreemptionSignalHandler",
    "PreludeCoreCodaLM",
    "RMSNorm",
    "RecycledFinalStateCache",
    "RotaryEmbedding",
    "SandwichNorm",
    "StateLoopCell",
    "StreamChunk",
    "SwiGLUMLP",
    "THINK_END_TOKEN",
    "THINK_START_TOKEN",
    "TelemetryLogger",
    "TrainConfig",
    "TransformerBlock",
    "VALID_ROLES",
    "adaptive_halting_step",
    "apply_rotary_emb",
    "build_decontamination_index",
    "build_optimizer",
    "capture_rng_state",
    "check_contraction_health",
    "compute_step_kl",
    "create_kv_cache",
    "encode_chat_example",
    "encode_chat_prompt",
    "encode_chat_tokens",
    "estimate_peak_tflops",
    "estimate_tbptt_step_flops",
    "evaluate_contraction_and_depths",
    "find_latest_checkpoint",
    "format_assistant_content",
    "format_chat",
    "format_message",
    "has_split",
    "load_data_meta",
    "load_training_checkpoint",
    "load_yaml_config",
    "pack_chat_examples",
    "repeat_kv",
    "restore_rng_state",
    "sample_next_token",
    "save_training_checkpoint",
]
