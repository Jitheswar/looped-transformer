"""Live adaptive-depth streaming generation engine wrapping ContinuousDepthBatcher."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .chat_template import IM_END_TOKEN, encode_chat_prompt
from .halting import CDBRequest, ContinuousDepthBatcher
from .kv_cache import create_kv_cache
from .model import PreludeCoreCodaLM
from .tokenizer import LoopedTokenizer

_DEFAULT_TOKENIZER_PATH = Path("tokenizers/looped_50k/tokenizer.json")


class StreamChunk(NamedTuple):
    """Single streamed token emitted by ``CDBStreamingEngine``."""

    token_id: int
    text: str
    exit_depth: int


@dataclass
class GenerationStats:
    """Per-turn telemetry collected by ``CDBStreamingEngine``."""

    prompt_tokens: int
    completion_tokens: int
    mean_depth: float
    min_depth: int
    max_depth: int
    elapsed_s: float
    tok_s: float
    finish_reason: str
    depths: list[int] = field(default_factory=list)


def sample_next_token(
    logits: Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID from 1D logits via greedy argmax or temperature/top-p sampling."""
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError(f"temperature must be a finite number >= 0.0, got {temperature!r}")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not (0.0 <= top_p <= 1.0)
    ):
        raise ValueError(f"top_p must be a finite number in [0.0, 1.0], got {top_p!r}")
    if logits.ndim != 1:
        logits = logits.reshape(-1)
    if temperature < 1.0e-6 or top_p <= 0.0:
        return int(logits.argmax(dim=-1).item())

    logits_f = logits.float()
    shifted = logits_f - logits_f.max(dim=-1, keepdim=True).values
    probs = F.softmax(shifted / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cumulative - sorted_probs) > float(top_p)
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1.0e-12)
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_indices[sampled_pos].item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _resolve_checkpoint_dir(checkpoint: str | Path) -> Path:
    path = Path(checkpoint)
    if path.is_file() and path.suffix == ".safetensors":
        return path.parent
    if path.is_dir():
        return path
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")


def _resolve_tokenizer_spec(ckpt_dir: Path, tokenizer_spec: str | None) -> str:
    if tokenizer_spec is not None and tokenizer_spec.strip():
        return tokenizer_spec.strip()
    spec_file = ckpt_dir / "tokenizer_spec.json"
    if spec_file.is_file():
        data = json.loads(spec_file.read_text(encoding="utf-8"))
        spec = data.get("tokenizer_spec")
        if isinstance(spec, str) and spec.strip():
            return spec.strip()
    if _DEFAULT_TOKENIZER_PATH.is_file():
        return f"hf:{_DEFAULT_TOKENIZER_PATH}"
    raise FileNotFoundError(
        "Could not auto-detect tokenizer_spec.json in checkpoint dir and default "
        f"{_DEFAULT_TOKENIZER_PATH} was not found; pass --tokenizer explicitly."
    )


def _restore_fp32_rope(rope: Any, device: torch.device) -> None:
    """Recompute RoPE ``inv_freq`` in fp32 and rebuild the fp32 cos/sin tables on ``device``."""
    head_dim = int(rope.head_dim)
    inv_freq = 1.0 / (
        float(rope.theta)
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    rope.inv_freq = inv_freq
    rope._build_cache(int(rope.max_seq_len), device=device)
    rope.cos_cached = rope.cos_cached.float()
    rope.sin_cached = rope.sin_cached.float()


def _resolve_dtype(dtype: str | torch.dtype | None, device: torch.device) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(mapping)}")
    if device.type == "cpu" and dtype == "float16":
        return torch.float32
    return mapping[dtype]


class CDBStreamingEngine:
    """Autoregressive streaming engine backed by ``ContinuousDepthBatcher``.

    Uses ``halting_probe="coda"`` and ``RecycledFinalStateCache`` by default to preserve
    the repository's exact adaptive halting behavior and constant memory footprint.
    """

    def __init__(
        self,
        model: PreludeCoreCodaLM,
        tokenizer: LoopedTokenizer,
        *,
        tau: float = 5.0e-4,
        r_min: int = 1,
        r_max: int = 32,
        kv_cache_mode: str = "recycled",
        halting_probe: str = "coda",
    ) -> None:
        if (
            isinstance(r_min, bool)
            or not isinstance(r_min, int)
            or isinstance(r_max, bool)
            or not isinstance(r_max, int)
            or r_min < 1
            or r_max < r_min
        ):
            raise ValueError(f"Invalid depth bounds: r_min={r_min!r}, r_max={r_max!r}")
        if (
            isinstance(tau, bool)
            or not isinstance(tau, (int, float))
            or not math.isfinite(tau)
            or tau < 0.0
        ):
            raise ValueError(f"tau must be a finite number >= 0.0, got {tau!r}")
        cache_str = str(kv_cache_mode)
        if cache_str not in {"recycled", "copy_on_exit", "exact_depth"}:
            raise ValueError(
                f"kv_cache_mode must be one of ['copy_on_exit', 'exact_depth', 'recycled'], "
                f"got {kv_cache_mode!r}"
            )
        probe_str = str(halting_probe)
        if probe_str not in {"coda", "logit_lens"}:
            raise ValueError(
                f"halting_probe must be 'coda' or 'logit_lens', got {halting_probe!r}"
            )

        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.tau = float(tau)
        self.r_min = int(r_min)
        self.r_max = int(r_max)
        self.kv_cache_mode = cache_str
        self.halting_probe = probe_str

        first_param = next(self.model.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype
        # Pre-warm RoPE buffers on device so inference_mode() never mutates/reallocates.
        # Loading in bf16 casts the non-persistent ``inv_freq`` buffer to bf16; rebuild it in
        # fp32 from ``theta`` first so the cos/sin tables are exact (fp32) regardless of dtype.
        _restore_fp32_rope(self.model.rope, self.device)

        tok_stops = getattr(tokenizer, "stop_token_ids", None)
        if tok_stops is not None:
            stops: set[int] = {int(tid) for tid in tok_stops}
        else:
            stops = {int(tokenizer.eos_id)}
            im_end_id = tokenizer.token_to_id(IM_END_TOKEN)
            if im_end_id is not None:
                stops.add(int(im_end_id))
        self.stop_token_ids: set[int] = stops
        self.last_stats: GenerationStats | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        tokenizer_spec: str | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        tau: float = 5.0e-4,
        r_min: int = 1,
        r_max: int = 32,
        kv_cache_mode: str = "recycled",
        halting_probe: str = "coda",
    ) -> CDBStreamingEngine:
        """Load a ``PreludeCoreCodaLM`` checkpoint and tokenizer into a streaming engine."""
        ckpt_dir = _resolve_checkpoint_dir(checkpoint)
        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        resolved_dtype = _resolve_dtype(dtype, resolved_device)
        resolved_tok_spec = _resolve_tokenizer_spec(ckpt_dir, tokenizer_spec)

        model = PreludeCoreCodaLM.from_pretrained(
            ckpt_dir, device=resolved_device, dtype=resolved_dtype
        )
        tokenizer = LoopedTokenizer(resolved_tok_spec)
        return cls(
            model=model,
            tokenizer=tokenizer,
            tau=tau,
            r_min=r_min,
            r_max=r_max,
            kv_cache_mode=kv_cache_mode,
            halting_probe=halting_probe,
        )

    @torch.inference_mode()
    def stream_token_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        tau: float | None = None,
        r_max: int | None = None,
        seed: int | None = 42,
        stop_token_ids: set[int] | None = None,
        deadline: float | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield ``StreamChunk(token_id, text, exit_depth)`` token-by-token via CDB.

        ``deadline`` is an absolute ``time.perf_counter()`` timestamp; generation (including
        prompt prefill) stops with ``finish_reason="timeout"`` once it has passed.
        """
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be an integer >= 0, got {max_new_tokens!r}")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0.0
        ):
            raise ValueError(f"temperature must be a finite number >= 0.0, got {temperature!r}")
        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not (0.0 <= top_p <= 1.0)
        ):
            raise ValueError(f"top_p must be a finite number in [0.0, 1.0], got {top_p!r}")
        if r_max is not None and (isinstance(r_max, bool) or not isinstance(r_max, int)):
            raise ValueError(f"r_max must be an integer, got {r_max!r}")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        eff_tau = self.tau if tau is None else float(tau)
        eff_r_max = self.r_max if r_max is None else r_max
        if (tau is not None and isinstance(tau, bool)) or not math.isfinite(eff_tau) or eff_tau < 0.0:
            raise ValueError(f"tau must be a finite number >= 0.0, got {eff_tau}")
        if eff_r_max < self.r_min:
            raise ValueError(f"r_max ({eff_r_max}) must be >= r_min ({self.r_min})")
        eff_stops = self.stop_token_ids if stop_token_ids is None else set(stop_token_ids)
        max_seq_len = int(self.model.config.max_seq_len)

        ids = [int(t) for t in prompt_ids]
        if not ids:
            ids = [int(self.tokenizer.eos_id)]
        if max_seq_len <= 1:
            ids = ids[-1:]
        elif len(ids) >= max_seq_len:
            ids = ids[-(max_seq_len - 1) :]

        cache = create_kv_cache(
            config=self.model.config,
            batch_size=1,
            max_seq_len=max_seq_len,
            device=self.device,
            dtype=self.dtype,
            mode=self.kv_cache_mode,
            num_steps=eff_r_max,
        )
        batcher = ContinuousDepthBatcher(
            model=self.model,
            max_active_slots=1,
            min_stage_batch=1,
            tau=eff_tau,
            r_min=self.r_min,
            r_max=eff_r_max,
            kv_cache_mode=self.kv_cache_mode,
            halting_probe=self.halting_probe,
            use_kv_cache=True,
            max_seq_len=max_seq_len,
        )
        gen = (
            torch.Generator(device=self.device).manual_seed(int(seed))
            if seed is not None
            else None
        )

        pending_ids: list[int] = []
        pending_depths: list[int] = []
        depths: list[int] = []
        finish_reason = "length"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        try:
            # Prefill prompt[:-1] through CDB so the final prompt token runs with full context.
            for pos, tok in enumerate(ids[:-1]):
                if deadline is not None and time.perf_counter() > deadline:
                    finish_reason = "timeout"
                    return
                batcher.run(
                    [CDBRequest(request_id=0, token_id=tok, position=pos, cache_slot=0)],
                    sync_cuda=False,
                    kv_cache=cache,
                    generator=gen,
                )

            cur_tok = ids[-1]
            cur_pos = len(ids) - 1

            for _ in range(max_new_tokens):
                if deadline is not None and time.perf_counter() > deadline:
                    finish_reason = "timeout"
                    break
                if cur_pos >= max_seq_len:
                    finish_reason = "length"
                    break

                res = batcher.run(
                    [CDBRequest(request_id=0, token_id=cur_tok, position=cur_pos, cache_slot=0)],
                    sync_cuda=False,
                    kv_cache=cache,
                    generator=gen,
                )
                logits = res.logits[0]
                exit_depth = int(res.exit_depths[0].item())
                next_tok = sample_next_token(
                    logits,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )
                if next_tok in eff_stops:
                    finish_reason = "stop"
                    break

                depths.append(exit_depth)

                pending_ids.append(next_tok)
                pending_depths.append(exit_depth)
                chunk_text = self.tokenizer.decode(pending_ids, skip_special_tokens=False)
                if not chunk_text.endswith("\ufffd"):
                    for p_tok, p_depth in zip(pending_ids[:-1], pending_depths[:-1]):
                        yield StreamChunk(token_id=p_tok, text="", exit_depth=p_depth)
                    yield StreamChunk(
                        token_id=pending_ids[-1], text=chunk_text, exit_depth=pending_depths[-1]
                    )
                    pending_ids.clear()
                    pending_depths.clear()

                cur_tok = next_tok
                cur_pos += 1

            if pending_ids:
                flushed_text = self.tokenizer.decode(pending_ids, skip_special_tokens=False)
                for p_tok, p_depth in zip(pending_ids[:-1], pending_depths[:-1]):
                    yield StreamChunk(token_id=p_tok, text="", exit_depth=p_depth)
                yield StreamChunk(
                    token_id=pending_ids[-1], text=flushed_text, exit_depth=pending_depths[-1]
                )
                pending_ids.clear()
                pending_depths.clear()
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = max(1.0e-6, time.perf_counter() - t0)
            n_comp = len(depths)
            mean_d = (sum(depths) / n_comp) if n_comp > 0 else 0.0
            min_d = min(depths) if n_comp > 0 else 0
            max_d = max(depths) if n_comp > 0 else 0
            self.last_stats = GenerationStats(
                prompt_tokens=len(ids),
                completion_tokens=n_comp,
                mean_depth=float(mean_d),
                min_depth=int(min_d),
                max_depth=int(max_d),
                elapsed_s=float(elapsed),
                tok_s=float(n_comp / elapsed) if n_comp > 0 else 0.0,
                finish_reason=finish_reason,
                depths=depths,
            )

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        tau: float | None = None,
        r_max: int | None = None,
        seed: int | None = 42,
        add_generation_prompt: bool = True,
        deadline: float | None = None,
    ) -> Iterator[StreamChunk]:
        """Format chat history via ChatML and stream assistant tokens with live exit depth."""
        prompt_ids = encode_chat_prompt(
            messages,
            self.tokenizer,
            add_generation_prompt=add_generation_prompt,
        )
        yield from self.stream_token_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            tau=tau,
            r_max=r_max,
            seed=seed,
            deadline=deadline,
        )
