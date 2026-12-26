"""lm-eval-harness adapter for Prelude-Core-Coda Looped Transformers.

Supports fixed-depth (`halting_mode="fixed"`) and zero-parameter KL adaptive halting
(`halting_mode="cdb"`), reusing `RecycledFinalStateCache`, `CopyOnExitCache`, and
`ContinuousDepthBatcher` directly from `looped_tf`.

Keep `lm_eval` out of `looped_tf/__init__.py` so core training installs stay minimal.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
from torch import Tensor

from .halting import CDBRequest, ContinuousDepthBatcher, compute_step_kl
from .kv_cache import create_kv_cache
from .model import PreludeCoreCodaLM
from .tokenizer import LoopedTokenizer

logger = logging.getLogger("looped_tf.eval_adapter")

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_VALID_HALTING_MODES = frozenset({"fixed", "cdb"})
_VALID_HALTING_PROBES = frozenset({"coda", "logit_lens"})
_VALID_CACHE_MODES = frozenset({"recycled", "copy_on_exit"})


class _EvalTokenizer:
    """Tokenizer supporting ``hf:/path/to/tokenizer.json``, ``tiktoken``, and raw UTF-8 ``byte``."""

    def __init__(self, encoding_name: str, model_vocab_size: int) -> None:
        self.encoding_name = encoding_name
        self.model_vocab_size = model_vocab_size
        self._warned_vocab_fold = False

        self._tok = LoopedTokenizer(encoding_name)
        self.raw_vocab_size = int(self._tok.vocab_size)
        raw_eot = int(self._tok.eos_id)

        if model_vocab_size < self.raw_vocab_size:
            self._fold_vocab = True
            self.eot_token_id = min(raw_eot, model_vocab_size - 1)
            logger.warning(
                "Model vocab_size (%d) is smaller than tokenizer %r vocab (%d); "
                "folding token IDs modulo %d for smoke/debug evaluation.",
                model_vocab_size,
                encoding_name,
                self.raw_vocab_size,
                model_vocab_size,
            )
            self._warned_vocab_fold = True
        else:
            self._fold_vocab = False
            self.eot_token_id = raw_eot

    def encode(self, text: str) -> list[int]:
        ids = self._tok.encode(text)
        if self._fold_vocab:
            return [tok % self.model_vocab_size for tok in ids]
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return self._tok.decode(token_ids, skip_special_tokens=False)


def _parse_until(until: Any) -> list[str]:
    if until is None:
        return []
    if isinstance(until, str):
        return [until] if until else []
    if isinstance(until, (list, tuple)):
        return [str(s) for s in until if isinstance(s, str) and s]
    return []


def _truncate_at_stop(text: str, stop_strings: list[str]) -> tuple[str, bool]:
    earliest: int | None = None
    for stop in stop_strings:
        idx = text.find(stop)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


def _stable_item_seed(base_seed: int, token_ids: list[int], position: int = 0) -> int:
    """Derive a deterministic 63-bit RNG seed independent of batching, padding, and order."""
    h = hashlib.blake2b(digest_size=8)
    h.update(int(base_seed).to_bytes(8, "little", signed=True))
    h.update(int(position).to_bytes(8, "little", signed=True))
    h.update(len(token_ids).to_bytes(8, "little", signed=False))
    if token_ids:
        h.update(b"".join((int(t) & 0xFFFFFFFF).to_bytes(4, "little", signed=False) for t in token_ids))
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def _sample_next_tokens(
    logits: Tensor,
    do_sample: bool,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Select next token IDs `[B]` via greedy argmax or temperature/top-p sampling."""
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
    if not do_sample or temperature < 1.0e-6 or top_p <= 0.0:
        return logits.argmax(dim=-1)

    logits_f = logits.float()
    shifted = logits_f - logits_f.max(dim=-1, keepdim=True).values
    probs = F.softmax(shifted / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability over top_p.
        remove_mask = (cumulative - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(-1, sampled_pos).squeeze(-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@register_model("looped_tf")
class LoopedTFHarnessLM(LM):
    """`lm-eval-harness` wrapper for `PreludeCoreCodaLM` checkpoints."""

    def __init__(
        self,
        pretrained: str | Path,
        dtype: str = "bfloat16",
        tokenizer: str = "gpt2",
        halting_mode: str = "fixed",
        num_steps: int | str | None = None,
        tau: float | str = 5.0e-4,
        r_max: int | str = 32,
        kv_cache_mode: str = "recycled",
        halting_probe: str = "coda",
        batch_size: int | str = 16,
        device: str | None = None,
        r_min: int | str = 1,
        max_gen_toks: int | str = 256,
        seed: int | str = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("Ignoring unused LoopedTFHarnessLM kwargs: %s", sorted(kwargs))

        dtype_str = str(dtype)
        if dtype_str not in _DTYPE_MAP:
            raise ValueError(f"dtype must be one of {sorted(_DTYPE_MAP)}, got {dtype!r}")
        halting_str = str(halting_mode)
        if halting_str not in _VALID_HALTING_MODES:
            raise ValueError(
                f"halting_mode must be one of {sorted(_VALID_HALTING_MODES)}, got {halting_mode!r}"
            )
        cache_str = str(kv_cache_mode)
        if cache_str not in _VALID_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {sorted(_VALID_CACHE_MODES)}, got {kv_cache_mode!r}"
            )
        probe_str = str(halting_probe)
        if probe_str not in _VALID_HALTING_PROBES:
            raise ValueError(
                f"halting_probe must be one of {sorted(_VALID_HALTING_PROBES)}, got {halting_probe!r}"
            )

        if any(
            isinstance(v, bool)
            for v in (num_steps, tau, r_min, r_max, batch_size, max_gen_toks, seed)
        ):
            raise ValueError("Numeric LoopedTFHarnessLM arguments must not be booleans")
        self._dtype_name = dtype_str
        self._dtype = _DTYPE_MAP[dtype_str]
        self.halting_mode = halting_str
        self.halting_probe = probe_str
        self.tau = float(tau)
        self.r_min = int(r_min)
        self.r_max = int(r_max)
        self.kv_cache_mode = cache_str
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        self._seed = int(seed)

        if not math.isfinite(self.tau) or self.tau < 0.0:
            raise ValueError(f"tau must be a finite number >= 0.0, got {self.tau}")
        if self.r_min < 1 or self.r_max < self.r_min:
            raise ValueError(f"Invalid depth bounds: r_min={self.r_min}, r_max={self.r_max}")
        if self._batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self._batch_size}")
        if self._max_gen_toks < 1:
            raise ValueError(f"max_gen_toks must be >= 1, got {self._max_gen_toks}")

        if device is not None:
            resolved_device = torch.device(device)
        else:
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = resolved_device

        self.pretrained = str(pretrained)
        self.model = PreludeCoreCodaLM.from_pretrained(
            self.pretrained,
            device=self._device,
            dtype=self._dtype,
        )
        self.model.eval()
        # Pre-warm RoPE tables on device so inference_mode() never reallocates buffers.
        self.model.rope._build_cache(self.model.config.max_seq_len, device=self._device)

        if num_steps is None or str(num_steps).lower() == "none":
            self.num_steps = int(self.model.config.default_r)
        else:
            self.num_steps = int(num_steps)
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")

        self._tokenizer = _EvalTokenizer(str(tokenizer), self.model.config.vocab_size)
        self._total_tokens = 0
        self._total_depth_steps = 0.0
        self._total_executed_steps = 0.0
        self._total_batch_executed_steps = 0.0
        self._elapsed_s = 0.0

    @property
    def eot_token_id(self) -> int:
        return self._tokenizer.eot_token_id

    @property
    def max_length(self) -> int:
        return int(self.model.config.max_seq_len)

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer.encoding_name

    def reset_eval_stats(self) -> None:
        self._total_tokens = 0
        self._total_depth_steps = 0.0
        self._total_executed_steps = 0.0
        self._total_batch_executed_steps = 0.0
        self._elapsed_s = 0.0

    def get_eval_stats(self) -> dict[str, Any]:
        mean_depth = (
            self._total_depth_steps / float(self._total_tokens) if self._total_tokens > 0 else 0.0
        )
        mean_executed = (
            self._total_executed_steps / float(self._total_tokens) if self._total_tokens > 0 else 0.0
        )
        tok_per_s = (
            float(self._total_tokens) / self._elapsed_s if self._elapsed_s > 0.0 else 0.0
        )
        return {
            "halting_mode": self.halting_mode,
            "halting_probe": self.halting_probe if self.halting_mode == "cdb" else None,
            "num_steps": self.num_steps if self.halting_mode == "fixed" else None,
            "tau": self.tau if self.halting_mode == "cdb" else None,
            "r_max": self.r_max if self.halting_mode == "cdb" else None,
            "kv_cache_mode": self.kv_cache_mode,
            "mean_depth": float(mean_depth),
            "mean_exit_depth": float(mean_depth),
            "mean_executed_steps": float(mean_executed),
            "total_executed_steps": float(self._total_executed_steps),
            "total_batch_executed_steps": float(self._total_batch_executed_steps),
            "total_tokens": int(self._total_tokens),
            "elapsed_s": float(self._elapsed_s),
            "tok_per_s": float(tok_per_s),
        }

    def _record_stats(
        self,
        tokens: int,
        depth_steps: float,
        elapsed_s: float,
        *,
        executed_steps: float | None = None,
        batch_executed_steps: float | None = None,
    ) -> None:
        self._total_tokens += int(tokens)
        self._total_depth_steps += float(depth_steps)
        exec_val = float(depth_steps) if executed_steps is None else float(executed_steps)
        self._total_executed_steps += exec_val
        self._total_batch_executed_steps += (
            exec_val if batch_executed_steps is None else float(batch_executed_steps)
        )
        self._elapsed_s += max(0.0, float(elapsed_s))

    def _make_item_generator(self, token_ids: list[int], position: int = 0) -> torch.Generator:
        seed = _stable_item_seed(self._seed, token_ids, position=position)
        return torch.Generator(device=self._device).manual_seed(seed)

    def _init_states_batch(
        self,
        e: Tensor,
        token_seqs: list[list[int]],
        *,
        positions: list[int] | None = None,
    ) -> Tensor:
        """Build batch-independent `s_0` with per-item RNG seeded from token content."""
        _, _, d_model = e.shape
        rms = (
            e.detach()
            .float()
            .pow(2)
            .mean(dim=-1, keepdim=True)
            .sqrt()
            .clamp(min=1.0e-6)
            .to(dtype=e.dtype)
        )
        noise = torch.zeros_like(e)
        for row, seq in enumerate(token_seqs):
            t_len = min(len(seq), e.shape[1])
            if t_len == 0:
                continue
            pos = 0 if positions is None else positions[row]
            gen = self._make_item_generator(seq, position=pos)
            noise[row, :t_len, :] = torch.randn(
                (t_len, d_model), generator=gen, device=e.device, dtype=e.dtype
            )
        return noise * (rms * self.model.config.init_state_scale)

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Encode `(context, continuation)` with standard BPE trailing-whitespace handling."""
        if context == "":
            return [self.eot_token_id], self._tokenizer.encode(continuation)

        # Shift trailing whitespace from context onto continuation for clean BPE boundary matching.
        n_spaces = len(context) - len(context.rstrip(" "))
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self._tokenizer.encode(context + continuation)
        ctx_enc = self._tokenizer.encode(context)
        if not ctx_enc:
            return [self.eot_token_id], whole_enc

        cont_len = len(whole_enc) - len(ctx_enc)
        if cont_len <= 0:
            return ctx_enc, self._tokenizer.encode(continuation)
        return ctx_enc, whole_enc[-cont_len:]

    def _forward_cdb_sequence(
        self,
        input_ids: Tensor,
        lengths: list[int],
        token_seqs: list[list[int]],
    ) -> tuple[Tensor, int, float, float, float]:
        """Run per-token zero-param KL adaptive halting over a padded batch `[B, T]`.

        Returns `(logits, n_valid_tokens, total_exit_depth, total_valid_executed_steps, total_batch_executed_steps)`.
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        e = self.model.run_prelude(input_ids)
        s = self._init_states_batch(e, token_seqs)
        loop_state = self.model.init_loop_state(e)

        len_t = torch.tensor(lengths, device=device, dtype=torch.long)
        pos_1d = torch.arange(seq_len, device=device, dtype=torch.long)
        pos_grid = pos_1d.unsqueeze(0)
        valid_mask = pos_grid < len_t.unsqueeze(1)  # [B, T]
        active = valid_mask.clone()
        exit_depths = torch.full((bsz, seq_len), self.r_max, device=device, dtype=torch.long)
        final_states = s.clone()
        prev_logits: Tensor | None = None
        steps_executed = 0

        # Use a per-batch RecycledFinalStateCache so once earlier tokens halt, their Core K/V
        # remain frozen at their exact exit depth (matching `_prefill_cdb_prefix` / CDB).
        kv_cache = create_kv_cache(
            config=self.model.config,
            batch_size=bsz,
            max_seq_len=max(1, seq_len),
            device=device,
            dtype=e.dtype,
            mode="recycled",
        )
        all_slots = torch.arange(bsz, device=device, dtype=torch.long)

        for step_idx in range(self.r_max):
            depth = step_idx + 1
            steps_executed = depth
            if bool((active == valid_mask).all().item()):
                s_next, ls_next = self.model.core_step_stateful(
                    s,
                    e,
                    loop_state=loop_state,
                    step_idx=step_idx,
                    position_ids=pos_1d,
                    kv_cache=kv_cache,
                    cache_slot_indices=all_slots,
                )
                active_3d = active.unsqueeze(-1)
                s = torch.where(active_3d, s_next, final_states)
                if loop_state is not None and ls_next is not None:
                    loop_state = torch.where(active_3d, ls_next, loop_state)
            else:
                s = s.clone()
                if loop_state is not None:
                    loop_state = loop_state.clone()
                for row in range(bsz):
                    if not bool(active[row].any().item()):
                        continue
                    act_idx = torch.nonzero(active[row], as_tuple=False).squeeze(-1)
                    slot_t = torch.tensor([row], device=device, dtype=torch.long)
                    ls_act = (
                        loop_state[row : row + 1, act_idx, :]
                        if loop_state is not None
                        else None
                    )
                    s_act, ls_next_row = self.model.core_step_stateful(
                        s[row : row + 1, act_idx, :],
                        e[row : row + 1, act_idx, :],
                        loop_state=ls_act,
                        step_idx=step_idx,
                        position_ids=act_idx,
                        kv_cache=kv_cache,
                        cache_slot_indices=slot_t,
                    )
                    s[row : row + 1, act_idx, :] = s_act
                    if loop_state is not None and ls_next_row is not None:
                        loop_state[row : row + 1, act_idx, :] = ls_next_row
            curr_logits = (
                self.model.run_logit_lens(s)
                if self.halting_probe == "logit_lens"
                else self.model.run_coda(s)
            )

            if prev_logits is not None:
                kl = compute_step_kl(curr_logits, prev_logits)
                if depth >= self.r_min:
                    newly_halted = active & (kl < self.tau)
                    if newly_halted.any():
                        final_states[newly_halted] = s[newly_halted]
                        exit_depths[newly_halted] = depth
                        active = active & ~newly_halted

            prev_logits = curr_logits
            if not active.any():
                break

        if active.any():
            final_states[active] = s[active]
            exit_depths[active] = self.r_max

        logits = self.model.run_coda(final_states)
        n_valid = int(valid_mask.sum().item())
        total_depth = float(exit_depths[valid_mask].sum().item())
        total_exec_valid = float(n_valid * steps_executed)
        total_exec_batch = float(bsz * seq_len * steps_executed)
        return logits, n_valid, total_depth, total_exec_valid, total_exec_batch

    @torch.inference_mode()
    def _score_token_pairs(
        self,
        pairs: list[tuple[list[int], list[int]]],
    ) -> list[tuple[float, bool]]:
        """Score a list of `(context_ids, continuation_ids)` pairs in length-sorted batches."""
        self.model.eval()
        results: list[tuple[float, bool]] = [(0.0, True)] * len(pairs)
        prepared: list[tuple[int, list[int], list[int]]] = []

        for idx, (ctx_ids, cont_ids) in enumerate(pairs):
            if not cont_ids:
                results[idx] = (0.0, True)
                continue
            eff_ctx = ctx_ids if ctx_ids else [self.eot_token_id]
            full = eff_ctx + cont_ids
            if len(full) > self.max_length + 1:
                full = full[-(self.max_length + 1) :]
            inp = full[:-1]
            cont_len = min(len(cont_ids), len(inp))
            targets = full[-cont_len:]
            prepared.append((idx, inp, targets))

        if not prepared:
            return results

        # Sort by descending input length to minimize padding overhead.
        prepared.sort(key=lambda item: len(item[1]), reverse=True)

        for start in range(0, len(prepared), self._batch_size):
            chunk = prepared[start : start + self._batch_size]
            lengths = [len(item[1]) for item in chunk]
            max_len = lengths[0]
            bsz = len(chunk)

            input_ids = torch.full(
                (bsz, max_len),
                fill_value=self.eot_token_id,
                dtype=torch.long,
                device=self._device,
            )
            for row, (_, inp, _) in enumerate(chunk):
                input_ids[row, : len(inp)] = torch.tensor(inp, dtype=torch.long, device=self._device)

            chunk_seqs = [item[1] for item in chunk]
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            t0 = time.perf_counter()

            if self.halting_mode == "fixed":
                e = self.model.run_prelude(input_ids)
                s0 = self._init_states_batch(e, chunk_seqs)
                out = self.model(input_ids, num_steps=self.num_steps, init_state=s0)
                logits = out.logits
                batch_tokens = sum(lengths)
                batch_depth_steps = float(batch_tokens * self.num_steps)
                batch_exec_valid = batch_depth_steps
                batch_exec_all = float(bsz * max_len * self.num_steps)
            else:
                (
                    logits,
                    batch_tokens,
                    batch_depth_steps,
                    batch_exec_valid,
                    batch_exec_all,
                ) = self._forward_cdb_sequence(
                    input_ids=input_ids,
                    lengths=lengths,
                    token_seqs=chunk_seqs,
                )

            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            elapsed = time.perf_counter() - t0
            self._record_stats(
                batch_tokens,
                batch_depth_steps,
                elapsed,
                executed_steps=batch_exec_valid,
                batch_executed_steps=batch_exec_all,
            )

            for row, (orig_idx, inp, targets) in enumerate(chunk):
                seq_len = len(inp)
                cont_len = len(targets)
                cont_logits = logits[row, seq_len - cont_len : seq_len, :]
                log_probs = F.log_softmax(cont_logits.float(), dim=-1)
                target_t = torch.tensor(targets, dtype=torch.long, device=self._device)
                target_lp = log_probs.gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
                lp = float(target_lp.sum().item())
                is_greedy = bool((cont_logits.argmax(dim=-1) == target_t).all().item())
                results[orig_idx] = (lp, is_greedy)

        return results

    @torch.inference_mode()
    def loglikelihood(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[tuple[float, bool]]:
        del disable_tqdm
        self.model.eval()
        if not requests:
            return []

        pairs = [self._encode_pair(str(req.args[0]), str(req.args[1])) for req in requests]
        outputs = self._score_token_pairs(pairs)

        for req, out in zip(requests, outputs):
            self.cache_hook.add_partial("loglikelihood", req.args, out)
        return outputs

    @torch.inference_mode()
    def loglikelihood_rolling(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[float]:
        del disable_tqdm
        self.model.eval()
        if not requests:
            return []

        all_pairs: list[tuple[list[int], list[int]]] = []
        req_slices: list[tuple[int, int]] = []

        for req in requests:
            text = str(req.args[0])
            token_list = self._tokenizer.encode(text)
            if not token_list:
                req_slices.append((len(all_pairs), len(all_pairs)))
                continue
            start_idx = len(all_pairs)
            for window in get_rolling_token_windows(
                token_list=token_list,
                prefix_token=self.eot_token_id,
                max_seq_len=self.max_length,
                context_len=1,
            ):
                ctx_ids, cont_ids = make_disjoint_window(window)
                all_pairs.append((ctx_ids, cont_ids))
            req_slices.append((start_idx, len(all_pairs)))

        window_scores = self._score_token_pairs(all_pairs)
        results: list[float] = []
        for req, (s_idx, e_idx) in zip(requests, req_slices):
            total_lp = sum(score[0] for score in window_scores[s_idx:e_idx])
            val = float(total_lp)
            results.append(val)
            self.cache_hook.add_partial("loglikelihood_rolling", req.args, val)
        return results

    def _prefill_cdb_prefix(
        self,
        prompt_prefix: list[int],
        slot: int,
        kv_cache: Any,
    ) -> tuple[int, float, float]:
        """Prefill `prompt[:-1]` into `kv_cache` slot using adaptive per-token halting.

        Returns `(prefix_len, total_exit_depth, total_executed_steps)`.
        """
        prefix_len = len(prompt_prefix)
        device = self._device
        inp_t = torch.tensor([prompt_prefix], dtype=torch.long, device=device)
        pos_1d = torch.arange(prefix_len, dtype=torch.long, device=device)
        slot_t = torch.tensor([slot], dtype=torch.long, device=device)

        e = self.model.run_prelude(
            inp_t,
            position_ids=pos_1d,
            kv_cache=kv_cache,
            cache_slot_indices=slot_t,
        )
        s = self._init_states_batch(e, [prompt_prefix])
        loop_state = self.model.init_loop_state(e)

        active = torch.ones((prefix_len,), dtype=torch.bool, device=device)
        exit_depths = torch.full((prefix_len,), self.r_max, dtype=torch.long, device=device)
        final_states = s.clone()
        prev_logits: Tensor | None = None
        total_exec = 0
        cache_needs_commit = bool(getattr(kv_cache, "needs_commit", False))

        for step_idx in range(self.r_max):
            depth = step_idx + 1
            act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            n_act = int(act_idx.shape[0])
            if n_act == 0:
                break
            total_exec += n_act
            all_act = n_act == prefix_len

            if all_act:
                s_act, loop_state = self.model.core_step_stateful(
                    s,
                    e,
                    loop_state=loop_state,
                    step_idx=step_idx,
                    position_ids=pos_1d,
                    kv_cache=kv_cache,
                    cache_slot_indices=slot_t,
                )
                s = s_act
            else:
                act_pos = pos_1d[act_idx]
                ls_act = loop_state[:, act_idx, :] if loop_state is not None else None
                s_act, ls_next = self.model.core_step_stateful(
                    s[:, act_idx, :],
                    e[:, act_idx, :],
                    loop_state=ls_act,
                    step_idx=step_idx,
                    position_ids=act_pos,
                    kv_cache=kv_cache,
                    cache_slot_indices=slot_t,
                )
                s = s.clone()
                s[:, act_idx, :] = s_act
                if loop_state is not None and ls_next is not None:
                    loop_state = loop_state.clone()
                    loop_state[:, act_idx, :] = ls_next

            curr_logits = (
                self.model.run_logit_lens(s)
                if self.halting_probe == "logit_lens"
                else self.model.run_coda(s, position_ids=pos_1d)
            )
            if depth == self.r_max:
                newly_halted_local = torch.ones((n_act,), dtype=torch.bool, device=device)
            elif prev_logits is not None and depth >= self.r_min:
                kl_act = compute_step_kl(curr_logits[:, act_idx, :], prev_logits[:, act_idx, :])[0]
                newly_halted_local = kl_act < self.tau
            else:
                newly_halted_local = None

            if newly_halted_local is not None and newly_halted_local.any():
                local_idx = torch.nonzero(newly_halted_local, as_tuple=False).squeeze(-1)
                halted_pos = act_idx[local_idx]
                final_states[:, halted_pos, :] = s[:, halted_pos, :]
                exit_depths[halted_pos] = depth
                if cache_needs_commit:
                    scr_arg = None if int(local_idx.shape[0]) == n_act else local_idx
                    kv_cache.commit_exit(
                        slot_indices=slot_t,
                        position_ids=halted_pos,
                        layers="core",
                        scratch_indices=scr_arg,
                    )
                active[halted_pos] = False

            prev_logits = curr_logits
            if not active.any():
                break

        self.model.run_coda(
            final_states,
            position_ids=pos_1d,
            kv_cache=kv_cache,
            cache_slot_indices=slot_t,
        )
        if cache_needs_commit:
            kv_cache.commit_exit(slot_indices=slot_t, position_ids=pos_1d, layers="coda")
        return prefix_len, float(exit_depths.sum().item()), float(total_exec)

    def _generate_chunk_fixed(
        self,
        prompts: list[list[int]],
        stop_lists: list[list[str]],
        max_new_list: list[int],
        sample_cfg: list[tuple[bool, float, float]],
        chunk_offset: int,
    ) -> list[str]:
        del chunk_offset
        bsz = len(prompts)
        cache = create_kv_cache(
            config=self.model.config,
            batch_size=bsz,
            max_seq_len=self.max_length,
            device=self._device,
            dtype=self._dtype,
            mode=self.kv_cache_mode,
        )

        gen_ids: list[list[int]] = [[] for _ in range(bsz)]
        finished: list[bool] = [False] * bsz
        cur_pos: list[int] = [len(p) for p in prompts]
        last_tok: list[int] = [0] * bsz
        outputs: list[str] = [""] * bsz

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        t0 = time.perf_counter()
        total_toks = 0
        total_depth_steps = 0.0

        # Prefill each prompt into its dedicated cache slot.
        for slot, prompt in enumerate(prompts):
            p_len = len(prompt)
            p_t = torch.tensor([prompt], dtype=torch.long, device=self._device)
            pos_1d = torch.arange(p_len, dtype=torch.long, device=self._device)
            slot_t = torch.tensor([slot], dtype=torch.long, device=self._device)

            e_pre = self.model.run_prelude(
                p_t,
                position_ids=pos_1d,
                kv_cache=cache,
                cache_slot_indices=slot_t,
            )
            s_pre = self._init_states_batch(e_pre, [prompt])
            mem_pre = self.model.init_loop_state(e_pre)
            for step_idx in range(self.num_steps):
                s_pre, mem_pre = self.model.core_step_stateful(
                    s_pre,
                    e_pre,
                    loop_state=mem_pre,
                    step_idx=step_idx,
                    position_ids=pos_1d,
                    kv_cache=cache,
                    cache_slot_indices=slot_t,
                )
            logits_pre = self.model.run_coda(
                s_pre,
                position_ids=pos_1d,
                kv_cache=cache,
                cache_slot_indices=slot_t,
            )
            cache.commit_exit(slot_indices=slot_t, position_ids=pos_1d)
            total_toks += p_len
            total_depth_steps += float(p_len * self.num_steps)

            do_sample, temp, top_p = sample_cfg[slot]
            sample_gen = (
                self._make_item_generator(prompt, position=p_len + 1_000_000)
                if do_sample and temp >= 1.0e-6 and top_p > 0.0
                else None
            )
            next_tok = int(
                _sample_next_tokens(
                    logits_pre[:, -1, :], do_sample, temp, top_p, generator=sample_gen
                ).item()
            )
            if next_tok == self.eot_token_id:
                finished[slot] = True
                outputs[slot] = ""
                continue

            gen_ids[slot].append(next_tok)
            last_tok[slot] = next_tok
            decoded = self._tokenizer.decode(gen_ids[slot])
            truncated, hit_stop = _truncate_at_stop(decoded, stop_lists[slot])
            outputs[slot] = truncated
            if (
                hit_stop
                or len(gen_ids[slot]) >= max_new_list[slot]
                or cur_pos[slot] >= self.max_length
            ):
                finished[slot] = True

        # Batched autoregressive decode across still-active slots.
        while True:
            active_slots = [i for i in range(bsz) if not finished[i]]
            if not active_slots:
                break

            tok_t = torch.tensor(
                [[last_tok[i]] for i in active_slots], dtype=torch.long, device=self._device
            )
            pos_2d = torch.tensor(
                [[cur_pos[i]] for i in active_slots], dtype=torch.long, device=self._device
            )
            slots_t = torch.tensor(active_slots, dtype=torch.long, device=self._device)

            e_step = self.model.run_prelude(
                tok_t,
                position_ids=pos_2d,
                kv_cache=cache,
                cache_slot_indices=slots_t,
            )
            # Re-seed using full slot token history so decode is invariant to batch neighbors.
            rms_step = (
                e_step.detach()
                .float()
                .pow(2)
                .mean(dim=-1, keepdim=True)
                .sqrt()
                .clamp(min=1.0e-6)
                .to(dtype=e_step.dtype)
            )
            noise_step = torch.empty_like(e_step)
            for row, slot in enumerate(active_slots):
                hist = prompts[slot] + gen_ids[slot]
                row_gen = self._make_item_generator(hist, position=cur_pos[slot])
                noise_step[row] = torch.randn(
                    (1, e_step.shape[-1]),
                    generator=row_gen,
                    device=self._device,
                    dtype=e_step.dtype,
                )
            s_step = noise_step * (rms_step * self.model.config.init_state_scale)
            mem_step = self.model.init_loop_state(e_step)
            for step_idx in range(self.num_steps):
                s_step, mem_step = self.model.core_step_stateful(
                    s_step,
                    e_step,
                    loop_state=mem_step,
                    step_idx=step_idx,
                    position_ids=pos_2d,
                    kv_cache=cache,
                    cache_slot_indices=slots_t,
                )
            step_logits = self.model.run_coda(
                s_step,
                position_ids=pos_2d,
                kv_cache=cache,
                cache_slot_indices=slots_t,
            ).squeeze(1)
            cache.commit_exit(slot_indices=slots_t, position_ids=pos_2d)
            n_act = len(active_slots)
            total_toks += n_act
            total_depth_steps += float(n_act * self.num_steps)

            for row, slot in enumerate(active_slots):
                cur_pos[slot] += 1
                do_sample, temp, top_p = sample_cfg[slot]
                sample_gen = (
                    self._make_item_generator(
                        prompts[slot] + gen_ids[slot], position=cur_pos[slot] + 1_000_000
                    )
                    if do_sample and temp >= 1.0e-6 and top_p > 0.0
                    else None
                )
                next_tok = int(
                    _sample_next_tokens(
                        step_logits[row : row + 1], do_sample, temp, top_p, generator=sample_gen
                    ).item()
                )
                if next_tok == self.eot_token_id:
                    finished[slot] = True
                    continue

                gen_ids[slot].append(next_tok)
                last_tok[slot] = next_tok
                decoded = self._tokenizer.decode(gen_ids[slot])
                truncated, hit_stop = _truncate_at_stop(decoded, stop_lists[slot])
                outputs[slot] = truncated
                if (
                    hit_stop
                    or len(gen_ids[slot]) >= max_new_list[slot]
                    or cur_pos[slot] >= self.max_length
                ):
                    finished[slot] = True

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elapsed = time.perf_counter() - t0
        self._record_stats(total_toks, total_depth_steps, elapsed)
        return outputs

    def _generate_chunk_cdb(
        self,
        prompts: list[list[int]],
        stop_lists: list[list[str]],
        max_new_list: list[int],
        sample_cfg: list[tuple[bool, float, float]],
        chunk_offset: int,
    ) -> list[str]:
        del chunk_offset
        bsz = len(prompts)
        cache = create_kv_cache(
            config=self.model.config,
            batch_size=bsz,
            max_seq_len=self.max_length,
            device=self._device,
            dtype=self._dtype,
            mode=self.kv_cache_mode,
        )
        batcher = ContinuousDepthBatcher(
            model=self.model,
            max_active_slots=bsz,
            min_stage_batch=min(self.model.config.cdb_min_batch, bsz),
            tau=self.tau,
            r_min=self.r_min,
            r_max=self.r_max,
            kv_cache_mode=self.kv_cache_mode,
            halting_probe=self.halting_probe,
            use_kv_cache=True,
            max_seq_len=self.max_length,
        )

        gen_ids: list[list[int]] = [[] for _ in range(bsz)]
        finished: list[bool] = [False] * bsz
        cur_pos: list[int] = [len(p) - 1 for p in prompts]
        cur_tok: list[int] = [p[-1] for p in prompts]
        outputs: list[str] = [""] * bsz

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        t0 = time.perf_counter()
        total_toks = 0
        total_depth_steps = 0.0
        total_exec_steps = 0.0

        # Prefill prompt[:-1] so the final prompt token is scheduled through CDB with full context.
        for slot, prompt in enumerate(prompts):
            if len(prompt) > 1:
                p_toks, p_depth, p_exec = self._prefill_cdb_prefix(
                    prompt_prefix=prompt[:-1],
                    slot=slot,
                    kv_cache=cache,
                )
                total_toks += p_toks
                total_depth_steps += p_depth
                total_exec_steps += p_exec

        while True:
            active_slots = [i for i in range(bsz) if not finished[i]]
            if not active_slots:
                break

            step_reqs: list[CDBRequest] = []
            for j, slot in enumerate(active_slots):
                hist = prompts[slot] + gen_ids[slot]
                # Seed per-item generator so ContinuousDepthBatcher scales s_0 from post-Prelude e RMS.
                row_gen = self._make_item_generator(hist, position=cur_pos[slot])
                step_reqs.append(
                    CDBRequest(
                        request_id=j,
                        token_id=cur_tok[slot],
                        position=cur_pos[slot],
                        cache_slot=slot,
                        init_generator=row_gen,
                    )
                )
            cdb_res = batcher.run(step_reqs, sync_cuda=False, kv_cache=cache)
            total_toks += len(active_slots)
            total_depth_steps += float(cdb_res.exit_depths.sum().item())
            total_exec_steps += float(cdb_res.total_core_token_steps)

            for j, slot in enumerate(active_slots):
                do_sample, temp, top_p = sample_cfg[slot]
                sample_gen = (
                    self._make_item_generator(
                        prompts[slot] + gen_ids[slot], position=cur_pos[slot] + 1_000_000
                    )
                    if do_sample and temp >= 1.0e-6 and top_p > 0.0
                    else None
                )
                next_tok = int(
                    _sample_next_tokens(
                        cdb_res.logits[j : j + 1], do_sample, temp, top_p, generator=sample_gen
                    ).item()
                )
                if next_tok == self.eot_token_id:
                    finished[slot] = True
                    continue

                gen_ids[slot].append(next_tok)
                cur_tok[slot] = next_tok
                cur_pos[slot] += 1
                decoded = self._tokenizer.decode(gen_ids[slot])
                truncated, hit_stop = _truncate_at_stop(decoded, stop_lists[slot])
                outputs[slot] = truncated
                if (
                    hit_stop
                    or len(gen_ids[slot]) >= max_new_list[slot]
                    or cur_pos[slot] >= self.max_length
                ):
                    finished[slot] = True

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elapsed = time.perf_counter() - t0
        self._record_stats(
            total_toks,
            total_depth_steps,
            elapsed,
            executed_steps=total_exec_steps,
            batch_executed_steps=total_exec_steps,
        )
        return outputs

    @torch.inference_mode()
    def generate_until(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[str]:
        del disable_tqdm
        self.model.eval()
        if not requests:
            return []

        all_outputs: list[str] = []
        for start in range(0, len(requests), self._batch_size):
            chunk = requests[start : start + self._batch_size]
            prompts: list[list[int]] = []
            stop_lists: list[list[str]] = []
            max_new_list: list[int] = []
            sample_cfg: list[tuple[bool, float, float]] = []

            for req in chunk:
                context = str(req.args[0])
                gen_kwargs = dict(req.args[1]) if len(req.args) > 1 and req.args[1] else {}
                stops = _parse_until(gen_kwargs.get("until"))
                raw_max_new = gen_kwargs.get("max_gen_toks")
                if isinstance(raw_max_new, bool):
                    raise ValueError(f"max_gen_toks must be an integer, got {raw_max_new!r}")
                max_new = int(self._max_gen_toks if raw_max_new is None else raw_max_new)
                max_new = max(1, min(max_new, self.max_length))
                raw_do_sample = gen_kwargs.get("do_sample")
                do_sample = False if raw_do_sample is None else bool(raw_do_sample)
                raw_temp = gen_kwargs.get("temperature")
                if isinstance(raw_temp, bool):
                    raise ValueError(f"temperature must be a finite number >= 0.0, got {raw_temp!r}")
                temperature = float(
                    (0.0 if not do_sample else 1.0) if raw_temp is None else raw_temp
                )
                raw_top_p = gen_kwargs.get("top_p")
                if isinstance(raw_top_p, bool):
                    raise ValueError(
                        f"top_p must be a finite number in [0.0, 1.0], got {raw_top_p!r}"
                    )
                top_p = float(1.0 if raw_top_p is None else raw_top_p)
                if not math.isfinite(temperature) or temperature < 0.0:
                    raise ValueError(
                        f"temperature must be a finite number >= 0.0, got {temperature!r}"
                    )
                if not math.isfinite(top_p) or not (0.0 <= top_p <= 1.0):
                    raise ValueError(
                        f"top_p must be a finite number in [0.0, 1.0], got {top_p!r}"
                    )
                if temperature > 0.0 and raw_do_sample is None:
                    do_sample = True

                prompt_ids = self._tokenizer.encode(context)
                if not prompt_ids:
                    prompt_ids = [self.eot_token_id]
                if self.max_length <= 1:
                    prompt_ids = prompt_ids[-1:]
                elif len(prompt_ids) >= self.max_length:
                    prompt_ids = prompt_ids[-(self.max_length - 1) :]

                prompts.append(prompt_ids)
                stop_lists.append(stops)
                max_new_list.append(max_new)
                sample_cfg.append((do_sample, temperature, top_p))

            if self.halting_mode == "fixed":
                chunk_out = self._generate_chunk_fixed(
                    prompts, stop_lists, max_new_list, sample_cfg, chunk_offset=start
                )
            else:
                chunk_out = self._generate_chunk_cdb(
                    prompts, stop_lists, max_new_list, sample_cfg, chunk_offset=start
                )

            for req, text in zip(chunk, chunk_out):
                self.cache_hook.add_partial("generate_until", req.args, text)
            all_outputs.extend(chunk_out)

        return all_outputs
