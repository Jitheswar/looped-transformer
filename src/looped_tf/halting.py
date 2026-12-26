"""Zero-parameter KL divergence halting and Continuous Depth Batching (CDB) scheduler."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from .kv_cache import BaseLoopedKVCache, ExactDepthCache, create_kv_cache
from .model import PreludeCoreCodaLM


def compute_step_kl(logits_curr: Tensor, logits_prev: Tensor) -> Tensor:
    """Zero-parameter KL divergence ``KL(p_k || p_{k-1})`` computed in float32.

    Args:
        logits_curr: Current step logits ``[..., vocab_size]``.
        logits_prev: Previous step logits ``[..., vocab_size]``.

    Returns:
        Non-negative tensor of shape ``[...]``.
    """
    log_p = F.log_softmax(logits_curr.float(), dim=-1)
    log_q = F.log_softmax(logits_prev.float(), dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)


@dataclass
class AdaptiveHaltingOutput:
    """Output container for batched adaptive-halting inference."""

    logits: Tensor
    exit_steps: Tensor
    kl_history: list[Tensor] = field(default_factory=list)
    state_deltas: list[Tensor] = field(default_factory=list)


def adaptive_halting_step(
    model: PreludeCoreCodaLM,
    input_ids: Tensor,
    tau: float = 5.0e-4,
    r_min: int = 1,
    r_max: int = 64,
    position_ids: Tensor | None = None,
    kv_cache: BaseLoopedKVCache | None = None,
    init_state: Tensor | None = None,
    use_logit_lens: bool = False,
    generator: torch.Generator | None = None,
) -> AdaptiveHaltingOutput:
    """Run adaptive-depth recurrence halting each sequence when ``KL(p_k || p_{k-1}) < tau``.

    Caps loop depth at `r_max` and commits exited KV slots when `kv_cache` is provided.
    """
    if (
        isinstance(r_min, bool)
        or not isinstance(r_min, int)
        or isinstance(r_max, bool)
        or not isinstance(r_max, int)
        or r_min < 1
        or r_max < r_min
    ):
        raise ValueError(f"Invalid bounds r_min={r_min}, r_max={r_max}")
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"tau must be a finite number >= 0.0, got {tau!r}")

    bsz, seq_len = input_ids.shape
    device = input_ids.device
    eff_pos = (
        position_ids
        if position_ids is not None
        else torch.arange(seq_len, device=device, dtype=torch.long)
    )
    all_slots = torch.arange(bsz, device=device, dtype=torch.long)
    cache_needs_commit = bool(kv_cache is not None and getattr(kv_cache, "needs_commit", True))

    def _slice_pos(pos: Tensor, idx: Tensor) -> Tensor:
        return pos[idx] if pos.ndim == 2 else pos

    e = model.run_prelude(
        input_ids,
        position_ids=eff_pos,
        kv_cache=kv_cache,
        cache_slot_indices=all_slots if kv_cache is not None else None,
    )
    s = (
        init_state
        if init_state is not None
        else model.init_recurrent_state(e, generator=generator)
    )

    active = torch.ones(bsz, device=device, dtype=torch.bool)
    exit_steps = torch.full((bsz,), r_max, device=device, dtype=torch.long)
    final_states = s.clone()
    final_logits: Tensor | None = None
    kl_history: list[Tensor] = []
    state_deltas: list[Tensor] = []

    prev_logits: Tensor | None = None
    loop_state = model.init_loop_state(e)
    for step_idx in range(r_max):
        depth = step_idx + 1
        active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        all_active = int(active_idx.shape[0]) == bsz

        if all_active:
            s_act = s
            e_act = e
            ls_act = loop_state
            pos_act = eff_pos
            slots_act = all_slots if kv_cache is not None else None
        else:
            s_act = s[active_idx]
            e_act = e[active_idx]
            ls_act = loop_state[active_idx] if loop_state is not None else None
            pos_act = _slice_pos(eff_pos, active_idx)
            slots_act = active_idx if kv_cache is not None else None

        s_next_act, ls_next_act = model.core_step_stateful(
            s_act,
            e_act,
            loop_state=ls_act,
            step_idx=step_idx,
            position_ids=pos_act,
            kv_cache=kv_cache,
            cache_slot_indices=slots_act,
        )
        delta_act = (s_next_act.float() - s_act.float()).norm(dim=-1).mean(dim=-1)
        if all_active:
            state_deltas.append(delta_act)
        else:
            delta_full = torch.zeros(bsz, device=device, dtype=delta_act.dtype)
            delta_full[active_idx] = delta_act
            state_deltas.append(delta_full)

        if use_logit_lens:
            logits_curr_act = model.run_logit_lens(s_next_act)
        else:
            logits_curr_act = model.run_coda(
                s_next_act,
                position_ids=pos_act,
                kv_cache=kv_cache,
                cache_slot_indices=slots_act,
            )
            if final_logits is None:
                final_logits = torch.empty_like(logits_curr_act)

        if prev_logits is not None:
            prev_act = prev_logits if all_active else prev_logits[active_idx]
            kl_all = compute_step_kl(logits_curr_act, prev_act)
            # Reduce across sequence length if seq_len > 1.
            kl_act = kl_all[:, -1] if seq_len > 1 else kl_all.squeeze(-1)
            if all_active:
                kl_history.append(kl_act)
            else:
                kl_full = torch.zeros(bsz, device=device, dtype=kl_act.dtype)
                kl_full[active_idx] = kl_act
                kl_history.append(kl_full)
            if depth >= r_min:
                newly_halted_local = kl_act < tau
                if newly_halted_local.any():
                    halted_idx = active_idx[newly_halted_local]
                    exit_steps[halted_idx] = depth
                    final_states[halted_idx] = s_next_act[newly_halted_local]
                    if not use_logit_lens:
                        assert final_logits is not None
                        final_logits[halted_idx] = logits_curr_act[newly_halted_local]
                    if cache_needs_commit and kv_cache is not None:
                        kv_cache.commit_exit(
                            slot_indices=halted_idx,
                            position_ids=_slice_pos(eff_pos, halted_idx),
                            layers="core" if use_logit_lens else "all",
                        )
                    active[halted_idx] = False

        if all_active:
            prev_logits = logits_curr_act
            s = s_next_act
            loop_state = ls_next_act
        else:
            assert prev_logits is not None
            prev_logits = prev_logits.clone()
            prev_logits[active_idx] = logits_curr_act
            s = s.clone()
            s[active_idx] = s_next_act
            if loop_state is not None and ls_next_act is not None:
                loop_state = loop_state.clone()
                loop_state[active_idx] = ls_next_act

        if not active.any():
            break

    if active.any():
        rem_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        final_states[rem_idx] = s[rem_idx]
        exit_steps[rem_idx] = r_max
        if not use_logit_lens:
            assert final_logits is not None and prev_logits is not None
            final_logits[rem_idx] = prev_logits[rem_idx]
        if cache_needs_commit and kv_cache is not None:
            kv_cache.commit_exit(
                slot_indices=rem_idx,
                position_ids=_slice_pos(eff_pos, rem_idx),
                layers="core" if use_logit_lens else "all",
            )

    if use_logit_lens:
        final_logits = model.run_coda(
            final_states,
            position_ids=eff_pos,
            kv_cache=kv_cache,
            cache_slot_indices=all_slots if kv_cache is not None else None,
        )
        if cache_needs_commit and kv_cache is not None:
            kv_cache.commit_exit(slot_indices=all_slots, position_ids=eff_pos, layers="coda")

    assert final_logits is not None
    return AdaptiveHaltingOutput(
        logits=final_logits,
        exit_steps=exit_steps,
        kl_history=kl_history,
        state_deltas=state_deltas,
    )


@dataclass
class CDBRequest:
    """Single-token work item scheduled by ContinuousDepthBatcher."""

    request_id: int
    token_id: int
    position: int = 0
    init_state: Tensor | None = None
    cache_slot: int | None = None
    init_generator: torch.Generator | None = None


@dataclass
class CDBResult:
    """Outputs and scheduling telemetry from a ContinuousDepthBatcher run."""

    logits: Tensor
    exit_depths: Tensor
    total_core_token_steps: int
    padded_core_slots: int
    prelude_batch_sizes: list[int]
    coda_batch_sizes: list[int]
    wall_time_sec: float


class ContinuousDepthBatcher:
    """Slot-refill Continuous Depth Batching (CDB) scheduler with zero padded Core waste.

    - Removes exited tokens from the active Core batch immediately on halting.
    - Buffers exited tokens until at least `K = min_stage_batch` accumulate (or draining),
      then executes one batched Coda forward.
    - Refills freed Core slots with a batched Prelude forward once `>= K` slots are free
      (or when draining / active batch is empty).
    """

    def __init__(
        self,
        model: PreludeCoreCodaLM,
        max_active_slots: int,
        min_stage_batch: int | None = None,
        tau: float | None = None,
        r_min: int | None = None,
        r_max: int | None = None,
        kv_cache_mode: str | None = None,
        halting_probe: str = "coda",
        use_kv_cache: bool = True,
        max_seq_len: int | None = None,
    ) -> None:
        cfg = model.config
        if isinstance(max_active_slots, bool) or not isinstance(max_active_slots, int) or max_active_slots < 1:
            raise ValueError(f"max_active_slots must be an integer >= 1, got {max_active_slots!r}")
        if halting_probe not in {"logit_lens", "coda"}:
            raise ValueError(
                f"halting_probe must be 'logit_lens' or 'coda', got {halting_probe!r}"
            )

        eff_min_stage = cfg.cdb_min_batch if min_stage_batch is None else min_stage_batch
        eff_tau = cfg.halting_tau if tau is None else tau
        eff_r_min = cfg.r_min if r_min is None else r_min
        eff_r_max = cfg.r_max if r_max is None else r_max
        eff_cache_mode = cfg.kv_cache_mode if kv_cache_mode is None else kv_cache_mode
        eff_max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len

        if isinstance(eff_min_stage, bool) or not isinstance(eff_min_stage, int) or eff_min_stage < 1:
            raise ValueError(f"min_stage_batch must be an integer >= 1, got {eff_min_stage!r}")
        if (
            isinstance(eff_tau, bool)
            or not isinstance(eff_tau, (int, float))
            or not math.isfinite(eff_tau)
            or eff_tau < 0.0
        ):
            raise ValueError(f"tau must be a finite number >= 0.0, got {eff_tau!r}")
        if (
            isinstance(eff_r_min, bool)
            or not isinstance(eff_r_min, int)
            or isinstance(eff_r_max, bool)
            or not isinstance(eff_r_max, int)
            or eff_r_min < 1
            or eff_r_max < eff_r_min
        ):
            raise ValueError(f"Invalid bounds r_min={eff_r_min!r}, r_max={eff_r_max!r}")
        if eff_cache_mode not in {"recycled", "copy_on_exit", "exact_depth"}:
            raise ValueError(
                f"kv_cache_mode must be one of ['copy_on_exit', 'exact_depth', 'recycled'], "
                f"got {eff_cache_mode!r}"
            )
        if isinstance(eff_max_seq_len, bool) or not isinstance(eff_max_seq_len, int) or eff_max_seq_len < 1:
            raise ValueError(f"max_seq_len must be an integer >= 1, got {eff_max_seq_len!r}")

        self.model = model
        self.max_active_slots = max_active_slots
        self.min_stage_batch = eff_min_stage
        self.tau = float(eff_tau)
        self.r_min = eff_r_min
        self.r_max = eff_r_max
        self.kv_cache_mode = eff_cache_mode
        self.halting_probe = halting_probe
        self.use_kv_cache = use_kv_cache
        self.max_seq_len = eff_max_seq_len

    def _make_cache(self, device: torch.device, dtype: torch.dtype) -> BaseLoopedKVCache | None:
        if not self.use_kv_cache:
            return None
        return create_kv_cache(
            config=self.model.config,
            batch_size=self.max_active_slots,
            max_seq_len=self.max_seq_len,
            device=device,
            dtype=dtype,
            mode=self.kv_cache_mode,
            max_scratch_len=1,
            num_steps=self.r_max,
        )

    def _probe_logits(
        self,
        s: Tensor,
        pos_2d: Tensor | None,
        cache: BaseLoopedKVCache | None,
        cache_slots: Tensor | None,
    ) -> Tensor:
        if self.halting_probe == "logit_lens":
            return self.model.run_logit_lens(s).squeeze(1)
        return self.model.run_coda(
            s,
            position_ids=pos_2d,
            kv_cache=cache,
            cache_slot_indices=cache_slots,
        ).squeeze(1)

    @torch.no_grad()
    def run(
        self,
        requests: list[CDBRequest],
        sync_cuda: bool = True,
        kv_cache: BaseLoopedKVCache | None = None,
        generator: torch.Generator | None = None,
    ) -> CDBResult:
        """Process all `requests` via slot-refill CDB and return ordered logits and telemetry.

        When `kv_cache` is provided, CDB runs against that persistent cache without recycling
        exited slots and commits Coda KV states for each request's dedicated `cache_slot`.
        """
        n_total = len(requests)
        if n_total == 0:
            raise ValueError("requests must be non-empty")

        first_param = next(self.model.parameters())
        device = first_param.device
        dtype = first_param.dtype
        vocab_size = self.model.config.vocab_size
        d_model = self.model.config.d_model
        external_cache = kv_cache is not None
        if external_cache:
            ext_cap = getattr(kv_cache, "max_batch_size", None)
            seen_ext_slots: set[int] = set()
            for req in requests:
                slot_val = req.cache_slot
                if slot_val is None or isinstance(slot_val, bool) or not isinstance(slot_val, int):
                    raise ValueError(
                        "external kv_cache requires an explicit integer cache_slot on every CDBRequest"
                    )
                if slot_val < 0 or (ext_cap is not None and slot_val >= ext_cap):
                    raise ValueError(
                        f"cache_slot {slot_val} out of bounds for external kv_cache capacity {ext_cap}"
                    )
                if slot_val in seen_ext_slots:
                    raise ValueError(
                        f"external kv_cache requires unique cache_slot values across requests; "
                        f"duplicate cache_slot={slot_val}"
                    )
                seen_ext_slots.add(slot_val)
        else:
            for req in requests:
                slot_val = req.cache_slot
                if slot_val is not None:
                    if (
                        isinstance(slot_val, bool)
                        or not isinstance(slot_val, int)
                        or slot_val < 0
                        or slot_val >= self.max_active_slots
                    ):
                        raise ValueError(
                            f"cache_slot {slot_val!r} must be an integer in [0, {self.max_active_slots})"
                        )
        cache = kv_cache if external_cache else self._make_cache(device=device, dtype=dtype)

        pending: deque[tuple[int, CDBRequest]] = deque(enumerate(requests))
        free_cache_slots: deque[int] = deque(range(self.max_active_slots))

        # Active dense Core tensors (always exact active count — ZERO padded slots).
        active_s: Tensor | None = None
        active_e: Tensor | None = None
        active_mem: Tensor | None = None
        active_pos: Tensor | None = None
        active_prev_log_p: Tensor | None = None
        active_cache_slots: Tensor | None = None

        # Mirrored CPU metadata to avoid per-step GPU syncs/allocations for depth, req_id, has_prev.
        active_depths: list[int] = []
        active_req_ids: list[int] = []
        active_pos_list: list[int] = []
        active_slots_list: list[int] = []
        has_prev_list: list[bool] = []

        # Exited token buffer waiting for batched Coda flush (used when halting_probe='logit_lens').
        exited_states: list[Tensor] = []
        exited_req_ids: list[int] = []
        exited_depths: list[int] = []
        exited_pos: list[int] = []
        exited_slots: list[int] = []

        reuse_coda_probe = self.halting_probe == "coda"
        use_kl = self.tau > 0.0
        cache_needs_commit = bool(cache is not None and getattr(cache, "needs_commit", True))
        is_exact_depth_cache = isinstance(cache, ExactDepthCache)
        has_step_emb = (
            self.model.step_emb is not None or getattr(self.model, "loop_cond", None) is not None
        )

        # Defer [1, V] output allocation when single-request Coda probe can return its logits directly.
        if n_total == 1 and reuse_coda_probe:
            out_logits: Tensor | None = None
            out_depths: Tensor | None = None
        else:
            out_logits = torch.empty((n_total, vocab_size), device=device, dtype=dtype)
            out_depths = torch.empty((n_total,), device=device, dtype=torch.long)

        prelude_batch_sizes: list[int] = []
        coda_batch_sizes: list[int] = []
        total_core_token_steps = 0
        padded_core_slots_in_loop = 0
        hint_dirty = True

        def _set_cache_hint(
            pos_t: Tensor | None,
            slots_t: Tensor | None,
            pos_list: list[int],
            slots_list: list[int],
        ) -> None:
            if cache is None or pos_t is None or slots_t is None:
                return
            b = len(pos_list)
            if b == 1:
                cache.set_step_hint(
                    position_ids=pos_t,
                    slot_indices=slots_t,
                    max_pos=pos_list[0] + 1,
                    pos_val=pos_list[0],
                    slot_val=slots_list[0],
                    is_uniform_end=True,
                    is_contiguous_slots=(slots_list[0] == 0),
                )
            else:
                p_min = min(pos_list)
                p_max = max(pos_list)
                is_contig = True
                for i, s in enumerate(slots_list):
                    if s != i:
                        is_contig = False
                        break
                cache.set_step_hint(
                    position_ids=pos_t,
                    slot_indices=slots_t,
                    max_pos=p_max + 1,
                    is_uniform_end=(p_min == p_max),
                    is_contiguous_slots=is_contig,
                )

        def _flush_coda(force: bool) -> None:
            nonlocal exited_states, exited_req_ids, exited_depths, exited_pos, exited_slots
            nonlocal hint_dirty
            if not exited_states:
                return
            if not force and len(exited_req_ids) < self.min_stage_batch:
                return
            assert out_logits is not None and out_depths is not None
            batch_s = torch.cat(exited_states, dim=0)  # [M, 1, D]
            if external_cache and cache is not None:
                batch_pos = torch.tensor(exited_pos, device=device, dtype=torch.long).unsqueeze(1)
                batch_slots = torch.tensor(exited_slots, device=device, dtype=torch.long)
                _set_cache_hint(batch_pos, batch_slots, exited_pos, exited_slots)
                hint_dirty = True
                logits_m = self.model.run_coda(
                    batch_s,
                    position_ids=batch_pos,
                    kv_cache=cache,
                    cache_slot_indices=batch_slots,
                ).squeeze(1)
                if cache_needs_commit:
                    cache.commit_exit(
                        slot_indices=batch_slots,
                        position_ids=batch_pos,
                        layers="coda",
                    )
            else:
                batch_pos = torch.tensor(exited_pos, device=device, dtype=torch.long).unsqueeze(1)
                # Coda runs batched WITHOUT overwriting active KV cache slots.
                logits_m = self.model.run_coda(batch_s, position_ids=batch_pos).squeeze(1)
            idx_t = torch.tensor(exited_req_ids, device=device, dtype=torch.long)
            out_logits[idx_t] = logits_m
            out_depths[idx_t] = torch.tensor(exited_depths, device=device, dtype=torch.long)
            coda_batch_sizes.append(int(batch_s.shape[0]))
            exited_states = []
            exited_req_ids = []
            exited_depths = []
            exited_pos = []
            exited_slots = []

        def _refill_prelude() -> None:
            nonlocal active_s, active_e, active_mem, active_pos
            nonlocal active_prev_log_p, active_cache_slots
            nonlocal active_depths, active_req_ids, active_pos_list, active_slots_list, has_prev_list
            nonlocal hint_dirty

            n_active = 0 if active_s is None else active_s.shape[0]
            n_free = self.max_active_slots - n_active
            if n_free <= 0 or not pending:
                return

            should_refill = (
                n_free >= self.min_stage_batch
                or n_active == 0
                or len(pending) < self.min_stage_batch
            )
            if not should_refill:
                return

            n_take = min(n_free, len(pending))
            batch_items = [pending.popleft() for _ in range(n_take)]
            req_ids_list = [out_idx for out_idx, _ in batch_items]
            batch_reqs = [req for _, req in batch_items]
            if external_cache:
                slot_ids = [int(r.cache_slot) for r in batch_reqs]  # type: ignore[arg-type]
            else:
                slot_ids = [-1] * n_take
                for i, r in enumerate(batch_reqs):
                    if r.cache_slot is not None:
                        try:
                            free_cache_slots.remove(r.cache_slot)
                        except ValueError:
                            raise ValueError(
                                f"Requested cache_slot={r.cache_slot} is already in use or duplicated"
                            ) from None
                        slot_ids[i] = r.cache_slot
                for i, r in enumerate(batch_reqs):
                    if r.cache_slot is None:
                        slot_ids[i] = free_cache_slots.popleft()
            pos_ids_list = [r.position for r in batch_reqs]

            tok_t = torch.tensor(
                [r.token_id for r in batch_reqs], device=device, dtype=torch.long
            ).unsqueeze(1)
            pos_t = torch.tensor(pos_ids_list, device=device, dtype=torch.long).unsqueeze(1)
            slots_t = torch.tensor(slot_ids, device=device, dtype=torch.long)
            slots_arg = slots_t if cache is not None else None

            _set_cache_hint(pos_t, slots_arg, pos_ids_list, slot_ids)
            e_new = self.model.run_prelude(
                tok_t,
                position_ids=pos_t,
                kv_cache=cache,
                cache_slot_indices=slots_arg,
            )

            if all(r.init_state is not None for r in batch_reqs):
                s_new = torch.stack(
                    [r.init_state.to(device=device, dtype=dtype).reshape(1, d_model) for r in batch_reqs],
                    dim=0,
                )
            elif any(r.init_state is not None or r.init_generator is not None for r in batch_reqs):
                s_new = torch.empty((n_take, 1, d_model), device=device, dtype=dtype)
                default_rows = [
                    i
                    for i, r in enumerate(batch_reqs)
                    if r.init_state is None and r.init_generator is None
                ]
                if default_rows:
                    def_idx = torch.tensor(default_rows, device=device, dtype=torch.long)
                    s_new[def_idx] = self.model.init_recurrent_state(
                        e_new[def_idx], generator=generator
                    )
                for row_i, req in enumerate(batch_reqs):
                    if req.init_state is not None:
                        s_new[row_i] = req.init_state.to(device=device, dtype=dtype).reshape(1, d_model)
                    elif req.init_generator is not None:
                        s_new[row_i] = self.model.init_recurrent_state(
                            e_new[row_i : row_i + 1], generator=req.init_generator
                        )[0]
            else:
                s_new = self.model.init_recurrent_state(e_new, generator=generator)
            mem_new = self.model.init_loop_state(e_new)

            if active_s is None:
                active_s = s_new
                active_e = e_new
                active_mem = mem_new
                active_pos = pos_t
                active_cache_slots = slots_t
                active_depths = [0] * n_take
                active_req_ids = req_ids_list
                active_pos_list = pos_ids_list
                active_slots_list = slot_ids
                has_prev_list = [False] * n_take
                hint_dirty = False  # Hint already matches (pos_t, slots_t).
            else:
                assert active_e is not None and active_pos is not None
                assert active_cache_slots is not None
                active_s = torch.cat([active_s, s_new], dim=0)
                active_e = torch.cat([active_e, e_new], dim=0)
                if mem_new is not None and active_mem is not None:
                    active_mem = torch.cat([active_mem, mem_new], dim=0)
                active_pos = torch.cat([active_pos, pos_t], dim=0)
                active_cache_slots = torch.cat([active_cache_slots, slots_t], dim=0)
                if use_kl and active_prev_log_p is not None:
                    prev_new = torch.empty((n_take, vocab_size), device=device, dtype=torch.float32)
                    active_prev_log_p = torch.cat([active_prev_log_p, prev_new], dim=0)
                active_depths.extend([0] * n_take)
                active_req_ids.extend(req_ids_list)
                active_pos_list.extend(pos_ids_list)
                active_slots_list.extend(slot_ids)
                has_prev_list.extend([False] * n_take)
                hint_dirty = True

            prelude_batch_sizes.append(n_take)

        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        try:
            while pending or (active_s is not None and active_s.shape[0] > 0):
                _refill_prelude()

                if active_s is None or active_s.shape[0] == 0:
                    break

                assert active_e is not None and active_pos is not None
                assert active_cache_slots is not None

                b_act = active_s.shape[0]
                total_core_token_steps += b_act
                # Measure any inactive/already-finished slots mistakenly kept in active Core batch.
                padded_core_slots_in_loop += sum(1 for d in active_depths if d >= self.r_max)
                slots_arg = active_cache_slots if cache is not None else None
                if hint_dirty:
                    _set_cache_hint(active_pos, slots_arg, active_pos_list, active_slots_list)
                    hint_dirty = False

                if is_exact_depth_cache and any(d != active_depths[0] for d in active_depths):
                    buckets: dict[int, list[int]] = {}
                    for row_i, d_val in enumerate(active_depths):
                        buckets.setdefault(d_val, []).append(row_i)
                    new_s = torch.empty_like(active_s)
                    new_mem = torch.empty_like(active_mem) if active_mem is not None else None
                    for d_val, rows in buckets.items():
                        r_idx = torch.tensor(rows, device=device, dtype=torch.long)
                        b_pos = active_pos[r_idx]
                        b_slots = active_cache_slots[r_idx] if cache is not None else None
                        _set_cache_hint(
                            b_pos,
                            b_slots,
                            [active_pos_list[i] for i in rows],
                            [active_slots_list[i] for i in rows],
                        )
                        b_s, b_mem = self.model.core_step_stateful(
                            active_s[r_idx],
                            active_e[r_idx],
                            loop_state=active_mem[r_idx] if active_mem is not None else None,
                            step_idx=d_val,
                            position_ids=b_pos,
                            kv_cache=cache,
                            cache_slot_indices=b_slots,
                        )
                        new_s[r_idx] = b_s
                        if new_mem is not None and b_mem is not None:
                            new_mem[r_idx] = b_mem
                    active_s = new_s
                    active_mem = new_mem
                    hint_dirty = True
                else:
                    if is_exact_depth_cache:
                        eff_step_idx: int | Tensor = active_depths[0]
                    elif has_step_emb:
                        if all(d == active_depths[0] for d in active_depths):
                            eff_step_idx = active_depths[0]
                        else:
                            eff_step_idx = torch.tensor(
                                active_depths, device=device, dtype=torch.long
                            )
                    else:
                        eff_step_idx = 0
                    active_s, active_mem = self.model.core_step_stateful(
                        active_s,
                        active_e,
                        loop_state=active_mem,
                        step_idx=eff_step_idx,
                        position_ids=active_pos,
                        kv_cache=cache,
                        cache_slot_indices=slots_arg,
                    )
                for i in range(b_act):
                    active_depths[i] += 1

                forced_exit = [d >= self.r_max for d in active_depths]
                if use_kl:
                    r_min = self.r_min
                    r_max = self.r_max
                    can_halt = [
                        hp and (d >= r_min) and (d < r_max)
                        for hp, d in zip(has_prev_list, active_depths)
                    ]
                    need_logp = [
                        (d >= r_min - 1) and (d < r_max)
                        for d in active_depths
                    ]
                    any_can_halt = any(can_halt)
                    any_need_logp = any(need_logp)
                else:
                    can_halt = []
                    need_logp = []
                    any_can_halt = False
                    any_need_logp = False

                reused_logits: Tensor | None = None
                reused_is_exit_only = False

                if any_need_logp or any_can_halt:
                    curr_logits = self._probe_logits(
                        active_s,
                        pos_2d=active_pos,
                        cache=cache,
                        cache_slots=slots_arg,
                    )
                    if reuse_coda_probe:
                        reused_logits = curr_logits

                    if all(need_logp):
                        curr_log_p = F.log_softmax(curr_logits.float(), dim=-1)
                        if any_can_halt:
                            assert active_prev_log_p is not None
                            if all(can_halt):
                                delta = curr_log_p - active_prev_log_p
                                delta.mul_(curr_log_p.exp())
                                kl = delta.sum(dim=-1).clamp_(min=0.0)
                                exited_list = (kl < self.tau).tolist()
                            else:
                                halt_rows = [i for i, f in enumerate(can_halt) if f]
                                halt_idx_t = torch.tensor(halt_rows, device=device, dtype=torch.long)
                                cp_h = curr_log_p[halt_idx_t]
                                pp_h = active_prev_log_p[halt_idx_t]
                                delta = cp_h - pp_h
                                delta.mul_(cp_h.exp())
                                kl_h = delta.sum(dim=-1).clamp_(min=0.0)
                                exited_list = list(forced_exit)
                                for row_i, hit in zip(halt_rows, (kl_h < self.tau).tolist()):
                                    if hit:
                                        exited_list[row_i] = True
                        else:
                            exited_list = forced_exit
                        active_prev_log_p = curr_log_p
                    else:
                        logp_rows = [i for i, f in enumerate(need_logp) if f]
                        logp_idx_t = torch.tensor(logp_rows, device=device, dtype=torch.long)
                        curr_log_p_sub = F.log_softmax(curr_logits[logp_idx_t].float(), dim=-1)
                        exited_list = list(forced_exit)
                        if any_can_halt:
                            assert active_prev_log_p is not None
                            halt_local = [
                                loc for loc, row_i in enumerate(logp_rows) if can_halt[row_i]
                            ]
                            halt_global = [row_i for row_i in logp_rows if can_halt[row_i]]
                            hl_t = torch.tensor(halt_local, device=device, dtype=torch.long)
                            hg_t = torch.tensor(halt_global, device=device, dtype=torch.long)
                            cp_h = curr_log_p_sub[hl_t]
                            pp_h = active_prev_log_p[hg_t]
                            delta = cp_h - pp_h
                            delta.mul_(cp_h.exp())
                            kl_h = delta.sum(dim=-1).clamp_(min=0.0)
                            for row_i, hit in zip(halt_global, (kl_h < self.tau).tolist()):
                                if hit:
                                    exited_list[row_i] = True
                        if active_prev_log_p is None:
                            active_prev_log_p = torch.empty(
                                (b_act, vocab_size), device=device, dtype=torch.float32
                            )
                        active_prev_log_p[logp_idx_t] = curr_log_p_sub

                    has_prev_list = [hp or nl for hp, nl in zip(has_prev_list, need_logp)]
                else:
                    exited_list = forced_exit
                    if reuse_coda_probe and any(exited_list):
                        if all(exited_list):
                            reused_logits = self._probe_logits(
                                active_s,
                                pos_2d=active_pos,
                                cache=cache,
                                cache_slots=slots_arg,
                            )
                            reused_is_exit_only = False
                        else:
                            exit_rows_probe = [i for i, f in enumerate(exited_list) if f]
                            er_t = torch.tensor(exit_rows_probe, device=device, dtype=torch.long)
                            er_pos = active_pos[er_t]
                            er_slots = active_cache_slots[er_t] if cache is not None else None
                            _set_cache_hint(
                                er_pos,
                                er_slots,
                                [active_pos_list[i] for i in exit_rows_probe],
                                [active_slots_list[i] for i in exit_rows_probe],
                            )
                            hint_dirty = True
                            reused_logits = self._probe_logits(
                                active_s[er_t],
                                pos_2d=er_pos,
                                cache=cache,
                                cache_slots=er_slots,
                            )
                            reused_is_exit_only = True

                n_exit = sum(exited_list)
                if n_exit > 0:
                    commit_layers = "all" if reuse_coda_probe else "core"
                    if n_exit == b_act:
                        if cache_needs_commit:
                            cache.commit_exit(
                                slot_indices=active_cache_slots,
                                position_ids=active_pos,
                                layers=commit_layers,
                            )
                        if reuse_coda_probe:
                            assert reused_logits is not None
                            if out_logits is None:
                                out_logits = reused_logits if reused_logits.dtype == dtype else reused_logits.to(dtype)
                                out_depths = torch.tensor(active_depths, device=device, dtype=torch.long)
                            else:
                                assert out_depths is not None
                                idx_t = torch.tensor(active_req_ids, device=device, dtype=torch.long)
                                out_logits[idx_t] = (
                                    reused_logits
                                    if reused_logits.dtype == out_logits.dtype
                                    else reused_logits.to(out_logits.dtype)
                                )
                                out_depths[idx_t] = torch.tensor(active_depths, device=device, dtype=torch.long)
                            coda_batch_sizes.append(b_act)
                        else:
                            exited_states.append(active_s)
                            exited_req_ids.extend(active_req_ids)
                            exited_depths.extend(active_depths)
                            exited_pos.extend(active_pos_list)
                            exited_slots.extend(active_slots_list)
                        if not external_cache:
                            free_cache_slots.extend(active_slots_list)

                        active_s = None
                        active_e = None
                        active_mem = None
                        active_pos = None
                        active_prev_log_p = None
                        active_cache_slots = None
                        active_depths = []
                        active_req_ids = []
                        active_pos_list = []
                        active_slots_list = []
                        has_prev_list = []
                        hint_dirty = True
                    else:
                        exit_rows = [i for i, f in enumerate(exited_list) if f]
                        keep_rows = [i for i, f in enumerate(exited_list) if not f]
                        exit_idx_t = torch.tensor(exit_rows, device=device, dtype=torch.long)
                        keep_idx_t = torch.tensor(keep_rows, device=device, dtype=torch.long)
                        exit_req = [active_req_ids[i] for i in exit_rows]
                        exit_dep = [active_depths[i] for i in exit_rows]
                        exit_pos_l = [active_pos_list[i] for i in exit_rows]
                        exit_sl = [active_slots_list[i] for i in exit_rows]

                        if cache_needs_commit:
                            cache.commit_exit(
                                slot_indices=active_cache_slots[exit_idx_t],
                                position_ids=active_pos[exit_idx_t],
                                layers=commit_layers,
                            )
                        if reuse_coda_probe:
                            assert reused_logits is not None
                            assert out_logits is not None and out_depths is not None
                            logits_exit = reused_logits if reused_is_exit_only else reused_logits[exit_idx_t]
                            idx_t = torch.tensor(exit_req, device=device, dtype=torch.long)
                            out_logits[idx_t] = (
                                logits_exit
                                if logits_exit.dtype == out_logits.dtype
                                else logits_exit.to(out_logits.dtype)
                            )
                            out_depths[idx_t] = torch.tensor(exit_dep, device=device, dtype=torch.long)
                            coda_batch_sizes.append(n_exit)
                        else:
                            exited_states.append(active_s[exit_idx_t])
                            exited_req_ids.extend(exit_req)
                            exited_depths.extend(exit_dep)
                            exited_pos.extend(exit_pos_l)
                            exited_slots.extend(exit_sl)
                        if not external_cache:
                            free_cache_slots.extend(exit_sl)

                        active_s = active_s[keep_idx_t]
                        active_e = active_e[keep_idx_t]
                        if active_mem is not None:
                            active_mem = active_mem[keep_idx_t]
                        active_pos = active_pos[keep_idx_t]
                        active_cache_slots = active_cache_slots[keep_idx_t]
                        if active_prev_log_p is not None:
                            active_prev_log_p = active_prev_log_p[keep_idx_t]
                        active_depths = [active_depths[i] for i in keep_rows]
                        active_req_ids = [active_req_ids[i] for i in keep_rows]
                        active_pos_list = [active_pos_list[i] for i in keep_rows]
                        active_slots_list = [active_slots_list[i] for i in keep_rows]
                        has_prev_list = [has_prev_list[i] for i in keep_rows]
                        hint_dirty = True

                    if not reuse_coda_probe:
                        # Flush batched Coda once buffer reaches threshold K.
                        _flush_coda(force=False)

            # Drain any remaining exited tokens in Coda buffer.
            if not reuse_coda_probe:
                _flush_coda(force=True)
        finally:
            if cache is not None:
                cache.clear_step_hint()

        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_time = time.perf_counter() - t_start

        assert out_logits is not None and out_depths is not None
        sum_exit_depths = int(out_depths.sum().item())
        padded_core_slots = max(padded_core_slots_in_loop, max(0, total_core_token_steps - sum_exit_depths))
        return CDBResult(
            logits=out_logits,
            exit_depths=out_depths,
            total_core_token_steps=total_core_token_steps,
            padded_core_slots=padded_core_slots,
            prelude_batch_sizes=prelude_batch_sizes,
            coda_batch_sizes=coda_batch_sizes,
            wall_time_sec=wall_time,
        )
