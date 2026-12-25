"""Zero-parameter KL divergence halting and Continuous Depth Batching (CDB) scheduler."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from .kv_cache import BaseLoopedKVCache, create_kv_cache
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
    if r_min < 1 or r_max < r_min:
        raise ValueError(f"Invalid bounds r_min={r_min}, r_max={r_max}")

    bsz, seq_len = input_ids.shape
    device = input_ids.device

    e = model.run_prelude(input_ids, position_ids=position_ids, kv_cache=kv_cache)
    s = (
        init_state
        if init_state is not None
        else model.init_recurrent_state(e, generator=generator)
    )

    readout = model.run_logit_lens if use_logit_lens else (
        lambda st: model.run_coda(st, position_ids=position_ids, kv_cache=kv_cache)
    )

    active = torch.ones(bsz, device=device, dtype=torch.bool)
    exit_steps = torch.full((bsz,), r_max, device=device, dtype=torch.long)
    final_states = s.clone()
    kl_history: list[Tensor] = []
    state_deltas: list[Tensor] = []

    prev_logits: Tensor | None = None
    loop_state = model.init_loop_state(e)
    for step_idx in range(r_max):
        depth = step_idx + 1
        s_prev = s
        s_next, loop_state = model.core_step_stateful(
            s,
            e,
            loop_state=loop_state,
            step_idx=step_idx,
            position_ids=position_ids,
            kv_cache=kv_cache,
        )
        delta = (s_next.float() - s_prev.float()).norm(dim=-1).mean(dim=-1)
        state_deltas.append(delta)

        logits_curr = readout(s_next)
        if prev_logits is not None:
            kl_all = compute_step_kl(logits_curr, prev_logits)
            # Reduce across sequence length if seq_len > 1.
            kl = kl_all[:, -1] if seq_len > 1 else kl_all.squeeze(-1)
            kl_history.append(kl)
            if depth >= r_min:
                newly_halted = active & (kl < tau)
                if newly_halted.any():
                    exit_steps[newly_halted] = depth
                    final_states[newly_halted] = s_next[newly_halted]
                    active = active & ~newly_halted

        prev_logits = logits_curr
        s = s_next

        if not active.any():
            break

    if active.any():
        final_states[active] = s[active]
        exit_steps[active] = r_max

    final_logits = model.run_coda(final_states, position_ids=position_ids, kv_cache=kv_cache)
    if kv_cache is not None and position_ids is not None:
        slot_idx = torch.arange(bsz, device=device, dtype=torch.long)
        kv_cache.commit_exit(slot_indices=slot_idx, position_ids=position_ids)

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
        if max_active_slots < 1:
            raise ValueError(f"max_active_slots must be >= 1, got {max_active_slots}")
        if halting_probe not in {"logit_lens", "coda"}:
            raise ValueError(
                f"halting_probe must be 'logit_lens' or 'coda', got {halting_probe!r}"
            )

        self.model = model
        self.max_active_slots = max_active_slots
        self.min_stage_batch = cfg.cdb_min_batch if min_stage_batch is None else min_stage_batch
        self.tau = cfg.halting_tau if tau is None else tau
        self.r_min = cfg.r_min if r_min is None else r_min
        self.r_max = cfg.r_max if r_max is None else r_max
        self.kv_cache_mode = cfg.kv_cache_mode if kv_cache_mode is None else kv_cache_mode
        self.halting_probe = halting_probe
        self.use_kv_cache = use_kv_cache
        self.max_seq_len = cfg.max_seq_len if max_seq_len is None else max_seq_len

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
        cache = kv_cache if external_cache else self._make_cache(device=device, dtype=dtype)

        pending: deque[CDBRequest] = deque(requests)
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
        need_step_idx = self.model.step_emb is not None or self.kv_cache_mode == "exact_depth"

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
                    cache.commit_exit(slot_indices=batch_slots, position_ids=batch_pos)
            else:
                batch_pos = (
                    torch.tensor(exited_pos, device=device, dtype=torch.long).unsqueeze(1)
                    if cache is None
                    else None
                )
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
            batch_reqs = [pending.popleft() for _ in range(n_take)]
            slot_ids = [
                r.cache_slot if r.cache_slot is not None else free_cache_slots.popleft()
                for r in batch_reqs
            ]
            pos_ids_list = [r.position for r in batch_reqs]
            req_ids_list = [r.request_id for r in batch_reqs]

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

                eff_step_idx = min(active_depths) if need_step_idx else 0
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
                    if n_exit == b_act:
                        if cache_needs_commit:
                            cache.commit_exit(
                                slot_indices=active_cache_slots,
                                position_ids=active_pos,
                            )
                        if reuse_coda_probe:
                            assert reused_logits is not None
                            if out_logits is None:
                                out_logits = reused_logits if reused_logits.dtype == dtype else reused_logits.to(dtype)
                                out_depths = torch.tensor(active_depths, device=device, dtype=torch.long)
                            else:
                                assert out_depths is not None
                                idx_t = torch.tensor(active_req_ids, device=device, dtype=torch.long)
                                out_logits[idx_t] = reused_logits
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
                            )
                        if reuse_coda_probe:
                            assert reused_logits is not None
                            assert out_logits is not None and out_depths is not None
                            logits_exit = reused_logits if reused_is_exit_only else reused_logits[exit_idx_t]
                            idx_t = torch.tensor(exit_req, device=device, dtype=torch.long)
                            out_logits[idx_t] = logits_exit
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
