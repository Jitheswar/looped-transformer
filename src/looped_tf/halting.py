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
        kv_cache.commit_exit(position_ids=position_ids)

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
        halting_probe: str = "logit_lens",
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
        active_depth: Tensor | None = None
        active_prev_log_p: Tensor | None = None
        active_req_ids: Tensor | None = None
        active_cache_slots: Tensor | None = None

        # Exited token buffer waiting for batched Coda flush.
        exited_states: list[Tensor] = []
        exited_req_ids: list[int] = []
        exited_depths: list[int] = []
        exited_pos: list[int] = []
        exited_slots: list[int] = []

        out_logits = torch.empty((n_total, vocab_size), device=device, dtype=dtype)
        out_depths = torch.empty((n_total,), device=device, dtype=torch.long)

        prelude_batch_sizes: list[int] = []
        coda_batch_sizes: list[int] = []
        total_core_token_steps = 0

        def _flush_coda(force: bool) -> None:
            nonlocal exited_states, exited_req_ids, exited_depths, exited_pos, exited_slots
            if not exited_states:
                return
            if not force and len(exited_req_ids) < self.min_stage_batch:
                return
            batch_s = torch.cat(exited_states, dim=0)  # [M, 1, D]
            if external_cache and cache is not None:
                batch_pos = torch.tensor(exited_pos, device=device, dtype=torch.long).unsqueeze(1)
                batch_slots = torch.tensor(exited_slots, device=device, dtype=torch.long)
                logits_m = self.model.run_coda(
                    batch_s,
                    position_ids=batch_pos,
                    kv_cache=cache,
                    cache_slot_indices=batch_slots,
                ).squeeze(1)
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
            nonlocal active_s, active_e, active_mem, active_pos, active_depth
            nonlocal active_prev_log_p, active_req_ids, active_cache_slots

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

            tok_t = torch.tensor(
                [r.token_id for r in batch_reqs], device=device, dtype=torch.long
            ).unsqueeze(1)
            pos_t = torch.tensor(
                [r.position for r in batch_reqs], device=device, dtype=torch.long
            ).unsqueeze(1)
            slots_t = torch.tensor(slot_ids, device=device, dtype=torch.long)
            req_ids_t = torch.tensor(
                [r.request_id for r in batch_reqs], device=device, dtype=torch.long
            )

            e_new = self.model.run_prelude(
                tok_t,
                position_ids=pos_t,
                kv_cache=cache,
                cache_slot_indices=slots_t if cache is not None else None,
            )

            if all(r.init_state is not None for r in batch_reqs):
                s_new = torch.stack(
                    [r.init_state.to(device=device, dtype=dtype).reshape(1, d_model) for r in batch_reqs],
                    dim=0,
                )
            else:
                s_new = self.model.init_recurrent_state(e_new, generator=generator)
            mem_new = self.model.init_loop_state(e_new)

            depth_new = torch.zeros((n_take,), device=device, dtype=torch.long)
            prev_new = torch.zeros((n_take, vocab_size), device=device, dtype=torch.float32)
            prev_valid_new = torch.zeros((n_take,), device=device, dtype=torch.bool)

            if active_s is None:
                active_s = s_new
                active_e = e_new
                active_mem = mem_new
                active_pos = pos_t
                active_depth = depth_new
                active_prev_log_p = prev_new
                active_req_ids = req_ids_t
                active_cache_slots = slots_t
                has_prev = prev_valid_new
            else:
                assert active_e is not None and active_pos is not None
                assert active_depth is not None and active_prev_log_p is not None
                assert active_req_ids is not None and active_cache_slots is not None
                active_s = torch.cat([active_s, s_new], dim=0)
                active_e = torch.cat([active_e, e_new], dim=0)
                if mem_new is not None and active_mem is not None:
                    active_mem = torch.cat([active_mem, mem_new], dim=0)
                active_pos = torch.cat([active_pos, pos_t], dim=0)
                active_depth = torch.cat([active_depth, depth_new], dim=0)
                active_prev_log_p = torch.cat([active_prev_log_p, prev_new], dim=0)
                active_req_ids = torch.cat([active_req_ids, req_ids_t], dim=0)
                active_cache_slots = torch.cat([active_cache_slots, slots_t], dim=0)
                has_prev = torch.cat([torch.ones(n_active, device=device, dtype=torch.bool), prev_valid_new], dim=0)

            prelude_batch_sizes.append(n_take)
            return has_prev

        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        has_prev_flag: Tensor | None = None
        while pending or (active_s is not None and active_s.shape[0] > 0):
            refilled = _refill_prelude()
            if refilled is not None:
                has_prev_flag = refilled

            if active_s is None or active_s.shape[0] == 0:
                break

            assert active_e is not None and active_pos is not None
            assert active_depth is not None and active_prev_log_p is not None
            assert active_req_ids is not None and active_cache_slots is not None
            if has_prev_flag is None:
                has_prev_flag = active_depth > 0

            b_act = active_s.shape[0]
            total_core_token_steps += b_act

            need_step_idx = self.model.step_emb is not None or self.kv_cache_mode == "exact_depth"
            eff_step_idx = int(active_depth.min().item()) if need_step_idx else 0
            active_s, active_mem = self.model.core_step_stateful(
                active_s,
                active_e,
                loop_state=active_mem,
                step_idx=eff_step_idx,
                position_ids=active_pos,
                kv_cache=cache,
                cache_slot_indices=active_cache_slots if cache is not None else None,
            )
            active_depth = active_depth + 1

            curr_logits = self._probe_logits(
                active_s,
                pos_2d=active_pos,
                cache=cache,
                cache_slots=active_cache_slots if cache is not None else None,
            )
            curr_log_p = F.log_softmax(curr_logits.float(), dim=-1)
            kl = (curr_log_p.exp() * (curr_log_p - active_prev_log_p)).sum(dim=-1).clamp(min=0.0)

            can_halt = has_prev_flag & (active_depth >= self.r_min)
            exited_mask = (can_halt & (kl < self.tau)) | (active_depth >= self.r_max)

            active_prev_log_p = curr_log_p
            has_prev_flag = torch.ones((b_act,), device=device, dtype=torch.bool)

            if exited_mask.any():
                if cache is not None:
                    cache.commit_exit(
                        slot_indices=active_cache_slots[exited_mask],
                        position_ids=active_pos[exited_mask],
                    )

                exit_idx = torch.nonzero(exited_mask, as_tuple=False).squeeze(-1)
                exited_states.append(active_s[exit_idx])
                exited_req_ids.extend(active_req_ids[exit_idx].tolist())
                exited_depths.extend(active_depth[exit_idx].tolist())
                exited_pos.extend(active_pos[exit_idx].squeeze(-1).tolist())
                slot_list = active_cache_slots[exit_idx].tolist()
                exited_slots.extend(slot_list)
                if not external_cache:
                    free_cache_slots.extend(slot_list)

                keep_mask = ~exited_mask
                if keep_mask.any():
                    active_s = active_s[keep_mask]
                    active_e = active_e[keep_mask]
                    if active_mem is not None:
                        active_mem = active_mem[keep_mask]
                    active_pos = active_pos[keep_mask]
                    active_depth = active_depth[keep_mask]
                    active_prev_log_p = active_prev_log_p[keep_mask]
                    active_req_ids = active_req_ids[keep_mask]
                    active_cache_slots = active_cache_slots[keep_mask]
                    has_prev_flag = has_prev_flag[keep_mask]
                else:
                    active_s = None
                    active_e = None
                    active_mem = None
                    active_pos = None
                    active_depth = None
                    active_prev_log_p = None
                    active_req_ids = None
                    active_cache_slots = None
                    has_prev_flag = None

                # Flush batched Coda once buffer reaches threshold K.
                _flush_coda(force=False)

        # Drain any remaining exited tokens in Coda buffer.
        _flush_coda(force=True)

        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_time = time.perf_counter() - t_start

        # Normalize exited_states concatenation inside _flush_coda handled [M, 1, D].
        return CDBResult(
            logits=out_logits,
            exit_depths=out_depths,
            total_core_token_steps=total_core_token_steps,
            padded_core_slots=0,
            prelude_batch_sizes=prelude_batch_sizes,
            coda_batch_sizes=coda_batch_sizes,
            wall_time_sec=wall_time,
        )
