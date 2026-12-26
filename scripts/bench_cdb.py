#!/usr/bin/env python3
"""Stage 4 Benchmark: Continuous Depth Batching (CDB) vs Fixed-Depth `r_max` Batching.

Constructs a mixed easy/hard workload (50% easy, 50% hard), calibrates a compact model
with a non-conflicting soft-to-sharp schedule so easy tokens genuinely converge early
under zero-param KL halting (`KL(p_k || p_{k-1}) < tau`) while hard tokens iterate deeper,
and compares throughput and accuracy apples-to-apples using the same KV cache.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from looped_tf import (
    CDBRequest,
    ContinuousDepthBatcher,
    CopyOnExitCache,
    LoopedTransformerConfig,
    PreludeCoreCodaLM,
    RecycledFinalStateCache,
    compute_step_kl,
    create_kv_cache,
)


def _calibrate_mixed_model(
    model: PreludeCoreCodaLM,
    device: torch.device,
    r_max: int,
    steps: int = 100,
    halting_probe: str = "coda",
) -> None:
    """Train a mixed easy/hard model with a non-conflicting soft-to-sharp depth schedule.

    - Easy tokens (`tok < vocab_half`): target `tok % 16`, supervised sharply at early steps
      (`k = 1, 2, 3`) and final depth (`r = 16` and `r = 32`) with a KL contraction penalty.
    - Hard tokens (`tok >= vocab_half`): target `16 + (tok % 16)`, supervised with a soft
      target (`0.85 * uniform + 0.15 * one_hot`) at early steps (`k = 1..4`) so they stay
      high-entropy and do not halt early, then sharp `one_hot` supervision at `k >= 10` and `r_max`.
    """
    vocab = model.config.vocab_size
    half = vocab // 2
    n_classes = 16
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01)
    model.train()
    gen = torch.Generator(device=device).manual_seed(1234)
    use_amp = device.type == "cuda"
    probe_fn = model.run_logit_lens if halting_probe == "logit_lens" else model.run_coda

    for step in range(steps):
        bsz = 64
        easy_tok = torch.randint(0, half, (bsz // 2, 1), generator=gen, device=device)
        hard_tok = torch.randint(half, vocab, (bsz // 2, 1), generator=gen, device=device)
        toks = torch.cat([easy_tok, hard_tok], dim=0)
        targets_easy = easy_tok.squeeze(1) % n_classes
        targets_hard = n_classes + (hard_tok.squeeze(1) % n_classes)
        targets = torch.cat([targets_easy, targets_hard], dim=0)

        # Build soft distribution for early hard-token supervision (0.85*uniform + 0.15*one_hot).
        hard_soft = torch.full((bsz // 2, vocab), 0.85 / vocab, device=device, dtype=torch.float32)
        hard_soft.scatter_(1, targets_hard.unsqueeze(1), 0.85 / vocab + 0.15)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e = model.run_prelude(toks)
            s = model.init_recurrent_state(e, generator=gen)
            loss = torch.zeros((), device=device, dtype=torch.float32)

            # 16-step rollout with early & mid-late supervision.
            n_early = min(r_max, 16)
            easy_early_logits: list[torch.Tensor] = []
            for k in range(n_early):
                s = model.core_step(s, e, step_idx=k)
                if k in (1, 2, 3):
                    lg = probe_fn(s).squeeze(1)
                    lg_easy = lg[: bsz // 2].float()
                    lg_hard = lg[bsz // 2 :].float()
                    easy_early_logits.append(lg_easy)
                    loss = loss + 0.8 * F.cross_entropy(lg_easy, targets_easy)
                    log_p_hard = F.log_softmax(lg_hard, dim=-1)
                    loss = loss + 0.8 * F.kl_div(log_p_hard, hard_soft, reduction="batchmean")
                    if k == 3 and halting_probe == "logit_lens":
                        coda_lg = model.run_coda(s).squeeze(1)
                        loss = loss + 0.6 * F.cross_entropy(coda_lg[: bsz // 2].float(), targets_easy)
                elif k in (10, 13, n_early - 1):
                    lg = probe_fn(s).squeeze(1)
                    loss = loss + 0.8 * F.cross_entropy(lg.float(), targets)

            coda_lg_16 = model.run_coda(s).squeeze(1)
            loss = loss + 1.5 * F.cross_entropy(coda_lg_16.float(), targets)

            # KL contraction penalty on easy tokens across early steps k=1,2,3.
            for j in range(1, len(easy_early_logits)):
                loss = loss + 4.0 * compute_step_kl(
                    easy_early_logits[j], easy_early_logits[j - 1]
                ).mean()

            # Every other step, extend to r_max via no_grad warmup + last-k autograd so r_max=32 is exact.
            if step % 2 == 1 and r_max > n_early:
                warmup = max(0, r_max - n_early - 8)
                with torch.no_grad():
                    s_w = s.detach()
                    for k in range(n_early, n_early + warmup):
                        s_w = model.core_step(s_w, e, step_idx=k)
                s_tail = s_w.detach()
                for k in range(n_early + warmup, r_max):
                    s_tail = model.core_step(s_tail, e, step_idx=k)
                lg_final = probe_fn(s_tail).squeeze(1)
                coda_final = model.run_coda(s_tail).squeeze(1)
                loss = loss + 0.8 * F.cross_entropy(lg_final.float(), targets)
                loss = loss + 1.5 * F.cross_entropy(coda_final.float(), targets)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()


@torch.no_grad()
def _verify_copy_on_exit_multistep(
    model: PreludeCoreCodaLM,
    device: torch.device,
    dtype: torch.dtype,
    tau: float,
    r_max: int,
    halting_probe: str,
    *,
    num_seqs: int = 4,
    seq_len: int = 6,
) -> tuple[float, float, bool]:
    """Compare CopyOnExitCache vs RecycledFinalStateCache over multi-position CDB decoding.

    Unlike position=0-only checks, tokens at position >= 1 read from the committed main cache,
    so a broken or no-op `commit_exit` causes immediate divergence.
    """
    vocab = model.config.vocab_size
    gen = torch.Generator(device=device).manual_seed(909)
    tokens = torch.randint(0, vocab, (num_seqs, seq_len), generator=gen, device=device)

    rec_cache = RecycledFinalStateCache(
        model.config, batch_size=num_seqs, max_seq_len=max(16, seq_len + 2), device=device, dtype=dtype
    )
    coe_cache = CopyOnExitCache(
        model.config,
        batch_size=num_seqs,
        max_seq_len=max(16, seq_len + 2),
        max_scratch_len=1,
        device=device,
        dtype=dtype,
    )
    rec_batcher = ContinuousDepthBatcher(
        model=model,
        max_active_slots=num_seqs,
        min_stage_batch=1,
        tau=tau,
        r_min=1,
        r_max=r_max,
        kv_cache_mode="recycled",
        halting_probe=halting_probe,
        use_kv_cache=True,
        max_seq_len=max(16, seq_len + 2),
    )
    coe_batcher = ContinuousDepthBatcher(
        model=model,
        max_active_slots=num_seqs,
        min_stage_batch=1,
        tau=tau,
        r_min=1,
        r_max=r_max,
        kv_cache_mode="copy_on_exit",
        halting_probe=halting_probe,
        use_kv_cache=True,
        max_seq_len=max(16, seq_len + 2),
    )

    max_diff = 0.0
    matches = 0
    total = 0
    for pos in range(seq_len):
        s0_list: list[torch.Tensor] = []
        for b in range(num_seqs):
            tok_t = tokens[b : b + 1, pos : pos + 1]
            e = model.run_prelude(tok_t, position_ids=torch.tensor([[pos]], device=device))
            s0_list.append(model.init_recurrent_state(e, generator=gen).squeeze(0))
        reqs_rec = [
            CDBRequest(
                request_id=b,
                token_id=int(tokens[b, pos].item()),
                position=pos,
                init_state=s0_list[b],
                cache_slot=b,
            )
            for b in range(num_seqs)
        ]
        reqs_coe = [
            CDBRequest(
                request_id=b,
                token_id=int(tokens[b, pos].item()),
                position=pos,
                init_state=s0_list[b],
                cache_slot=b,
            )
            for b in range(num_seqs)
        ]
        res_rec = rec_batcher.run(reqs_rec, kv_cache=rec_cache, sync_cuda=False)
        res_coe = coe_batcher.run(reqs_coe, kv_cache=coe_cache, sync_cuda=False)
        if pos >= 1:
            diff = float((res_coe.logits.float() - res_rec.logits.float()).abs().max().item())
            max_diff = max(max_diff, diff)
            matches += int((res_coe.logits.argmax(dim=-1) == res_rec.logits.argmax(dim=-1)).sum().item())
            total += num_seqs

    # Verify committed core/coda KV slots are populated and unused tail stays zero.
    p_layers = model.config.prelude_layers
    committed_abs = float(coe_cache.k_cache[p_layers:, :, :, :seq_len, :].abs().max().item())
    tail_abs = float(coe_cache.k_cache[p_layers:, :, :, seq_len:, :].abs().max().item())
    main_kv_ok = (committed_abs > 0.0) and (tail_abs == 0.0)
    top1_agree = float(matches) / float(max(1, total))
    return max_diff, top1_agree, main_kv_ok


@torch.no_grad()
def _run_fixed_depth(
    model: PreludeCoreCodaLM,
    requests: list[CDBRequest],
    batch_size: int,
    r_max: int,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 16,
    kv_cache_mode: str = "recycled",
) -> tuple[torch.Tensor, float]:
    n_total = len(requests)
    vocab = model.config.vocab_size
    d_model = model.config.d_model
    out_logits = torch.empty((n_total, vocab), device=device, dtype=dtype)
    cache = create_kv_cache(
        model.config,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        device=device,
        dtype=dtype,
        mode=kv_cache_mode,
        max_scratch_len=1,
        num_steps=r_max,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for start in range(0, n_total, batch_size):
        chunk = requests[start : start + batch_size]
        b = len(chunk)
        tok_t = torch.tensor([r.token_id for r in chunk], device=device, dtype=torch.long).unsqueeze(1)
        pos_t = torch.tensor([r.position for r in chunk], device=device, dtype=torch.long).unsqueeze(1)
        slots_t = torch.arange(b, device=device, dtype=torch.long)
        s0 = torch.stack(
            [r.init_state.to(device=device, dtype=dtype).reshape(1, d_model) for r in chunk],
            dim=0,
        )
        out = model(
            tok_t,
            num_steps=r_max,
            position_ids=pos_t,
            kv_cache=cache,
            cache_slot_indices=slots_t,
            init_state=s0,
        )
        if cache.needs_commit:
            cache.commit_exit(slot_indices=slots_t, position_ids=pos_t)
        out_logits[start : start + b] = out.logits.squeeze(1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return out_logits, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CDB vs fixed-depth r_max batching.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional pretrained checkpoint dir.")
    parser.add_argument("--num-requests", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-stage-batch", type=int, default=16)
    parser.add_argument("--r-max", type=int, default=32)
    parser.add_argument("--tau", type=float, default=5.0e-4)
    parser.add_argument("--kv-cache-mode", type=str, default="recycled", choices=["recycled", "copy_on_exit"])
    parser.add_argument("--halting-probe", type=str, default="coda", choices=["coda", "logit_lens"])
    parser.add_argument("--calib-steps", type=int, default=100)
    parser.add_argument("--verify", action="store_true", help="Assert CDB speedup and accuracy parity.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(42)

    if args.checkpoint:
        model = PreludeCoreCodaLM.from_pretrained(args.checkpoint, device=device, dtype=dtype).eval()
    else:
        cfg = LoopedTransformerConfig(
            vocab_size=64,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            mlp_hidden_dim=1376,
            prelude_layers=2,
            core_layers=4,
            coda_layers=2,
            max_seq_len=64,
            r_min=1,
            r_max=args.r_max,
            kv_cache_mode=args.kv_cache_mode,
            halting_tau=args.tau,
            cdb_min_batch=args.min_stage_batch,
        )
        model = PreludeCoreCodaLM(cfg).to(device=device, dtype=torch.float32)
        _calibrate_mixed_model(
            model,
            device=device,
            r_max=args.r_max,
            steps=args.calib_steps,
            halting_probe=args.halting_probe,
        )
        model = model.to(dtype=dtype).eval()

    vocab = model.config.vocab_size
    half = vocab // 2
    gen = torch.Generator(device=device).manual_seed(2026)

    requests: list[CDBRequest] = []
    targets_list: list[int] = []
    is_easy_list: list[bool] = []
    with torch.no_grad():
        for i in range(args.num_requests):
            is_easy = (i % 2 == 0)
            tok = int(
                torch.randint(
                    0 if is_easy else half,
                    half if is_easy else vocab,
                    (),
                    generator=gen,
                    device=device,
                ).item()
            )
            e = model.run_prelude(torch.tensor([[tok]], device=device, dtype=torch.long))
            s0 = model.init_recurrent_state(e, generator=gen).squeeze(0)
            requests.append(CDBRequest(request_id=i, token_id=tok, position=0, init_state=s0))
            targets_list.append((tok % 16) if is_easy else (16 + (tok % 16)))
            is_easy_list.append(is_easy)

    targets = torch.tensor(targets_list, device=device, dtype=torch.long)
    is_easy_t = torch.tensor(is_easy_list, device=device, dtype=torch.bool)

    batcher = ContinuousDepthBatcher(
        model=model,
        max_active_slots=args.batch_size,
        min_stage_batch=args.min_stage_batch,
        tau=args.tau,
        r_min=1,
        r_max=args.r_max,
        kv_cache_mode=args.kv_cache_mode,
        halting_probe=args.halting_probe,
        use_kv_cache=True,
        max_seq_len=16,
    )

    # Warmup both paths so timing reflects steady-state CUDA execution.
    warmup_reqs = requests[: min(args.batch_size, len(requests))]
    _ = _run_fixed_depth(
        model,
        warmup_reqs,
        args.batch_size,
        args.r_max,
        device,
        dtype,
        kv_cache_mode=args.kv_cache_mode,
    )
    _ = batcher.run(warmup_reqs)

    fixed_logits, fixed_time = _run_fixed_depth(
        model,
        requests,
        args.batch_size,
        args.r_max,
        device,
        dtype,
        kv_cache_mode=args.kv_cache_mode,
    )
    cdb_res = batcher.run(requests)

    fixed_tps = args.num_requests / fixed_time
    cdb_tps = args.num_requests / cdb_res.wall_time_sec
    speedup = cdb_tps / fixed_tps

    fixed_preds = fixed_logits.argmax(dim=-1)
    cdb_preds = cdb_res.logits.argmax(dim=-1)
    fixed_acc = float((fixed_preds == targets).float().mean().item())
    cdb_acc = float((cdb_preds == targets).float().mean().item())
    agreement = float((cdb_preds == fixed_preds).float().mean().item())

    depths_f = cdb_res.exit_depths.float()
    mean_depth = float(depths_f.mean().item())
    mean_easy = float(depths_f[is_easy_t].mean().item())
    mean_hard = float(depths_f[~is_easy_t].mean().item())

    print("=== Continuous Depth Batching (CDB) vs Fixed-Depth Benchmark ===")
    print(f"Device: {device} | dtype: {dtype} | N={args.num_requests} | B_core={args.batch_size} | K={args.min_stage_batch} | r_max={args.r_max} | tau={args.tau} | probe={args.halting_probe}")
    print(f"Fixed-depth (r={args.r_max:>2}): {fixed_tps:8.2f} tok/s | time={fixed_time:.4f}s | mean_depth={args.r_max:.2f} | acc={fixed_acc:.4f}")
    print(f"CDB   (adaptive) : {cdb_tps:8.2f} tok/s | time={cdb_res.wall_time_sec:.4f}s | mean_depth={mean_depth:.2f} (easy={mean_easy:.2f}, hard={mean_hard:.2f}) | acc={cdb_acc:.4f}")
    print(f"Speedup: {speedup:.2f}x | Top-1 agreement: {agreement:.4f} | Core token-steps: {cdb_res.total_core_token_steps} vs {args.num_requests * args.r_max}")
    print(f"Padded Core slots: {cdb_res.padded_core_slots} | Prelude batches: {len(cdb_res.prelude_batch_sizes)} (avg={sum(cdb_res.prelude_batch_sizes)/len(cdb_res.prelude_batch_sizes):.1f}) | Coda batches: {len(cdb_res.coda_batch_sizes)} (avg={sum(cdb_res.coda_batch_sizes)/len(cdb_res.coda_batch_sizes):.1f})")

    # Sanity check CopyOnExitCache parity on a slice.
    coe_slice = requests[: min(64, len(requests))]
    coe_batcher = ContinuousDepthBatcher(
        model=model,
        max_active_slots=args.batch_size,
        min_stage_batch=args.min_stage_batch,
        tau=args.tau,
        r_min=1,
        r_max=args.r_max,
        kv_cache_mode="copy_on_exit",
        halting_probe=args.halting_probe,
        use_kv_cache=True,
        max_seq_len=16,
    )
    coe_res = coe_batcher.run(coe_slice)
    coe_acc = float((coe_res.logits.argmax(dim=-1) == targets[: len(coe_slice)]).float().mean().item())
    rec_slice_acc = float((cdb_preds[: len(coe_slice)] == targets[: len(coe_slice)]).float().mean().item())
    coe_ms_diff, coe_ms_agree, coe_kv_ok = _verify_copy_on_exit_multistep(
        model, device, dtype, args.tau, args.r_max, args.halting_probe
    )
    print(
        f"CopyOnExitCache sanity check (N={len(coe_slice)}): acc={coe_acc:.4f} (recycled={rec_slice_acc:.4f}) | "
        f"multi-pos max_diff={coe_ms_diff:.6f}, top1_agree={coe_ms_agree:.4f}, committed_kv_ok={coe_kv_ok}"
    )

    if args.verify:
        expected_core_steps = int(cdb_res.exit_depths.sum().item())
        assert cdb_res.total_core_token_steps == expected_core_steps, (
            f"CDB executed {cdb_res.total_core_token_steps} core steps but exit_depths sum is {expected_core_steps}"
        )
        assert cdb_res.padded_core_slots == 0, (
            f"CDB wasted {cdb_res.padded_core_slots} padded Core slots"
        )
        assert mean_depth < args.r_max, f"Expected mean_depth < {args.r_max}, got {mean_depth:.2f}"
        assert mean_easy < mean_hard, (
            f"Expected easy tokens to exit earlier than hard tokens: easy={mean_easy:.2f}, hard={mean_hard:.2f}"
        )
        assert fixed_acc >= 0.90, f"Expected fixed_acc >= 0.90, got {fixed_acc:.4f}"
        assert cdb_acc >= 0.90, f"Expected cdb_acc >= 0.90, got {cdb_acc:.4f}"
        assert abs(cdb_acc - fixed_acc) <= 0.02, (
            f"Accuracy drift too large: cdb={cdb_acc:.4f} vs fixed={fixed_acc:.4f}"
        )
        assert abs(coe_acc - rec_slice_acc) <= 1e-6, (
            f"CopyOnExitCache mismatch: coe={coe_acc:.4f} vs recycled={rec_slice_acc:.4f}"
        )
        coe_tol = 5.0e-2 if dtype == torch.bfloat16 else 1.0e-3
        assert coe_kv_ok, (
            "CopyOnExitCache committed main KV cache check failed (empty committed slots or leaked tail)"
        )
        assert coe_ms_diff <= coe_tol, (
            f"CopyOnExitCache multi-position mismatch vs Recycled (commit_exit broken?): "
            f"max_diff={coe_ms_diff:.6f} > {coe_tol}"
        )
        assert coe_ms_agree == 1.0, (
            f"CopyOnExitCache multi-position top-1 disagreement vs Recycled: {coe_ms_agree:.4f}"
        )
        assert cdb_tps > fixed_tps, (
            f"Expected CDB throughput > fixed-depth: cdb={cdb_tps:.2f} vs fixed={fixed_tps:.2f}"
        )
        print("Stage 4 verification PASSED.")


if __name__ == "__main__":
    main()
