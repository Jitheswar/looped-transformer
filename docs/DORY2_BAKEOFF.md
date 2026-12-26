# Dory 2.0 Bake-Off: Adaptive-Delta + Zero-Init Loop Conditioning

Branch: `feat/dory2-upgrades` (not merged). Date: 2026-12-26. Hardware: 1× RTX 3050 6GB.

## Setup (identical seed, data order, and depth sequence for both arms)

- Scaled-down `pilot_150m` stack on `data/pilot_mix_shards` (read-only): `2-4-2`, `d=384`, `h=6/2`, `mlp=1024`,
  `V=50304`, QK-Norm + Gated Attn + MTP, Muon, `mb=16, seq=512` (8,192 tok/step), `warmup=30`, `300` steps
  (2.46M tokens), `r_mean=8, r_max=32, k_bptt=4`, bf16 autocast, `torch.compile` default, seed 42.
- Control: `use_adaptive_delta=false`, `use_loop_conditioning=false` (= main).
- Treatment: `use_adaptive_delta=true` (`adaptive_delta_init_bias=3.0`, beta_0 = 0.9526) + `use_loop_conditioning=true` (`loop_cond_rank=32`).
- Shared weights are bit-identical at init across arms (enforced by `test_dory_flags_do_not_perturb_shared_init_or_rng_stream`);
  logged sampled depths `r` match step-for-step.

## Results

| Metric (step 300) | Control | Treatment | Δ |
|---|---:|---:|---:|
| Unique params | 53,412,096 | 53,720,832 | +308,736 (+0.58%) |
| `val_ppl_r4` (train.py eval, 16 batches) | 519.04 | 524.48 | +5.44 (+1.05%) |
| `val_ppl_r8` | 519.98 | 523.17 | +3.18 (+0.61%) |
| `val_ppl_r16` | 520.19 | 524.69 | +4.49 (+0.87%) |
| `val_ppl_r32` | 520.18 | 523.89 | +3.71 (+0.71%) |
| Held-out val loss r32 (driver, 4×8×512 tok) | 6.3446 | 6.3503 | +0.0057 |
| Mean train tok/s (steps 20–300) | 12,923 | 11,655 | −9.8% |
| ms/step | 634 | 703 | +10.9% |
| Peak VRAM (`max_memory_allocated`) | 3.84 GiB | 3.98 GiB | +3.8% |
| Wall time (incl. compile + evals) | 685 s | 704 s | +2.8% |
| Contraction `‖Δs‖` at k=32 | 1.85e-3 | 4.71e-2 | 25× larger |

### Learned step size beta_i (treatment)

- Mean beta per loop step is flat across depth: **0.9533–0.9535 for every i = 1..r** at r = 4, 8, 16, 32
  (init 0.9526; total drift +0.0008 over 300 steps).
- Per-element distribution at r=16: mean 0.9535, std 0.0051, p05 0.9450, p95 0.9615; 0% below 0.05, 79% above 0.95.
- Conclusion: the gate is **not** learning depth-dependent updates in this budget. It stays near its
  initialization (AdamW at lr ≤ 3e-4 moves the gate logits only ~1e-1 in 300 steps), so the treatment is
  effectively a fixed 4.7% under-relaxation of the loop, which slows fixed-point convergence (25× larger
  late-loop `‖Δs‖`) without a quality gain.

## Decision

Treatment is worse on PPL at every depth and costs +10.9% ms/step, so it does **not** meet the merge rule
(PPL drop with negligible step-time overhead). `main` stays the Jan 27 baseline; the flags remain opt-in
(default off) on this branch only.

Possible follow-ups if revisited: a dedicated LR multiplier for `delta_gate`/`loop_cond` (as
`core_norm_post_lr_mult` does for norms), lower `adaptive_delta_init_bias`, a longer run (≥ 2k steps), and
multiple seeds (single-seed deltas of ~1% PPL are near noise).
