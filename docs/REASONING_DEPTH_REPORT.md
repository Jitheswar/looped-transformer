# Synthetic Multi-Step Reasoning Depth & KV-Cache Integrity Report

Model: `PreludeCoreCodaLM` (`2-4-2`, `d_model=256`, `n_heads=4`, `n_kv_heads=2`, `mlp_hidden_dim=688`, `vocab_size=256`, `use_qk_norm=True`, `use_gated_attn=True`, `use_mtp=False`, `optimizer="muon"`, `bfloat16`).

## Executive Summary

| Gate | Status | Key Empirical Evidence |
|---|---|---|
| **1. True Depth Extrapolation** | **GO (Modular)** / **INVESTIGATE (Pointer)** | On `Z_16` Modular Chain (`100.0%` ID acc), extra loops unlock massive OOD gains: `k=16` jumps `12.9% (r=4) -> 98.4% (r=8) -> 98.0% (r=64)`, `k=24` jumps `5.9% (r=4) -> 69.5% (r=16, 32)`, `k=32` jumps `5.5% (r=8) -> 27.0% (r=32)`. On Pointer Chasing (`N=32`), 1-hop warmup hits `100.0%`, while `k >= 2` stalled at `9.9%` ID acc because `core.norm_post` stayed at `0.0321` (vs `0.1765` on Modular). |
| **2. Multi-Hop KV-Cache Integrity** | **INVESTIGATE (`KV_CACHE_DEGRADATION_WARNING`)** | On `Z_16` Modular Chain, `RecycledFinalStateCache` matches `ExactDepthCache` at `100.0%` on `k=8, 16` (`prob_diff <= 0.0050`), but drops **`-6.25%`** (`k=24, r=16`) and **`-3.12%`** (`k=24, r=32`), narrowing to **`-1.56%`** at `r=64`. `CopyOnExitCache` matches `Recycled` exactly, isolating the drop to recycled Core K/V drift before fixed-point convergence. |
| **3. Adaptive Halting (CDB)** | **GO (`coda` probe)** / **INVESTIGATE (`logit_lens`)** | On `Z_16` Modular Chain, `ContinuousDepthBatcher` (`coda` probe) allocates **`5.3×`** more loops on hard OOD chains (`easy k=4: 2.17`, `hard k=24: 11.59`), and `adaptive_fullseq` allocates **`10.6×`** (`2.61` vs `27.69`). Raw `logit_lens` probing was noisy/inverted (`37.98` vs `34.42`). |

## Methodology & Optimization Notes

1. **Zero Unseen OOD Vocabulary:** Both tasks use `VOCAB_SIZE=256`. Pointer Chasing encodes `k` in unary (`[HOP_ID] * k`) over random derangements (preventing Sattolo's single `N`-cycle shortcut at `k = N = 32`); Modular Chain uses `8` non-commuting bijective ops over `Z_16` (`ADD_{1,3,5,7}`, `XOR_{1,3}`, `MUL_{3,5}`, `128` state-op transitions), eliminating commutative bag-of-ops shortcuts. Every OOD prompt (`k in {16, 24, 32}`) uses 100% in-distribution token IDs.
2. **Baseline `answer_only` Plateau:** Pure `loss_mode="answer_only"` on Pointer Chasing (`N=32, B=64, k in [2,12], lr=1e-3, muon`) plateaued at uniform `1/32` chance through step 1,000 (`loss=3.7726 ≈ 1.1 * ln(32) = 3.8123`, `ID_acc=1.6%`, `257.8s`). Direct `loss_mode="trace"` without warmup also plateaued at `loss=3.7997`, `ID_acc=3.6%` at step 1,000 (`161.1s`) due to the bilinear induction-head saddle point across 32 random shuffled triples (96 tokens).
3. **Blind-Input `trace` Supervision:** All runs below use `loss_mode="trace"` where `input_ids` remain 100% blind (`HOP_ID` / `op_i` contain zero intermediate answers, zero teacher forcing); graph edges, headers, and padding remain `-100`. Because intermediate states are absent from `input_ids`, sequential causal depth stays `O(k)`. Evaluation accuracy is measured strictly on the final `ANS` token.
4. **Progressive 1-Hop Induction Warmup (Pointer Only):** Training on `N=8 -> 16 -> 32` 1-hop associative recall (`150` steps/stage, `r=4`, `B=32`, `max_q=16`) broke the induction-head saddle point cleanly (`N=32 single-query k=1 acc = 100.0%` in `94.3s`). Stage 2 then switched to a fresh `HybridMuonAdamW` optimizer with decoupled `lr=3.0e-3` (1D/`norm_post`/AdamW) and `muon_lr=5.0e-4` (2D Muon) plus a 4-stage hop curriculum (`[1,2] -> [1,4] -> [1,8] -> [2,12]`, padded to static `T_train=112` for `0` Dynamo recompiles).
5. **Modular `Z_16` Op-Set Sizing:** With all 37 ops (`592` transitions), loss fell to `1.5310` (`k4=24%`) in 1,200 steps; switching to the compact 8-op non-commuting bijective subset (`128` transitions) converged to `100.00%` ID accuracy in 3,500 steps (`238.9s`, `507.4 MB` peak VRAM).

## Task 1 (Primary): k-Hop Pointer Chasing

### 1. Training Convergence

| Metric | Value |
|---|---:|
| Parameters | `6,077,696` |
| Loss Mode | `trace` |
| Steps Run / Max | `3000 / 3000` (early_stop=`False`) |
| Batch Size / LR / Opt | `B=32`, `lr=3.0e-03` (`muon_lr=5.0e-04`), `muon` |
| Wall Time (s) | `510.7` |
| Peak VRAM (MB) | `1495.1` |
| Dynamo Recompiles | `0` |
| Core `norm_post` Mean | `0.0321` |
| Final Train Loss | `3.3155` |
| Final ID Mean Acc (`r=12`) | **`9.90%`** |
| Per-`k` ID Acc | `k=4: 3.9%`, `k=8: 10.2%`, `k=12: 15.6%` |

**Progressive 1-Hop Induction Warmup:** `450` steps (`150`/stage, `B=32`, `r=4`, `94.3s`) — `N=8: loss=0.3911, full_N_k1=2.3%`, `N=16: loss=0.0323, full_N_k1=14.8%`, `N=32: loss=0.0232, full_N_k1=100.0%`.

### 2. Depth Extrapolation Matrix (`k × r` Exact-Match Accuracy)

| `k` (hops) | `r=4` | `r=8` | `r=16` | `r=32` | `r=64` |
|---:|---:|---:|---:|---:|---:|
| `4` (ID) | 3.5% | 3.5% | 3.5% | 3.5% | 3.5% |
| `8` (ID) | 7.8% | 8.2% | 8.6% | 9.0% | 9.0% |
| `12` (ID) | 13.3% | 12.9% | 13.7% | 13.3% | 13.3% |
| `16` (OOD) | 3.1% | 3.1% | 3.5% | 3.5% | 3.9% |
| `24` (OOD) | 2.7% | 2.7% | 3.5% | 3.1% | 3.1% |
| `32` (OOD) | 4.7% | 4.3% | 3.5% | 3.1% | 3.9% |

**State Contraction Norms (`||s_t - s_{t-1}||`):**

- `k=4`: `r2=114.1299`, `r4=67.9405`, `r8=44.1872`, `r12=30.5323`, `r16=21.9192`, `r24=11.1530`, `r32=6.5201`, `r48=2.2996`, `r64=1.0347`
- `k=24`: `r2=100.3127`, `r4=59.9278`, `r8=38.8642`, `r12=26.8297`, `r16=19.2599`, `r24=9.8893`, `r32=5.7678`, `r48=2.0416`, `r64=0.9256`

### 3. Multi-Hop KV-Cache Accuracy Audit

| `k` | `r` | Uncached | ExactDepth | Recycled | Δ (Rec − Exact) | CopyOnExit | Δ (CoE − Exact) | Max Prob Diff (Rec vs Exact) | Flag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8` | `16` | 6.2% | 6.2% | 6.2% | +0.0% | 6.2% | +0.0% | `0.0004` | OK |
| `8` | `32` | 6.2% | 6.2% | 6.2% | +0.0% | 6.2% | +0.0% | `0.0010` | OK |
| `8` | `64` | 6.2% | 6.2% | 6.2% | +0.0% | 6.2% | +0.0% | `0.0004` | OK |
| `16` | `16` | 4.7% | 3.1% | 4.7% | +1.6% | 4.7% | +1.6% | `0.0002` | OK |
| `16` | `32` | 4.7% | 4.7% | 3.1% | -1.6% | 3.1% | -1.6% | `0.0002` | OK |
| `16` | `64` | 4.7% | 4.7% | 4.7% | +0.0% | 4.7% | +0.0% | `0.0002` | OK |
| `24` | `16` | 6.2% | 4.7% | 6.2% | +1.6% | 6.2% | +1.6% | `0.0002` | OK |
| `24` | `32` | 3.1% | 4.7% | 4.7% | +0.0% | 4.7% | +0.0% | `0.0002` | OK |
| `24` | `64` | 4.7% | 4.7% | 4.7% | +0.0% | 4.7% | +0.0% | `0.0002` | OK |

### 4. Adaptive Halting / CDB Check (`tau=0.0005`, `r_max=64`)

| Mode | Easy (`k=4`) ANS Mean Depth | Easy Core Steps/Prompt | Easy Acc | Hard (`k=24`) ANS Mean Depth | Hard Core Steps/Prompt | Hard Acc |
|---|---:|---:|---:|---:|---:|---:|
| `ContinuousDepthBatcher` (`coda` probe) | `2.31` | `89.3` | 7.8% | `2.00` | `133.3` | 4.7% |
| `ContinuousDepthBatcher` (`logit_lens` probe) | `31.89` | `275.2` | 7.8% | `30.06` | `916.7` | 4.7% |
| `adaptive_halting_step` (full-seq `coda` probe) | `3.02` | — | 7.8% | `2.00` | — | 4.7% |

### 5. Diagnosis (Go / Investigate)

- **Training under-converged (`ID_acc=9.9%` vs `>90%` gate)**: Although progressive induction warmup solved single-hop retrieval (`N=32 k=1: 100.0%` in `94.3s`), multi-hop composition (`k >= 2`) stalled near `loss=3.32 ≈ (6/7) * ln(32) * 1.1`.
- **Root Cause — `Prelude+Coda` Core Bypass & `norm_post` Initialization**: `core.norm_post.weight` starts at `0.02 / sqrt(2 * 4) = 0.00707` and remained trapped at **`0.0321`** (5.5× smaller than Modular's `0.1765`). State delta norms `||s_t - s_{t-1}||` decayed passively by the adapter's spectral radius `0.5` (`114.1 -> 1.03`) identically for `k=4` and `k=24`, confirming `Core` contributed minimally while `Prelude(2) + Coda(2)` absorbed the `k=1` lookup.
- **INVESTIGATE (Flat OOD Depth Scaling)**: On OOD hops (`k=16, 24, 32`), `r >= 32` beats `r <= 8` by only `+0.1 pp` — expected while `Core` remains bypassed. Note that `k=12` (`13.7%`) sits slightly above `k=4` (`3.5%`) due to derangement cycle statistics/positional bias, flat across `r=4..64`.
- **KV-Cache Audit (Inconclusive due to low ID accuracy)**: Raw accuracy deltas stay within `±1.56 pp` (`1/64` sample tie-break on near-uniform logits, `max_prob_diff <= 0.0010`), so Pointer Chasing cannot independently validate multi-hop KV retrieval until `ID_acc > 90%`.
- **CDB Check (Inconclusive due to low ID accuracy)**: `cdb:coda` halted early at `2.31` (`k=4`) vs `2.00` (`k=24`) because logits stayed near-uniform across loop iterations (`KL < 5e-4`).

## Task 2 (Secondary): Z_16 Bijective Modular Arithmetic Chain

### 1. Training Convergence

| Metric | Value |
|---|---:|
| Parameters | `6,077,696` |
| Loss Mode | `trace` |
| Steps Run / Max | `3500 / 4500` (early_stop=`True`) |
| Batch Size / LR / Opt | `B=64`, `lr=1.5e-03`, `muon` |
| Wall Time (s) | `238.9` |
| Peak VRAM (MB) | `507.4` |
| Dynamo Recompiles | `0` |
| Core `norm_post` Mean | `0.1765` |
| Final Train Loss | `0.0003` |
| Final ID Mean Acc (`r=12`) | **`100.00%`** |
| Per-`k` ID Acc | `k=4: 100.0%`, `k=8: 100.0%`, `k=12: 100.0%` |

**Z_16 Operation Set:** `8` non-commuting bijective ops (`128` state-op transitions).

### 2. Depth Extrapolation Matrix (`k × r` Exact-Match Accuracy)

| `k` (hops) | `r=4` | `r=8` | `r=16` | `r=32` | `r=64` |
|---:|---:|---:|---:|---:|---:|
| `4` (ID) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `8` (ID) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `12` (ID) | 69.1% | 99.6% | 100.0% | 100.0% | 100.0% |
| `16` (OOD) | 12.9% | 98.4% | 97.3% | 97.7% | 98.0% |
| `24` (OOD) | 5.9% | 14.1% | 69.5% | 69.5% | 68.8% |
| `32` (OOD) | 6.2% | 5.5% | 18.0% | 27.0% | 25.0% |

**State Contraction Norms (`||s_t - s_{t-1}||`):**

- `k=4`: `r2=17525.1934`, `r4=17135.9473`, `r8=17026.1270`, `r12=14076.6475`, `r16=12782.7705`, `r24=9865.2178`, `r32=8808.0127`, `r48=6799.3696`, `r64=5609.5718`
- `k=24`: `r2=5230.9312`, `r4=5069.2808`, `r8=4968.0938`, `r12=4079.1721`, `r16=3736.4756`, `r24=2871.2769`, `r32=2580.6318`, `r48=2002.4535`, `r64=1657.6938`

### 3. Multi-Hop KV-Cache Accuracy Audit

| `k` | `r` | Uncached | ExactDepth | Recycled | Δ (Rec − Exact) | CopyOnExit | Δ (CoE − Exact) | Max Prob Diff (Rec vs Exact) | Flag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8` | `16` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0002` | OK |
| `8` | `32` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0001` | OK |
| `8` | `64` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0024` | OK |
| `16` | `16` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0007` | OK |
| `16` | `32` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0050` | OK |
| `16` | `64` | 100.0% | 100.0% | 100.0% | +0.0% | 100.0% | +0.0% | `0.0026` | OK |
| `24` | `16` | 79.7% | 79.7% | 73.4% | -6.2% | 73.4% | -6.2% | `0.9999` | `KV_CACHE_DEGRADATION_WARNING` |
| `24` | `32` | 75.0% | 76.6% | 73.4% | -3.1% | 73.4% | -3.1% | `0.9999` | `KV_CACHE_DEGRADATION_WARNING` |
| `24` | `64` | 76.6% | 76.6% | 75.0% | -1.6% | 75.0% | -1.6% | `0.9996` | OK |

> [!WARNING]
> **`KV_CACHE_DEGRADATION_WARNING`**: `RecycledFinalStateCache` degraded multi-hop accuracy by `> 2.0%` relative to `ExactDepthCache`:
> - KV_CACHE_DEGRADATION_WARNING: k=24, r=16 — RecycledFinalStateCache (73.44%) dropped 6.25% vs ExactDepthCache (79.69%)
> - KV_CACHE_DEGRADATION_WARNING: k=24, r=32 — RecycledFinalStateCache (73.44%) dropped 3.12% vs ExactDepthCache (76.56%)

### 4. Adaptive Halting / CDB Check (`tau=0.0005`, `r_max=64`)

| Mode | Easy (`k=4`) ANS Mean Depth | Easy Core Steps/Prompt | Easy Acc | Hard (`k=24`) ANS Mean Depth | Hard Core Steps/Prompt | Hard Acc |
|---|---:|---:|---:|---:|---:|---:|
| `ContinuousDepthBatcher` (`coda` probe) | `2.17` | `11.0` | 100.0% | `11.59` | `84.8` | 56.2% |
| `ContinuousDepthBatcher` (`logit_lens` probe) | `37.98` | `131.9` | 100.0% | `34.42` | `696.7` | 56.2% |
| `adaptive_halting_step` (full-seq `coda` probe) | `2.61` | — | 100.0% | `27.69` | — | 56.2% |

### 5. Diagnosis (Go / Investigate)

- **GO (Depth Extrapolation Verified)**: Trained strictly on `k in [2, 12]` (`r_mean=12, [4, 24], k_bptt=8`), the model learned an iterative ~**2 hops per Core iteration** algorithm (1 hop per 2 Transformer layers). This produces sharp, monotonic depth phase transitions on unseen OOD chains:
  - `k=16 (OOD)`: `12.9% (r=4)` → **`98.4% (r=8)`** → `98.0% (r=64)` (**`+85.5 pp`**)
  - `k=24 (2× OOD)`: `5.9% (r=4)` → `14.1% (r=8)` → **`69.5% (r=16, 32)`** → `68.8% (r=64)` (**`+63.6 pp`**)
  - `k=32 (2.7× OOD)`: `6.2% (r=4)` → `5.5% (r=8)` → `18.0% (r=16)` → **`27.0% (r=32)`** → `25.0% (r=64)` (**`+21.5 pp`**)
  - Average OOD gain (`r >= 32` vs `r <= 8`): **`+25.3 pp`**. No divergence or collapse at `r=64`.
- **Why `core.norm_post` mattered**: On Modular Chain, `core.norm_post` grew monotonically (`0.0071 -> 0.0751 -> 0.1266 -> 0.1523 -> 0.1765`), waking up the recurrent Core (`||s_t - s_{t-1}||` decaying slowly from `17,525 -> 5,610` on `k=4`, `5,231 -> 1,658` on `k=24`). Notice the **~100×** higher residual-step energy compared to Pointer Chasing (`0.0321`).
- **INVESTIGATE (`KV_CACHE_DEGRADATION_WARNING` on `k=24`)**:
  - `Uncached` and `ExactDepthCache` agree within `<= 1.6%` (`1/64` samples) across all 9 cells, confirming `ExactDepthCache` parity.
  - On `k=8` and `k=16`, `RecycledFinalStateCache` and `CopyOnExitCache` both achieve **`100.0%`** (`max_prob_diff <= 0.0050`).
  - On `2× OOD` `k=24`, **`RecycledFinalStateCache` drops `-6.25%` at `r=16` (`73.4%` vs `79.7%`) and `-3.12%` at `r=32` (`73.4%` vs `76.6%`)**, with **`max_prob_diff = 0.9999`**. `CopyOnExitCache` produces **bit-for-bit identical** accuracy and probability drift as `Recycled`, proving the issue is *not* a scratch-buffer bug — it is inherent to overwriting Core K/V slots across loop iterations while intermediate tokens' states are still far from a fixed point (`||s_t - s_{t-1}|| ≈ 2,581–3,736`). Notably, the gap shrinks monotonically with loop depth: **`-6.25% (r=16) -> -3.12% (r=32) -> -1.56% (r=64)`**.
- **GO (Adaptive Halting / CDB with `coda` probe) / INVESTIGATE (`logit_lens` probe)**:
  - `ContinuousDepthBatcher` (`coda` probe) allocates **`5.3×`** more loops at `ANS` on hard chains (`easy k=4: 2.17`, `100.0%` acc; `hard k=24: 11.59`, `56.2%` acc), and `adaptive_fullseq` allocates **`10.6×`** (`2.61` vs `27.69`).
  - Raw `logit_lens` probing fails to separate difficulty (`37.98` vs `34.42`, burning `131.9` vs `696.7` total Core steps/prompt) because the Coda block maps Core's working representation into the unembedding basis.

## Pre-HPC Recommendations

1. **KV-Cache Strategy for Multi-Hop Reasoning**: Keep `RecycledFinalStateCache` for ID / converged regimes (zero degradation at `k=8, 16`), **but** monitor `max_prob_diff` and fixed-point residuals (`||s_t - s_{t-1}||`) on long reasoning traces. For deep out-of-distribution reasoning benchmarks where intermediate states have not converged, evaluate hybrid/multi-slot Core KV caching (e.g., caching both early-exit and final-exit states or using `ExactDepthCache` during eval audits).
2. **CDB Halting Probe**: Prefer **`halting_probe="coda"`** (or add explicit logit-lens auxiliary supervision during training) rather than zero-shot `logit_lens` probing in production CDB serving — on `Z_16`, `coda` achieved **12× fewer Core steps** on `k=4` (`11.0` vs `131.9`) and **8.2× fewer** on `k=24` (`84.8` vs `696.7`) at identical accuracy.
3. **Waking Up the Recurrent Core on Retrieval-Heavy Tasks**: On Pointer Chasing, `Prelude(2) + Coda(2)` absorbed 1-hop lookup while `core.norm_post` stayed trapped near `0.032`. Before HPC scaling, test (a) smaller `Prelude`/`Coda` (e.g. `1-4-1` so Core is forced onto the critical path), (b) slightly larger `core.norm_post` init or dedicated higher LR group for `norm_post`, and (c) `k_bptt` scaling (`12–16`) alongside higher `r_mean` (`16–24`) on tasks requiring `>20` sequential hops.
4. **Fixed-Point Training Regularization**: The `r=64` stability on `Z_16` is already strong, and the shrinking KV-cache gap (`-6.25% -> -3.12% -> -1.56%`) suggests adding light late-step KL/state-contraction regularization or longer `r_max` tails could simultaneously improve `k=24, 32` OOD accuracy and reduce `RecycledFinalStateCache` drift.

## Core-Bypass Ablation & Halting Probe Promotion

### 1. Default Halting Probe Lock (`halting_probe="coda"`)

`halting_probe="coda"` is now locked as the default across every serving, eval, and benchmarking entry point (with `"logit_lens"` preserved as an explicit opt-in flag):

- `src/looped_tf/halting.py`: `ContinuousDepthBatcher(..., halting_probe: str = "coda")` (`adaptive_halting_step` already defaulted to `use_logit_lens=False`).
- `src/looped_tf/eval_adapter.py`: `LoopedTFHarnessLM(..., halting_probe: str = "coda")`, validated against `{"coda", "logit_lens"}` and reported in `get_eval_stats()["halting_probe"]` when `halting_mode="cdb"`. Prefill probing calls `run_coda(s, position_ids=pos_1d)` without `kv_cache` so `CopyOnExitCache` scratch is written only once on exit commit.
- `scripts/bench_cdb.py`: `--halting-probe` defaults to `"coda"` and `_calibrate_mixed_model` trains the active probe (`run_coda` by default).
- `scripts/eval_sweep.py`: `--halting-probe` defaults to `"coda"` and is forwarded to `LoopedTFHarnessLM`, JSON output, and `pareto_report.md`.

**Verification (`scripts/bench_cdb.py --verify`, `probe=coda`, CUDA bf16, `N=512`, `B_core=64`, `K=16`, `r_max=32`, `tau=5e-4`):**

| Mode | Throughput (tok/s) | Time (s) | Mean Depth | Easy / Hard Depth | Accuracy | Core Token-Steps | Padded Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-depth (`r=32`) | `855.02` | `0.5988` | `32.00` | — | `1.0000` | `16,384` | — |
| CDB (`probe=coda`) | **`2,776.12`** (**`3.25×`**) | `0.1844` | `4.12` | `2.00` / `6.24` | `1.0000` | `2,110` | `0` |

`Top-1 agreement: 1.0000`, `CopyOnExitCache` parity (`N=64`): `1.0000 == 1.0000`.

### 2. Controlled Core-Bypass Ablation Table

Exact matched seeds (`seed=42`) and budgets:
- **WikiText-103 Gate (`scripts/ablate_local.py`)**: `2,048,000` tokens, `val_ppl_r32 <= 376.10` (`<= +1.5` vs `374.60`), `0` compile recompiles, `0` contraction warnings, `r64 - r32 <= +0.05`.
- **Pointer Chasing Gate (`scripts/bench_reasoning_depth.py`)**: `loss_mode="trace"`, `max_steps=3000`, `N=32`, target `ID_acc >= 85%` on `k in [2, 12]` and positive OOD depth scaling (`r=32/64 > r=4/8` on `k=16, 24`).

| Run | Arch | `norm_post` Init / LR Mult | Pointer ID Mean (`k=4/8/12`) | Pointer OOD `k=16` (`r4 -> r64`) | Pointer OOD `k=24` (`r4 -> r64`) | Pointer `norm_post` Mean / RMS | Modular Chain Check | WT103 `val_ppl_r32` (Δ) | WT103 `r64-r32` | WT103 `tok/s` | WT103 `np_rms` | Recompiles / Warnings | Decision |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| **Baseline** | `2-4-2` | `0.02` / `1.0×` | `9.90%` (`3.9/10.2/15.6%`) | `3.1% -> 3.9%` | `2.7% -> 3.1%` | `0.0321` / — | `100.0%` ID (`k16: 98.4%@r8`, `k24: 69.5%@r16,32`, `k32: 27.0%@r32`) | **`374.60`** (`+0.00`) | `-0.03` | `12,827` | — | `0` / `none` | **KEEP** |
| **A (`1-6-1`)** | `1-6-1` | `0.02` / `1.0×` | `11.20%` (`4.7/10.9/18.0%`) | `16.0% -> 16.0%` | `21.1% -> 23.0%` | `0.0916` / `0.0910` | not run (failed WT103 & Pointer) | `379.29` (**`+4.69`**) | `+0.02` | `11,539` | `0.0096` | `0` / `none` | **REJECT** |
| **B1** | `2-4-2` | `0.10` / `4.0×` | `2.34%` (`3.1/2.3/1.6%`, `k1=10.9%`) | `2.3% -> 3.1%` | `5.1% -> 3.5%` | `0.3384` / `0.4672` | not run (failed WT103 & Pointer) | `385.09` (**`+10.49`**) | `-0.02` | `12,605` | `0.0417` | `0` / `none` | **REJECT** |
| **B2** | `2-4-2` | `0.05` / `4.0×` | screened out on WT103 | — | — | — | — | `380.40` (**`+5.80`**) | `-0.01` | `12,344` | `0.0305` | `0` / `none` | **REJECT** |
| **B3** | `2-4-2` | `0.05` / `2.0×` | screened out on WT103 | — | — | — | — | `377.34` (**`+2.74`**) | `+0.01` | `12,331` | `0.0244` | `0` / `none` | **REJECT** |
| **B4** | `2-4-2` | `0.02` / `4.0×` | `10.68%` (`4.7/10.9/16.4%`) | `9.0% -> 10.5%` | `5.5% -> 7.0%` | `0.1621` / `0.1867` | not run (failed Pointer) | **`374.81`** (`+0.21`) | `-0.00` | `12,899` | `0.0272` | `0` / `none` | **NO-PROMOTE** |

*Note: Intervention C (`A + B`) was skipped per protocol because neither A nor B individually achieved a meaningful Pointer Chasing win and `1-6-1` already regressed WT103 by `+4.69` PPL. All runs logged `0` training `torch.compile` recompiles and `0` contraction warnings.*

### 3. Root-Cause Diagnosis & Production Config Decision

1. **Core-bypass was eliminated — yet `hop2..k` remained at chance:**
   - **Intervention A (`1-6-1`)** eliminated the `Prelude+Coda` 1-hop shortcut: with `r=0` (`Prelude -> Coda`, bypassing Core), `hop1` dropped from **`82.8%` to `3.9%`**, while Core `r=1..12` solved **`hop1 = 100.0%`**, and `core.norm_post` grew `2.85×` (`0.0321 -> 0.0916`). Despite Core owning `hop1`, **`hop2 = 3.1%`, `hop3 = 4.7%`, `hop4 = 2.3%`**, and `ANS` predicted `start_u` **`75.8%`** of the time on `k=4` (random derangement `same_as_start` rates are `5.5%, 6.6%, 10.5%, 13.3%, 21.9%, 18.8%` for `k=4, 8, 12, 16, 24, 32`, matching `A_1_6_1`'s apparent accuracy rise on `k=8, 12, 16, 24`).
   - **Intervention B4 (`2-4-2`, `init=0.02`, `lr_mult=4.0×`)** passed WikiText-103 cleanly (`374.81`, `+0.21` PPL, `12,899 tok/s`) and raised `core.norm_post` **`5.0×`** (`0.0321 -> 0.1621`, `rms=0.1867`, matching Modular Chain's `0.1765`), yet `r=0` `hop1` remained `82.8%`, `hop2 = 2.3%`, and `ANS == start_u` remained `75.0%` on `k=4`.
   - **Intervention B1 (`init=0.10`, `lr_mult=4.0×`)** destabilized early training: WikiText-103 regressed `+10.49` PPL (`385.09`) and Pointer Chasing's 1-hop induction warmup collapsed (`k1: 100.0% -> 10.9%`, `ID_acc = 2.34%`).
   - A 5-way `N=8, k=[1,2]` diagnostic probe (`2-4-2`, `1-6-1`, `2-4-2 lr_mult=4×`, `1-6-1 lr_mult=4×`, `2-4-2 init=0.1 lr_mult=4×`) showed all five stalled at `h1=14.1%–19.5%`, `h2=11.7%–14.8%`, `ans=11.7%` (near `1/8 = 12.5%` chance) after 400 steps, confirming that single-query `k >= 2` composition over identical `[HOP_ID] * k` tokens hits a deeper induction-chaining / representation bottleneck independent of `core.norm_post` scale.
2. **Production Config Decision (Zero-Regression Promotion):**
   - **Keep `configs/pilot_150m.yaml`** at `2-6-2` (**`161,939,584`** params, inside `[140M, 165M]`), `core_norm_post_init_scale: 0.02`, `core_norm_post_lr_mult: 1.0`.
   - **Keep `configs/prod_1b.yaml`** at `4-6-4` (**`1,018,765,824`** params), `core_norm_post_init_scale: 0.02`, `core_norm_post_lr_mult: 1.0`.
   - **Lock `halting_probe="coda"`** as the default across all halting/serving/eval paths.
   - **Retain opt-in knobs** (`core_norm_post_init_scale` in `LoopedTransformerConfig` and `core_norm_post_lr_mult` in `TrainConfig` / `optim.py`) with backwards-compatible defaults (`0.02` / `1.0`) for future Week 2+ curriculum/algorithm experiments (e.g., distinct step-indexed hop tokens or explicit autoregressive scratchpad/CoT pointer chaining).
