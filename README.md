# looped-tf (Looped Transformer)

PyTorch 2.5+ implementation of a weight-shared **Prelude–Core–Coda** Looped Transformer (`PreludeCoreCodaLM`) with adaptive test-time compute depth, distributed FSDP1 pretraining, ChatML supervised fine-tuning, and continuous-depth serving.

## Overview

`looped-tf` decouples parameter count from per-token compute depth by iterating a shared `Core` stack `r` times between a non-recurrent `Prelude` and `Coda`:

- **Architecture (`src/looped_tf/model.py`)**: Prelude (`L_prelude` pre-norm blocks) -> Core (`L_core` weight-shared `SandwichNorm` blocks looped `r` times with mandatory `[s, e]` adapter injection) -> Coda (`L_coda` pre-norm blocks). Uses GQA with RoPE, SwiGLU, QK-Norm, headwise post-SDPA sigmoid Gated Attention, and optional DeepSeek-V3-style `D=1` Multi-Token Prediction (`MTPHead`, zero inference overhead).
- **Training (`scripts/train.py`, `src/looped_tf/train_step.py`, `src/looped_tf/optim.py`)**: Truncated BPTT (`k_bptt=8`) for `r`-invariant peak VRAM, rank-0-broadcast Log-Normal Poisson depth sampling, intermediate-depth auxiliary supervision, Triton in-place chunked `lm_head` + cross-entropy, Hybrid Muon + AdamW optimizer, module-level `torch.compile`, FSDP1 `FULL_SHARD`, and atomic DCP checkpointing with `SIGTERM`/`SIGUSR1` preemption auto-resume.
- **Adaptive Halting & Serving (`src/looped_tf/halting.py`, `src/looped_tf/kv_cache.py`, `src/looped_tf/serving.py`)**: Zero-parameter KL-divergence halting (`coda` probe default; `logit_lens` opt-in), zero-padding `ContinuousDepthBatcher` (CDB), `r`-invariant KV caches (`RecycledFinalStateCache`, `CopyOnExitCache`) plus `ExactDepthCache` for parity audits, and CLI / OpenAI-compatible HTTP SSE serving (`scripts/serve.py`).
- **Tokenizer, Data & Evaluation**: Tracked 50,304-vocab `looped_50k` ByteLevel BPE tokenizer (100% single-digit purity, isolated code operators and LaTeX macros), weighted multi-domain memmap sharding with 13-gram benchmark decontamination, packed ChatML SFT (`scripts/sft.py`), and an `lm-eval` adapter (`src/looped_tf/eval_adapter.py`, `scripts/eval_sweep.py`).

---

## Architecture & Configurations

```text
  input_ids [B, T]
         |
         v
    tok_emb (V -> D)
         |
         v
  Prelude: L_prelude x TransformerBlock (pre-norm GQA + SwiGLU)
         |
         +----------------------------------------+
         | e [B, T, D]                            |
         v                                        |
  s_0 ~ N(0, rms(e) * init_state_scale)           |
         |                                        |
         |    +------------- loop k = 0 .. r-1 ---+----+
         v    v                                   |    |
  adapter: Linear(2D -> D) on concat([s_k, e]) <--+    |
         |  (+ optional step_emb[k])                   |
         v                                             |
  Core: L_core x TransformerBlock (SandwichNorm)       |
         |  x + norm_post(sublayer(norm_pre(x)))       |
         |  (GQA + RoPE + optional QK-Norm / Gated)    |
         |  (+ optional StateLoopCell [opt-in])        |
         |  (TBPTT: no_grad for k < max(0, r - k_bptt))|
         +---------------------------------------------+
         |  s_r [B, T, D]
         v
  Coda: L_coda x TransformerBlock (pre-norm) -> final_norm -> lm_head (D -> V)
         |                                      |
         | (training, optional)                 | (inference, adaptive halting)
         v                                      v
  MTPHead (D=1, shared tok_emb + lm_head)  KL(p_d || p_{d-1}) < tau  (d = k+1 >= r_min)
                                           probe: coda (default) | logit_lens
```

### Key Mechanisms & Defaults

- **Mandatory Input Injection & Contractive Initialization**: Every Core step projects `concat([s, e])` through `adapter` (`Linear(2D, D, bias=False)`), initialized to `[0.5*I_D, 0.5*I_D]` (spectral radius 0.5). Initial state `s_0` is Gaussian noise scaled to `rms(e.detach()) * init_state_scale`, never `s_0 = e`.
- **Core SandwichNorm Residual Scaling**: Because `SandwichNorm` applies `norm_post` after each sublayer, scaling `o_proj`/`down_proj` alone is washed out; Core `norm_post.weight` is initialized to `core_norm_post_init_scale / sqrt(2 * core_layers)` (`0.02` default).
- **Promoted Architecture Stack**: `use_qk_norm: true`, `use_gated_attn: true`, `use_mtp: true` (`mtp_loss_weight: 0.3`), and `optimizer: "muon"` are enabled in both `pilot_150m.yaml` and `prod_1b.yaml`.
- **Opt-In Components**: `use_stateloop` (`StateLoopCell`, selective-SSM persistent loop memory) and `use_step_embeddings` are implemented and tested, but default to `false` (`use_stateloop` regressed WikiText-103 by `+7.95` PPL at 2M tokens; step embeddings limit depth extrapolation).
- **Halting Probe & KV Cache Modes**: `halting_probe="coda"` is the default across serving, benchmarking, and evaluation (`logit_lens` is opt-in). KV cache defaults to `recycled` (`L_prelude + L_core + L_coda` slots, independent of `r`); `copy_on_exit` keeps the same persistent footprint plus a scratch buffer committed on exit; `exact_depth` allocates `L_prelude + r * L_core + L_coda` slots for fixed-depth parity checks.
- **Compile & FSDP Contract**: `PreludeCoreCodaLM.compile_modules()` compiles submodules in-place via `Module.compile()` while keeping the outer variable-`r` loop uncompiled. This preserves zero recompiles across varying `r` and keeps `TransformerBlock` class identity intact for FSDP `ModuleWrapPolicy`.

### Model Configurations (`configs/*.yaml`)

Exact unique parameter counts computed with `PreludeCoreCodaLM.num_parameters()` (all three presets use `tie_word_embeddings: false`):

| Setting | [`configs/tiny_debug.yaml`](configs/tiny_debug.yaml) | [`configs/pilot_150m.yaml`](configs/pilot_150m.yaml) | [`configs/prod_1b.yaml`](configs/prod_1b.yaml) |
| --- | --- | --- | --- |
| Unique parameters | `6,985,984` (`7.0M`) | `161,939,584` (`161.9M`)* | `1,103,110,656` (`1,103.1M`)** |
| Layers (`P - C - C`) | `2 - 4 - 2` | `2 - 6 - 2` | `4 - 6 - 4` |
| `d_model` / `n_heads` / `n_kv_heads` / `mlp` | `256` / `4` / `2` / `688` | `768` / `12` / `4` / `2560` | `2304` / `18` / `6` / `6144` |
| `vocab_size` | `2,048` | `50,304` | `50,304` |
| `max_seq_len` / `rope_theta` | `512` / `10,000` | `2,048` / `500,000` | `4,096` / `500,000` |
| Recurrence (`r_min..r_max`, `r_mean`, `k_bptt`) | `1..64`, `8.0`, `8` | `1..64`, `16.0`, `8` | `1..64`, `32.0`, `8` |
| `qk_norm` / `gated_attn` / `mtp` / `stateloop` | `false` / `false` / `false` / `false` | `true` / `true` / `true` (`0.3`) / `false` | `true` / `true` / `true` (`0.3`) / `false` |
| Optimizer / `lr` / `weight_decay` | `adamw` / `3e-4` / `0.01` | `muon` / `3e-4` / `0.1` | `muon` / `1.5e-4` / `0.1` |
| Batch (`mb` x `ga` x `seq_len`) | `4` x `1` x `128` | `32` x `3` x `2048` (`589,824` tok/step @3GPU) | `4` x `24` x `4096` (`1,179,648` tok/step @3GPU) |
| Schedule (`warmup` / `total_steps`) | `5` / `30` | `200` / `5,053` | `100` / `2,527` |
| Strategy / dtype / compile / act ckpt | `ddp` / `bf16` / `false` / `false` | `fsdp` / `bf16` / `true` / `true` | `fsdp` / `bf16` / `true` / `true` |

\* `configs/pilot_150m.yaml` header comment (`~153M`) reflects the pre-upgrade baseline before `use_mtp` and `use_gated_attn` were promoted (`153.2M -> 161.9M`, see [`docs/ABLATION_RESULTS.md`](docs/ABLATION_RESULTS.md)).  
\*\* `configs/prod_1b.yaml` `vocab_size` was aligned from `32,000` (`1,018.8M` params) to `50,304` (`1,103.1M` params) to match `tokenizers/looped_50k/tokenizer.json` (see [`docs/HPC_PREFLIGHT.md`](docs/HPC_PREFLIGHT.md)).

---

## Experimental Results & Engineering Highlights

All numbers below are from local verification runs (primarily a single 6 GB consumer GPU and a 16-core CPU) recorded in `docs/`. Pretraining runs on the reference multi-GPU setup (3 GPUs × 80 GB) have not yet executed; numbers in the scaling section are analytical estimates calibrated against local GPU measurements.

### 1. WikiText-103 Controlled Ablations ([`docs/ABLATION_RESULTS.md`](docs/ABLATION_RESULTS.md))

Conditions: single 6 GB consumer GPU, `2-4-2`, `d_model=256`, `vocab_size=50304` (GPT-2 BPE), `tie_word_embeddings=True`, `r_min=2`, `r_max=32`, `r_mean=12.0`, `k_bptt=8`, `aux_w=0.1`, `bf16` + module-level `torch.compile`, `2,048,000` tokens (`500` steps, `B=8`, `ga=2`, `T=256`), `seed=42`. All 8 runs logged `0` training recompiles and `0` contraction warnings.

| Run | Params | `ppl r=32` | Depth Gain (`r4 - r32`) | Extrap (`r64 - r32`) | Throughput (tok/s) | Peak VRAM (MB) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | 18,815,232 | 638.51 | +2.05 | +0.01 | 14,023 | 2,648.0 | Baseline |
| `qk_norm` | 18,816,256 | 639.93 | +2.59 | -0.05 | 13,543 | 2,706.9 | Promoted with Muon |
| `gated_attn` | 18,823,424 | 628.49 | +3.53 | +0.01 | 13,269 | 2,686.8 | Keep (`-10.02` PPL) |
| `stateloop` | 18,914,176 | 646.46 | +3.06 | -0.01 | 13,260 | 2,698.4 | Opt-in / disabled (`+7.95` PPL) |
| `mtp` | 19,672,320 | 592.15 | +3.67 | -0.06 | 10,872 | 3,474.7 | Keep (`-46.36` PPL)* |
| `muon` | 18,815,232 | 598.26 | +6.94 | +0.01 | 13,407 | 2,625.4 | Keep (`-40.25` PPL, 3.4x depth gain) |
| `combined_winners` | 19,681,536 | 546.21 | +5.14 | +0.03 | 10,293 | 3,488.6 | Superseded (`-92.30` PPL) |
| `combined_plus_qknorm` | 19,682,688 | **509.58** | +2.51 | -0.00 | 10,018 | 3,549.0 | **Promoted (`-128.93` PPL / `-20.2%`)** |

\* At `d=256`, MTP's extra `lm_head` projection adds ~22.5% step time; benchmarked at `pilot_150m` dimensions (`d=768, core=6, r=16, k_bptt=8, V=50304, B=1, T=512`), MTP step overhead drops to `+6.1%` (`424.5 -> 450.5 ms`) with `0%` inference overhead. Adding `qk_norm` to `gated_attn + mtp + muon` reduced PPL by an extra `-36.63` (`546.21 -> 509.58`).

### 2. 15-Iteration Optimization Hill-Climb ([`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md))

Starting from `combined_plus_qknorm` on the same WikiText-103 2M-token benchmark (`83d1d69 -> f7bafe1`), 15 iterations produced 8 kept wins and 7 clean reverts (`0` recompiles, `0` contraction warnings):

| Metric | Before (`83d1d69`) | After (`f7bafe1`) | Delta |
| --- | ---: | ---: | ---: |
| `val_ppl_r32` | 509.58 | **374.60** | **-134.98 (-26.5%)** |
| `r64 - r32` extrapolation | -0.00 | -0.0252 | improved |
| Train throughput | 10,018 tok/s | **12,827 tok/s** | **+28.0%** |
| Peak training VRAM | 3,549.0 MB | **1,489.7 MB** | **-2,059.3 MB (-58.0%)** |
| CDB throughput (`bench_cdb --verify`) | 1,586.78 tok/s | **2,078.57 tok/s** | **+31.0%** (`acc=1.0000`, `padded=0`) |

Primary kept wins: Core `SandwichNorm.norm_post.weight = 0.02 / sqrt(2 * core_layers)` (`509.58 -> 392.90` PPL), Muon RMS scale `0.2 -> 0.5 * sqrt(max(r, c))` (`392.90 -> 376.68` PPL), Triton in-place chunked `lm_head + CE` (`-2,020.3 MB` VRAM, `+24.6%` tok/s), identity-contractive adapter `[0.5*I, 0.5*I]` (`377.08 -> 374.80` PPL), `CopyOnExitCache.reset()` `v_scratch.zero_()` fix, FSDP Muon empty-shard/bf16 hardening, native SDPA `enable_gqa`, and CDB `active_prev_log_p` caching (`1.38x` KL step at `V=50304`).

### 3. Five-Track Systems Optimization & Reliability Hardening ([`docs/SWARM_OPT_LOG.md`](docs/SWARM_OPT_LOG.md))

Measured on a single 6 GB consumer GPU (`PyTorch 2.16.0+cu132`, `Triton 3.9.0`, `Python 3.12.16`) under zero-math-drift parity; verified by `128 passed, 0 failed` (`148.84s`, `0` `recompile_limit` warnings):

| Track | Key Changes | Measured Outcome |
| --- | --- | --- |
| `compile-triton` | RoPE `ensure_capacity` outside compiled blocks; skip `position_ids.max().item()` while compiling; lossless `bf16 -> fp32` widening in `core_step_stateful`/`MTPHead` + constant `layer_idx=0` when uncached | 2D `position_ids` (`sft_pos2d`): `14 -> 0` graph breaks, `23 -> 5` graphs, `+8.95%` tok/s (`4,192 -> 4,568`), `-30.7 MB` VRAM; eliminated `recompile_limit(8)` eager fallback under `fp32` master + `autocast(bf16)` |
| `hotloop-optim` | Deferred `.item()`/`asst_frac` across `grad_accum`; bucketed `_foreach_add_` + `_fused_adamw_` in `HybridMuonAdamW`; NS5 row-major ping-pong scratch + `all_gather_into_tensor` | Non-logging GPU syncs: `13 -> 1` (`train.py ga=4`, `-92.3%`), `2 -> 1` (`sft.py`, `-50%`); AdamW group `2.85x` (`20.01 -> 7.03 ms`, `0` allocs), total Muon+AdamW `-13.4%`; NS5 allocs `-42.9%` (`0.00e+00` diff) |
| `dataloader-io` | Single pinned `uint16`/`uint32` host buffer + 1x async DMA + GPU `.to(torch.long)` in `MemmapShardDataset`; ChatML boundary cache + Rayon `encode_batch(chunk=64)`; pinned `(2, B, T)` `SFTBatchLoader` | Memmap fetch: `3.11x–3.82x` (`pilot_150m`), `1.54x–2.15x` (`prod_1b`), `8x` fewer PCIe bytes; `pack_chat_examples`: `4.64x` (`83.37 -> 17.98 ms`); `SFTBatchLoader`: `3.90x` (`11.15 -> 2.86 ms/batch`), resume skip `4.46x` |
| `cdb-serving` | Reuse `coda` probe logits on exit; CPU-mirrored CDB metadata; zero-copy `B=1, q=1` `RecycledFinalStateCache` slice view (`mask=None`); incremental UTF-8 decode & 1-sync `top_p` | `RecycledFinalStateCache.update`: `2.01x` (`59.97 -> 29.90 us/call`); `bench_cdb`: `1.36x` (`1,781.8 -> 2,429.3 tok/s`, `3.29x` vs fixed `r=32` baseline*, `acc=1.0000`); serving decode `V=50304`: `1.50x–1.71x` (`47.7 -> 81.7` / `91.3 -> 136.5 tok/s`) |
| `reliability` | Atomic fsynced checkpoint swap with `.old_step_*` rollback; `check_checkpoint_finite`; `NonFiniteTracker`; strict RFC 8259 JSON telemetry; `prod_1b` `checkpoint_interval: 1000 -> 100` | Verified by `tests/test_opt_hpc.py` (6/6), `tests/test_preemption.py` (4/4), and `launch_hpc.sh --dry-run` across `pilot`, `prod`, and `sft` |

\* **CDB benchmark caveats**: The `3.29x` historical speedup (and the fresh `2.76x` run after hardening `scripts/bench_cdb.py --verify`: fixed `r=32` `817.51 tok/s` vs CDB `2,253.10 tok/s`, mean depth `5.28` — easy `2.06`, hard `8.49`, `acc=1.0000`, `0` padded core slots, `CopyOnExitCache` multi-pos `seq_len=6` `max_diff=0.000000`, `committed_kv_ok=True`) compares adaptive CDB against a **fixed-depth `r_max=32` baseline** on a synthetic 50/50 easy/hard (`tok % 16` / `16 + tok % 16`) workload that is **solvable at fixed depth `r=2`** (evaluating `position=0` throughput; multi-position `commit_exit` integrity is verified separately). It demonstrates adaptive-batching mechanics and savings relative to `r_max`, not a speedup relative to the minimum fixed depth required for the task. In dense `eval_adapter.py` loglikelihood CDB sweeps, `get_eval_stats()` reports both exit depth (`mean_depth` / `mean_exit_depth`) and actual executed Core steps (`mean_executed_steps` / `total_executed_steps` / `total_batch_executed_steps`).

### 4. Synthetic Reasoning Depth, KV-Cache Audit & Core-Bypass Findings ([`docs/REASONING_DEPTH_REPORT.md`](docs/REASONING_DEPTH_REPORT.md))

Conditions: `2-4-2`, `d_model=256`, `vocab_size=256` (`6.08M` params), `use_qk_norm=True`, `use_gated_attn=True`, `use_mtp=False`, Muon, `bf16`, blind-input `loss_mode="trace"` (no intermediate states in `input_ids`; accuracy evaluated on final `ANS` token).

- **`Z_16` Bijective Modular Chain** (8 non-commuting ops, trained on `k in [2, 12]`, `r_mean=12`): reached `100.0%` ID accuracy (`r=12`, 3,500 steps) and extrapolated monotonically with extra loops on OOD chain lengths (`+25.3 pp` average OOD gain for `r >= 32` vs `r <= 8`):
  - `k=16` (OOD): `12.9% (r=4) -> 98.4% (r=8) -> 98.0% (r=64)` (`+85.5 pp`)
  - `k=24` (2x OOD): `5.9% (r=4) -> 14.1% (r=8) -> 69.5% (r=16, 32) -> 68.8% (r=64)` (`+63.6 pp`)
  - `k=32` (2.7x OOD): `6.2% (r=4) -> 5.5% (r=8) -> 18.0% (r=16) -> 27.0% (r=32) -> 25.0% (r=64)` (`+21.5 pp`)
- **Halting Probe Lock (`coda` vs `logit_lens`)**: On `Z_16` (`tau=5e-4, r_max=64`), `ContinuousDepthBatcher` with `halting_probe="coda"` allocated `5.3x` more loops to hard OOD chains (`2.17` on `k=4` vs `11.59` on `k=24`), while raw `logit_lens` was inverted (`37.98` vs `34.42`) and burned `8.2x–12x` more Core steps. Locking `halting_probe="coda"` as default yielded `2,776.12 tok/s` (`3.25x` vs fixed `r=32`, `acc=1.0000`, `0` padded slots) in `scripts/bench_cdb.py --verify` (same synthetic `r_max=32` caveat as above*).
- **Multi-Hop KV-Cache Caveat**: On `Z_16`, `RecycledFinalStateCache` and `CopyOnExitCache` matched `ExactDepthCache` at `100.0%` on `k=8, 16` (`max_prob_diff <= 0.0050`), but degraded on 2x OOD `k=24` before fixed-point convergence (`-6.25%` at `r=16`, `-3.12%` at `r=32`, narrowing to `-1.56%` at `r=64`, flagged as `KV_CACHE_DEGRADATION_WARNING`). Identical `CopyOnExit` and `Recycled` outputs isolate the drift to overwriting Core K/V before convergence rather than a scratch-buffer bug.
- **Pointer Chasing & Core-Bypass Ablations**: On `N=32` random-derangement pointer chasing with unary `[HOP_ID]*k`, 1-hop induction warmup hit `100.0%`, while `k >= 2` stalled at `9.90%` ID accuracy (`core.norm_post=0.0321` vs `0.1765` on `Z_16`). Ablating `1-6-1` (eliminating the `r=0` `hop1` shortcut `82.8% -> 3.9%`) and `core_norm_post` init/LR scaling (`init` up to `0.10`, `lr_mult` up to `4x`) showed `hop2..k` stayed at chance while `1-6-1` (`+4.69` PPL) and `init >= 0.05` (`+2.74` to `+10.49` PPL) regressed WikiText-103. Production configs therefore keep `2-6-2` / `4-6-4` and `core_norm_post_init_scale=0.02`, `core_norm_post_lr_mult=1.0` (with both knobs retained opt-in).

### 5. Custom Tokenizer (`looped_50k`) ([`docs/TOKENIZER_OPT_LOG.md`](docs/TOKENIZER_OPT_LOG.md))

Trained on 1.00 GB (`165,397` docs; 55% FineWeb-Edu, 25% code, 15% FineMath, 5% OpenR1-Math) with `vocab_size=50,304` and locked special IDs `0..5` (`<|endoftext|>`, `<|pad|>`, `<|im_start|>`, `<|im_end|>`, `<|think|>`, `<|/think|>`).

Controlled 60 MB ablation eval (`abl2_latex`, 8.06 MB strictly held-out slices across 4 domains):

| Tokenizer | Vocab | Weighted B/tok (Δ vs `gpt2`) | Digit Purity | Ind4 / Ind8 | Core Op (std/ctx) | LaTeX (std/inl) | Non-Digit Math B/tok | Non-Digit Think B/tok | Pure-LaTeX Display tok |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `gpt2` | 50,257 | 3.737 (+0.0%) | 6.2% (6/96) | 4 / 8 | 1.38 / 1.20 | 2.25 / 2.25 | 3.424 | 3.163 | 104 |
| `cl100k_base` | 100,277 | 4.245 (+13.6%) | 14.6% (14/96) | 1 / 1 | 1.00 / 1.00 | 2.00 / 2.00 | 3.622 | 3.291 | 98 |
| **`looped_50k` (`abl2_latex`)** | **50,304** | **3.997 (+7.0%)** | **100.0% (96/96)** | **1 / 1** | **1.00 / 1.00** | **1.00 / 1.00** | **3.725** | **3.418** | **94** |

Throughput (16 CPU cores, `--encode-batch-size 1024`): `encode_batch` achieved `5.26x` in microbench (`4.73M tok/s`) and `2.56x` end-to-end in `scripts/prepare_data.py` (`1.86M tok/s`, SHA-256 bit-identical across all 5 output shards).

---

## Installation & Quickstart

### Prerequisites & Install

Requires Python 3.10+ and PyTorch 2.5+ (required for native SDPA `enable_gqa`; CUDA GPU recommended for Triton chunked CE, `bf16` `torch.compile`, and FSDP).

```bash
python -m venv .venv
source .venv/bin/activate

# Core + pytest
pip install -e ".[dev]"

# Optional: add lm-eval for scripts/eval_sweep.py
pip install -e ".[dev,eval]"
```

Streaming HuggingFace datasets via `hf:...` specs (`scripts/prepare_data.py`, `scripts/train_tokenizer.py`, `scripts/sft.py`) lazily imports `datasets` (and `pyarrow` for Parquet); install them if preparing data from HuggingFace Hub.

### Run the Test Suite

There are 171 core tests across 24 files in `tests/` (plus 78 Pass 1 audit regression tests in `tests/test_audit_p1_*.py` = 249 pre-Pass-2 baseline, plus Pass 2 audit suites in `tests/test_audit_p2_*.py`). CUDA-only and optional `lm-eval` tests skip automatically when unavailable.

```bash
# Full suite (runs CUDA/FSDP/compile tests on GPU when available)
pytest

# CPU-only run
CUDA_VISIBLE_DEVICES="" pytest
```

### Tiny Debug Training

`configs/tiny_debug.yaml` sets `distributed_strategy: "ddp"`; pass `--strategy single` for a direct single-process smoke run (synthetic random data is used when `--data-dir` is omitted):

```bash
python scripts/train.py \
  --config configs/tiny_debug.yaml \
  --strategy single \
  --output-dir checkpoints/tiny_debug
```

### Tokenizer & Data Preparation

The trained `looped_50k` tokenizer is committed at [`tokenizers/looped_50k/tokenizer.json`](tokenizers/looped_50k/tokenizer.json). To retrain or customize it:

```bash
python scripts/train_tokenizer.py \
  --config configs/data_pilot_mix.yaml \
  --output-dir tokenizers/custom_50k
```

To validate [`configs/data_pilot_mix.yaml`](configs/data_pilot_mix.yaml) offline (no downloads) and build uint16 memmap shards with 13-gram benchmark decontamination (`arc_challenge`, `hellaswag`, `gsm8k`):

```bash
python scripts/prepare_data.py --config configs/data_pilot_mix.yaml --validate-config
python scripts/prepare_data.py --config configs/data_pilot_mix.yaml
```

> **Note:** `bigcode/starcoderdata` in `configs/data_pilot_mix.yaml` is a gated HuggingFace dataset and requires `HF_TOKEN` with approved access. For ungated local testing, `bigcode/the-stack-smol-xl` was used as a drop-in substitute (see [`docs/TOKENIZER_OPT_LOG.md`](docs/TOKENIZER_OPT_LOG.md)). Local `.txt`, `.jsonl`, `.jsonl.gz`, and `.parquet` inputs are also supported via `--input` or repeatable `--domain name=path:weight`.

### ChatML Supervised Fine-Tuning (SFT)

```bash
python scripts/sft.py \
  --config configs/sft_general.yaml \
  --init-from checkpoints/pilot_150m \
  --output-dir runs/sft_general \
  --strategy single
```

`scripts/sft.py` accepts `model.safetensors`, a `save_pretrained` directory, a DCP `step_XXXXXXXX` directory, or `model_optim.pt` for `--init-from`. For local offline JSONL datasets, override the HuggingFace mix with `--train-jsonl` and `--val-jsonl`. Packing is enabled by default (`--no-packing` to pad), MTP is disabled by default (`--enable-mtp` to keep it active), and `--no-compile` disables `torch.compile`.

### Evaluation

```bash
# Test-time depth scaling on synthetic repeating-prefix batches (no external data required)
python scripts/eval_scaling.py \
  --checkpoint checkpoints/tiny_debug \
  --depths 1,2,4,8,16,32,64

# Fixed-depth + CDB Pareto sweep via lm-eval (writes sweep_results.json and pareto_report.md)
python scripts/eval_sweep.py \
  --checkpoint checkpoints/pilot_150m \
  --tokenizer hf:tokenizers/looped_50k/tokenizer.json \
  --tasks arc_challenge,hellaswag,gsm8k \
  --depths 4,8,16,32 \
  --include-cdb --cdb-taus 5e-4,1e-3 --r-max 32 \
  --output-dir eval_results
```

The `lm-eval` adapter registers `@register_model("looped_tf")` in [`src/looped_tf/eval_adapter.py`](src/looped_tf/eval_adapter.py) and supports fixed-depth and `halting_mode=cdb` runs with `recycled` or `copy_on_exit` KV caches and `coda` or `logit_lens` halting probes.

### Serving & CDB Benchmarking

```bash
# Interactive CLI chat (/reset, /stats, /quit) with per-token exit depth display
python scripts/serve.py \
  --checkpoint checkpoints/sft_general \
  --mode cli \
  --show-depth

# OpenAI-compatible HTTP/SSE server (GET /health, POST /v1/chat/completions)
python scripts/serve.py \
  --checkpoint checkpoints/sft_general \
  --mode http \
  --host 127.0.0.1 \
  --port 8000

# Benchmark ContinuousDepthBatcher vs fixed-depth r_max + CopyOnExitCache parity
python scripts/bench_cdb.py --verify
```

---

## Scaling & Multi-GPU Distributed Training

Full pre-flight analysis and preemption drill results are documented in [`docs/HPC_PREFLIGHT.md`](docs/HPC_PREFLIGHT.md).

### Analytical VRAM & Runtime Estimates (`scripts/calc_hpc_batch.py`)

Modeled for a reference multi-GPU setup of 3 GPUs × 80 GB under FSDP1 `FULL_SHARD`, `bfloat16`, Core activation checkpointing, `k_bptt=8`, Triton chunked CE (`chunk_size=1024`), `no_sync()` gradient accumulation, `2.5 GiB + 12%` allocator/runtime overhead, and `2,980,000,271` training tokens (`data/pilot_mix_shards`) at 35% MFU (computed in GiB, labeled GB by the script):

| Config | Unique Params | `mb` / `ga` / `seq` | Global Batch (tok/step) | Total Steps | Est. Peak VRAM / GPU | Free Headroom | Next `2x mb` VRAM | Est. Wall Time (35% MFU) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `configs/pilot_150m.yaml` | 161.9M | `32` / `3` / `2048` | 589,824 | 5,053 | **48.69 GB** | 31.31 GB | 93.03 GB (OOM) | 13.4 h |
| `configs/prod_1b.yaml` | 1,103.1M | `4` / `24` / `4096` | 1,179,648 | 2,527 | **60.55 GB** | 19.45 GB | 109.07 GB (OOM) | 132.9 h |

### Launch & Verification Commands

```bash
# Recompute the analytical VRAM breakdown for your GPU count / per-GPU memory
# (the table above uses --world-size 3 --gpu-vram-gb 80)
python scripts/calc_hpc_batch.py --world-size <num_gpus> --gpu-vram-gb <gpu_vram_gb>

# NPROC_PER_NODE sets the number of GPUs (default 3). The configs' micro-batch / grad_accum
# are sized for 3 GPUs, so global tokens/step scale with this value; adjust grad_accum to match.

# Validate pre-flight artifacts (data_dir/meta.json, tokenizer, config) without launching
NPROC_PER_NODE=<num_gpus> ./scripts/launch_hpc.sh pilot --dry-run

# Launch multi-GPU FSDP training on the available GPUs (auto-resumes via --resume auto on restart)
NPROC_PER_NODE=<num_gpus> ./scripts/launch_hpc.sh pilot
NPROC_PER_NODE=<num_gpus> ./scripts/launch_hpc.sh prod
NPROC_PER_NODE=<num_gpus> ./scripts/launch_hpc.sh sft checkpoints/pilot_150m

# Verify 2-GPU FSDP + DCP checkpoint/resume end-to-end (exits 0 with [SKIP] if <2 GPUs)
./scripts/verify_multigpu_fsdp.sh
```

### Preemption Auto-Resume & Artifact Boundaries

- **Preemption handling**: [`scripts/launch_hpc.sh`](scripts/launch_hpc.sh) sets `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=4`, and `TOKENIZERS_PARALLELISM=false`, injects `--resume auto`, and handles `TERM`/`USR1` by creating `LOOPED_TF_PREEMPT_FILE` and signaling `torchrun` worker PIDs directly with `SIGUSR1` (grace period `PREEMPT_GRACE_SECONDS=300`, preserving exit `0` when `LOOPED_TF_PREEMPT_DONE_FILE` is written). Inside `train.py` and `sft.py`, `PreemptionSignalHandler` synchronizes preemption across ranks via `all_reduce(MAX)`, writes an atomic fsynced checkpoint (with `.old_step_*` rollback and `NonFiniteCheckpointError` weight checks), flushes `metrics.jsonl`, and exits `0`. Local `SIGTERM` + `--resume auto` drills verified `|Δloss| = 0.000e+00` (`tests/test_preemption.py`).
- **Committed vs. generated files (`.gitignore`)**: Tracked in git are `src/`, `scripts/`, `configs/`, `tests/`, `docs/`, `ablation_runs/` (JSON/Markdown summaries), and `tokenizers/looped_50k/{tokenizer.json,tokenizer_meta.json}`. Local virtual environments (`.venv/`), tokenized dataset shards and decontamination indexes (`data/`), model checkpoints (`checkpoints/`), SFT outputs (`runs/`), caches, and `/tmp/` are gitignored and generated locally.

---

## Repository Layout & Documentation Index

```text
.
├── configs/                 # Model, pretraining, data-mix, and SFT YAML configs
├── docs/                    # Architecture dossier, ablations, optimization, tokenizer & pre-flight logs
├── scripts/                 # Training, SFT, data prep, tokenizer, eval, serving & multi-GPU launchers
├── src/looped_tf/           # Core Python package (model, halting, kv_cache, optim, checkpoint, data, eval)
├── tests/                   # 171 core + 78 Pass-1 audit (249 pre-Pass-2) + Pass-2 audit pytest tests
├── tokenizers/looped_50k/   # Committed 50,304-vocab ByteLevel BPE tokenizer + metadata
├── ablation_runs/           # Recorded JSON/Markdown outputs from controlled local ablations
├── AGENTS.md                # Detailed engineering manual, invariants, commands, and footguns
├── LICENSE                  # MIT + NO CLAUDE License (MITNC-1.0)
└── pyproject.toml           # Package metadata and optional extras (dev, eval)
```

### Documentation Index

All documentation links use repository-relative paths:

| Document | Contents |
| --- | --- |
| [`docs/RESEARCH_DOSSIER.md`](docs/RESEARCH_DOSSIER.md) | 2025–2026 literature survey and systems-invariant evaluation of recurrent-depth and LLM upgrades |
| [`docs/ABLATION_RESULTS.md`](docs/ABLATION_RESULTS.md) | Controlled WikiText-103 ablation matrix (`qk_norm`, `gated_attn`, `stateloop`, `mtp`, `muon`, combined stack) |
| [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md) | 15-iteration optimization hill-climb (8 kept wins, 7 reverts) across quality, VRAM, throughput, and CDB |
| [`docs/REASONING_DEPTH_REPORT.md`](docs/REASONING_DEPTH_REPORT.md) | Synthetic `Z_16` modular chain & pointer chasing depth extrapolation, KV-cache audit, halting probe lock, and core-bypass ablations |
| [`docs/TOKENIZER_OPT_LOG.md`](docs/TOKENIZER_OPT_LOG.md) | `looped_50k` pre-tokenizer/mix ablations, non-digit compression vs `gpt2`/`cl100k_base`, and `encode_batch` throughput |
| [`docs/HPC_PREFLIGHT.md`](docs/HPC_PREFLIGHT.md) | Reference 3-GPU × 80 GB VRAM modeling, locked `pilot_150m` / `prod_1b` configs, and `SIGTERM` auto-resume verification |
| [`docs/SWARM_OPT_LOG.md`](docs/SWARM_OPT_LOG.md) | 5-track parallel optimization & reliability hardening log (compile/Triton, hotloop/Muon, dataloader, CDB/serving, checkpoint & telemetry safety) |
| [`AGENTS.md`](AGENTS.md) | Engineering manual for contributors and coding agents: codebase map, systems invariants, verified commands, and known footguns |

---

## License

This repository is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`), a source-available license (not OSI-approved open source). See [`LICENSE`](LICENSE) for full terms and exclusions.
