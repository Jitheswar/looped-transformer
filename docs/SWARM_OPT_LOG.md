# Swarm Optimization & HPC Hardening Log (`looped-transformer`)

Consolidated report from the 5-track parallel optimization & reliability swarm, independently verified and integrated by `@verifier`.

- **Hardware / Stack**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere GA107, 20 SMs), PyTorch `2.16.0+cu132`, Triton `3.9.0`, Python `3.12.16`.
- **Target Deployment**: 3× A100-80GB HPC node (`pilot_150m.yaml`, `prod_1b.yaml`, `sft_general.yaml`).
- **Invariants Enforced**:
  - **Strict Disjoint Ownership**: 16 modified tracked files + 5 new optimization test files (`tests/test_opt_*.py`) + this log; 0 cross-track collisions, 0 existing tests weakened.
  - **Zero Math Drift**: Frozen model dimensions, `vocab_size=50304`, `halting_probe="coda"`, `RecycledFinalStateCache` default, loss math, NS5 coefficients & `0.5*sqrt(max(r,c))` RMS scale, greedy/sampling math, ChatML masking, and shard ordering all preserved bit-exact / within strict parity tolerances (incl. `1e-4` 2-rank FSDP Muon parity).
  - **Benchmark-or-Revert**: Every kept change is backed by measured before/after benchmarks or a verified reliability/correctness bugfix; 12 speculative/underperforming experiments were rejected/reverted and documented below.

---

## Consolidated Before/After Summary Table

### A. Kept Performance Optimizations

| Track | Component / File | Change | Workload | Before | After | Speedup / Metric Delta |
| --- | --- | --- | --- | --- | --- | --- |
| **compile-triton** | `attention.py`, `model.py` | Pre-size RoPE cache outside compiled regions (`RotaryEmbedding.ensure_capacity`) & skip `position_ids.max().item()` when compiling | `sft_pos2d` (`V=50304, D=512, B=2, T=256`, `default`) | `14` warm / `1` eval graph breaks; `23` graphs; `4,192.4 tok/s`; `1,595.9 MB` | **`0` / `0` graph breaks; `5` graphs; `4,567.8 tok/s`; `1,565.2 MB`** | **+8.95% tok/s**, **-100% graph breaks**, **-78.3% graphs**, **-30.7 MB VRAM** |
| **compile-triton** | `model.py` | Lossless widening `s_in.to(s.dtype)` / `fused.to(h_prev.dtype)` + constant `layer_idx=0` when `kv_cache is None` | `train_no_pos` & `train_ckpt_on` (`fp32` master + `autocast(bf16)`, `use_mtp=True`) | Hit `recompile_limit(8)` -> eager fallback; `9` warm graphs; `16.2s` / `76.1s` compile | **`0` warnings; `7` warm graphs; `6.5s` / `22.4s` compile** | **Fixed eager fallback**, **-2 graphs**, **-9.7s / -53.7s compile time** |
| **hotloop-optim** | `scripts/train.py`, `scripts/sft.py` | Accumulate detached GPU loss tensors across `grad_accum` micro-steps; defer `.item()` & `asst_frac` to log/preemption steps | Non-logging training steps (CUDA sync debug mode) | `train.py (ga=4)`: `13` syncs/step; `sft.py`: `2` syncs/step | **`train.py`: `1` sync/step; `sft.py`: `1` sync/step** (`grad_norm` NaN check) | **-92.3% syncs** (`train.py`), **-50.0% syncs** (`sft.py`) |
| **hotloop-optim** | `src/looped_tf/optim.py` | Bucketed `torch._foreach_add_` + `torch._fused_adamw_` in `HybridMuonAdamW._step_adamw_group` (w/ CPU step migration) & `fused=True` in `make_adamw_optimizer` | 2-2-2 bf16 (`D=768, V=50304`) CUDA | `Hybrid` AdamW group: `20.01 ms`, `74` allocs; `Hybrid` total: `98.93 ms`; standalone `AdamW`: `33.92 ms` | **`7.03 ms`, `0` allocs; total `85.69 ms`; standalone `11.97 ms`** | **2.85x AdamW group**, **-13.4% total Muon+AdamW**, **2.83x standalone AdamW**, **-100% allocs** |
| **hotloop-optim** | `src/looped_tf/optim.py` | Row-major ping-pong scratch pool in `_newton_schulz_5` (scoped to `_step_muon_group`, 0 persistent VRAM) + contiguous `dist.all_gather_into_tensor` | NS5 CUDA (`(768,768)`, `(2560,768)`) & FSDP all-gather | `35.0` CUDA allocs/call; `world_size` `zeros_like` + `torch.cat` | **`20.0` CUDA allocs/call**; 1 contiguous `empty`, skip `cat` when balanced | **-42.9% CUDA allocs/call**, **bit-exact `0.00e+00` diff** |
| **dataloader-io** | `src/looped_tf/data.py` | Single pinned `uint16`/`uint32` host buf -> 1× async H2D DMA -> GPU lossless `.to(torch.long)` -> slice views | `data/pilot_mix_shards` (`pilot_150m` `mb=32, T=2048`; `prod_1b` `mb=4, T=4096`) | `pilot`: `0.115 ms` async / `0.187 ms` synced; `prod`: `0.037 ms` / `0.056 ms` | **`pilot`: `0.037 ms` / `0.049 ms`; `prod`: `0.024 ms` / `0.026 ms`** | **3.11x–3.82x (`pilot`)**, **1.54x–2.15x (`prod`)**, **8× fewer PCIe bytes**, **`<0.01%` A100 step** |
| **dataloader-io** | `src/looped_tf/chat_template.py` | `WeakKeyDictionary` boundary-token cache + batched Rust Rayon `encode_batch` (`encode_chunk_size=64`) + read-cursor compaction | 500 convs (`looped_50k`) | `encode_chat_tokens`: `83.27 ms`; `pack_chat_examples` (warm): `83.37 ms` | **`71.60 ms`; `17.98 ms`** | **1.16x (`encode_chat_tokens`)**, **4.64x (`pack_chat_examples`)**, bit-exact |
| **dataloader-io** | `src/looped_tf/sft_data.py` | Contiguous `(2, B, T)` pinned NumPy-filled buffer + 1× async DMA (`pin_memory=True` default) + alloc-free `load_state_dict` skip | `bs=4, seq=2048, packing=True` CUDA; skip 11 batches | `11.151 ms/batch` (`735 k tok/s`, blocking); resume skip: `117.23 ms` | **`2.858 ms/batch` (`2,866.5 k tok/s`, async); resume skip: `26.28 ms`** | **3.90x batch fetch**, **4.46x resume skip** |
| **cdb-serving** | `src/looped_tf/kv_cache.py` | `needs_commit` flag, identity-guarded `set_step_hint`, zero-copy `B=1,q=1` slice write/view + `mask=None`, ragged `q=1` fast write + cached mask, pre-alloc `_arange` | `RecycledFinalStateCache.update` (`B=1, V=50304`, bf16 CUDA) | `59.97 us/call` | **`29.90 us/call`** | **2.01x (-50.1%)**, `torch.equal` across `t=0..19` |
| **cdb-serving** | `src/looped_tf/halting.py`, `serving.py` | Reuse `coda` probe logits (remove duplicate `_flush_coda` & double `commit_exit`), CPU-mirrored scheduler metadata, exact `tau=0`/pre-`r_min` probe/KL skip, O(N) incremental UTF-8 decode, 1-sync `top_p` | `bench_cdb.py` (`N=512, B=64, K=16, r_max=32, tau=5e-4`) | `1,781.81 tok/s` (`287.35 ms`) | **`2,429.32 tok/s` (`210.76 ms`)** | **1.36x (+36.3%)** (`3.29x` vs fixed `r=32`), `acc=1.0000`, `pred/depth_match=1.0000` |
| **cdb-serving** | `halting.py`, `kv_cache.py`, `serving.py` | Combined CDB + KV + serving decode optimizations | Serving decode `V=50304` (`tau=0, r=4, new=64` / `tau=10, r=8, new=256`); Batched CDB `V=50304` (`tau=0` / `tau=10`) | `47.72` / `91.27 tok/s`; Batched `797.21` / `1,397.13 tok/s` | **`81.71` / `136.47 tok/s`; Batched `1,489.74` / `1,969.30 tok/s`** | **1.71x (+71.2%) / 1.50x (+49.5%)** decode; **1.87x (+86.9%) / 1.41x (+41.0%)** batched |

### B. Verified Reliability & Correctness Bugfixes

| Track | Component / File | Issue Found | Fix & Verification |
| --- | --- | --- | --- |
| **hpc-reliability** | `src/looped_tf/checkpoint.py` | `torch.save`/`meta.json` lacked `fsync`; `shutil.rmtree(ckpt_dir)` ran *before* `os.replace` (data-loss window); failed writes left `.tmp_step_*`; NaN/Inf weights silently persisted; 0-byte/empty-`dcp` dirs treated as valid; `latest.txt` lacked corrupt/traversal guards | Added `_atomic_torch_save`, `_write_text_fsynced`, `_fsync_dir`, `.old_step_*` backup swap with rollback, `ENOSPC`/error cleanup, FSDP-safe `check_checkpoint_finite` (`NonFiniteCheckpointError`, default `check_finite=True`), strict `_is_valid_checkpoint_dir`, valid-only pruning. Verified by `tests/test_opt_hpc.py`. |
| **hpc-reliability** | `src/looped_tf/telemetry.py` | No NaN/Inf skip/abort tracker or alert helper; `json.dumps` emitted non-standard bare `NaN`/`Infinity`; `OSError` during telemetry write/flush could crash training | Added `NonFiniteTracker`, `StepHealth`, `sanitize_json_value`, fsynced `TelemetryLogger.log_alert`, strict RFC 8259 `allow_nan=False`, `OSError`-resilient write/flush/close. Verified by `tests/test_opt_hpc.py`. |
| **hotloop-optim** | `scripts/train.py`, `scripts/sft.py` | NaN/Inf gradients could poison weights and overwrite `model.safetensors`; `sft.py` allowed non-RFC-8259 JSON | Wired `NonFiniteTracker` (using already-reduced `grad_norm`, 0 extra collectives), `NonFiniteCheckpointError` guards on periodic/final saves, gated `save_pretrained` on `not preempted_stop and not nan_abort`, RFC 8259 JSON in `sft.py`. Verified by `tests/test_opt_hotloop.py`. |
| **hpc-reliability** | `configs/prod_1b.yaml` | `checkpoint_interval: 1000` exposed ≈56h of uncheckpointed 1B training work between saves | Lowered to `checkpoint_interval: 100` (≈5.6h max loss; bounded by `keep_last_n: 3`; zero math drift). |
| **hpc-reliability** | `scripts/launch_hpc.sh`, `.gitignore` | Hardcoded `data/pilot_mix_shards/meta.json` even in `sft` mode or custom `--data-dir`; missing `TOKENIZERS_PARALLELISM=false`; unguarded empty-array expansion; `runs/` missing from `.gitignore` | Parsed `--data-dir`, skipped `meta.json` in `sft` mode, added `TOKENIZERS_PARALLELISM=false` (kept `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=4`), added `runs/` to `.gitignore`. Verified by 3× `--dry-run`, `git check-ignore`, `test_opt_hpc.py`. |
| **dataloader-io** | `src/looped_tf/sft_data.py` | `SFTBatchLoader.next_batch` passed `non_blocking=True` on *unpinned* pageable CPU tensors (silently blocking H2D) | Added `pin_memory: bool = True` default with contiguous `(2, B, T)` pinned host buffer. Verified by `tests/test_opt_dataloader.py`. |
| **compile-triton** | `src/looped_tf/model.py` | `torch._dynamo hit config.recompile_limit (8)` silently fell back to eager in `fp32` master + `autocast(bf16)` training/eval | Eliminated `bf16`/`fp32` graph doubling via lossless widening in `core_step_stateful` and `MTPHead.forward`. Verified 0 warnings across full 128-test suite. |
| **hotloop-optim** (caught by **dataloader-io**) | `src/looped_tf/optim.py` | Initial draft of `torch._fused_adamw_` omitted caller-side `state_steps` increment (`1 - beta1**0 = 0` -> NaN on step 1) | Added `torch._foreach_add_(steps, 1.0)` before `torch._fused_adamw_`. Caught cross-track in `#12`, fixed in `#13`, verified by 128/128 pytest pass. |

### C. Reverted / Rejected Experiments (Benchmark-or-Revert)

| Track | Experiment | Measured Outcome | Decision |
| --- | --- | --- | --- |
| **compile-triton** | `tl.math.exp2` / `tl.math.log2` in Triton `_ce_inplace_fwd_bwd_kernel` | Identical BW (`163.5` vs `163.4 GB/s`, `1.891 ms` — 100% memory-bound), higher regs (`40` vs `36`) | **Rejected** |
| **compile-triton** | `BLOCK_SIZE=8192/16384` or `num_warps=4/16` in Triton CE kernel | Identical RTX 3050 BW (`163.1–164.1 GB/s`), lower A100 warp occupancy (`25%–75%` vs `87.5%`) | **Rejected** (kept `BS=4096, w=8`) |
| **compile-triton** | `compile_mode="max-autotune-no-cudagraphs"` as default | 3.4×–4.7× slower compile (`22.4s`/`76.1s` vs `6.5s`/`16.2s`), identical tok/s (`3,932.3` vs `3,930.5`) on 20-SM RTX 3050 | **Rejected as default** (keep `"default"`; optional A100 benchmark) |
| **hotloop-optim** | NS5 prealloc with `.contiguous()` on transposed `(2560, 768)` | Slower (`2.406 -> 2.431 ms`), `max_diff=1.95e-03` (cuBLAS layout drift) | **Rejected** (replaced with bit-exact row-major ping-pong) |
| **hotloop-optim** | NS5 prealloc swapping column-major `x` into `out=` | +5.0% slower (`2.406 -> 2.527 ms`), `max_diff=1.46e-03` | **Rejected** |
| **dataloader-io** | 4-slot pinned `uint16` ring buffer + `torch.cuda.Event` sync in `MemmapShardDataset` | No measurable gain (`0.037` vs `0.036 ms` async; `0.028` vs `0.023 ms` on `prod_1b`) — PyTorch caching host allocator already reuses pinned memory | **Not adopted** |
| **dataloader-io** | Multi-worker `DataLoader` (`nw=2/4, persistent_workers=True`) as `train.py` default | 3.9×–5.0× slower on local NVMe (`0.212–0.275 ms` vs `0.055 ms` direct memmap) due to IPC overhead | **Not adopted** (kept direct `MemmapShardDataset`) |
| **dataloader-io** | Per-conversation `encode_batch` in `chat_template.py` | Slower (`81.30 ms` vs `71.65 ms` cached single `encode`; 2–3 strings too small for Rayon dispatch) | **Not adopted** (used cross-conv `encode_chunk_size=64`) |
| **dataloader-io** | Manual `bisect` replacing `rng.choices` in `iter_weighted_chat_mixture` | `~0.8%` of profile time, risks RNG perturbation | **Skipped** |
| **cdb-serving** | Pre-allocated all-True boolean mask buffer (`mask=true_buf`) for `B=1, q=1` | -10.4% slower (`84.08` vs `93.81 tok/s`) because non-`None` bool mask disables fast unmasked SDPA kernel | **Rejected** (kept `mask=None`, `0.0` fp32 diff) |
| **cdb-serving** | Batched prompt prefill inside `CDBStreamingEngine.stream_token_ids` | Would break bit-exact per-token CDB greedy parity (`test_streaming_matches_non_streaming_cdb_greedy`) due to RNG draw count & GEMM-vs-GEMV rounding | **Not adopted** |
| **cdb-serving** | `torch.compile` / refactors in `scripts/serve.py` | Thin CLI/HTTP wrapper with no hot-path tensor overhead | **Not adopted** |

---

## Integrator Gate Verification (`@verifier`)

1. **Full Test Suite** (`flock /tmp/looped_tf_gpu.lock .venv/bin/pytest -v --tb=short`):
   - **Result**: **`128 passed, 0 failed`** in `148.84s` (`0` `recompile_limit` warnings).
   - **Explicitly confirmed core suites**:
     - `tests/test_preemption.py`: `4/4` passed
     - `tests/test_sft.py`: `8/8` passed
     - `tests/test_serve.py`: `3/3` passed
     - `tests/test_hpc_preflight.py`: `4/4` passed
   - **New optimization & reliability suites (+35 tests)**:
     - `tests/test_opt_compile.py`: `4/4` passed
     - `tests/test_opt_dataloader.py`: `6/6` passed
     - `tests/test_opt_hotloop.py`: `8/8` passed
     - `tests/test_opt_hpc.py`: `6/6` passed
     - `tests/test_opt_serving.py`: `11/11` passed
2. **HPC Launch Dry-Runs** (`bash scripts/launch_hpc.sh <mode> --dry-run`):
   - `pilot`: **OK** (`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`, `torchrun --standalone --nproc_per_node=3 scripts/train.py --config configs/pilot_150m.yaml --output-dir checkpoints/pilot_150m --resume auto`)
   - `prod`: **OK** (`... scripts/train.py --config configs/prod_1b.yaml --output-dir checkpoints/prod_1b --resume auto`)
   - `sft configs/pilot_150m.yaml`: **OK** (`... scripts/sft.py --config configs/sft_general.yaml --init-from configs/pilot_150m.yaml --output-dir checkpoints/sft_general --resume auto`)
3. **Git Hygiene & Disjoint Ownership**:
   - `git check-ignore -v data/pilot_mix_shards/ runs/`: both ignored (`.gitignore:2:data/`, `.gitignore:4:runs/`).
   - `git ls-files tokenizers/looped_50k/`: 2 files tracked (`tokenizer.json`, `tokenizer_meta.json`).
   - `git diff --stat`: `16 files changed, 1523 insertions(+), 345 deletions(-)` — 100% within disjoint ownership map.

### Important Config Audit Flag for User Before HPC Launch (Unmodified — Would Alter LR Schedule)
- `configs/pilot_150m.yaml`: `warmup_steps: 2000` is **39.6%** of `total_steps: 5053`.
- `configs/prod_1b.yaml`: `warmup_steps: 2000` is **79.1%** of `total_steps: 2527`.
- Left unmodified under the Zero Math Drift rule; recommend lowering `warmup_steps` to ~2–5% of `total_steps` before launching full pretraining runs.

---

## Detailed Per-Track Reports

### Track 1: Compile & Triton (`compile-triton`)
- **Files**: `src/looped_tf/attention.py` (`+20/-1`), `src/looped_tf/model.py` (`+38/-5`), `tests/test_opt_compile.py` (new, 4 tests). `src/looped_tf/blocks.py` audited and left untouched (preserves `type(block) is TransformerBlock` for FSDP `ModuleWrapPolicy`).
- **Root Causes (`TORCH_LOGS="graph_breaks,recompiles"`)**:
  1. `attention.py:56` (`RotaryEmbedding.get_cos_sin`): `position_ids.max().item()` caused **14 Dynamo graph breaks (`gb0124`)**, **23 unique graphs**, and per-layer syncs when `position_ids` was passed (`sft_pos2d`). Fixed via `ensure_capacity(...)` outside compiled regions + `not torch.compiler.is_compiling()` guard -> `0` graph breaks, `5` graphs, **+8.95% tok/s**, **-30.7 MB VRAM**.
  2. `blocks.py:72` `recompile_limit (8)` eager fallback under `fp32` master + `autocast(bf16)`: `adapter` / `mtp_head.proj` emitted `bf16` while `RMSNorm`/`SandwichNorm` emitted `fp32`, doubling `TransformerBlock.forward` graphs. Fixed with lossless widening `s_in.to(s.dtype)` / `fused.to(h_prev.dtype)` (no-op when `model.to(bf16)` or pure `fp32`) + constant `layer_idx=0` when `kv_cache is None` -> **0 warnings**, `9 -> 7` warm graphs.
  3. Custom autograd / Triton interop: confirmed `torch.compile(chunked_linear_cross_entropy, fullgraph=True)` traces with **0 graph breaks** and `1e-5` parity.
- **Triton `_ce_inplace_fwd_bwd_kernel` Audit (`V=50304, C=1024, bf16`)**:
  - Kept default `BLOCK_SIZE=4096, num_warps=8` (`1.890 ms`, `163.5 GB/s`, `36 regs`, `0 spills`, `32 B shmem`, **87.5% A100 warp occupancy** = 7 CTAs/SM) and `chunk_size=1024` (`103 MB`/chunk).
  - Future A100-only profiling note: at 7 CTAs/SM × 108 SMs, 756 concurrent rows = `76.0 MB > 40 MB` A100 L2 cache; capping occupancy to `<=3 CTAs/SM` (`<=32.6 MB`) could reduce Pass-2 HBM reloads from 3× to 2× (left unedited until profiled on A100 hardware).
- **Recommended HPC Compile Mode**: Keep `compile_mode: "default"` across all 3 configs. Optionally benchmark `"max-autotune-no-cudagraphs"` on 108-SM A100-80GB (never plain `"max-autotune"`, which enables CUDA graphs incompatible with variable Core depth `r` and FSDP resharding).

### Track 2: Hot-Loop & Optimizer (`hotloop-optim`)
- **Files**: `scripts/train.py` (`+76/-38`), `scripts/sft.py` (`+63/-32`), `src/looped_tf/optim.py` (`+149/-12`), `tests/test_opt_hotloop.py` (new, 8 tests). `src/looped_tf/train_step.py` audited (0 syncs, untouched).
- **Hot-Loop Sync Elimination**:
  - `train.py` (`ga=4`): accumulated detached GPU scalar tensors across micro-steps and deferred `.item()` to `should_log or preempted_now` (`13 -> 1` sync/non-logging step, **-92.3%**).
  - `sft.py`: moved `(labels != IGNORE_INDEX).sum().item()` inside log/preemption branch (`2 -> 1` sync/non-logging step, **-50.0%**).
  - Retained 1 `grad_norm_t.item()` per optimizer step so `NonFiniteTracker` skips poisoned updates immediately before `optimizer.step()` (0 extra collective all-reduce since `clip_grad_norm_` already reduces across ranks).
- **Optimizer Optimizations**:
  - `HybridMuonAdamW._step_adamw_group`: bucketed CUDA floating-point params by `(device, dtype)`, incremented steps via `torch._foreach_add_(steps, 1.0)`, invoked `torch._fused_adamw_` (auto-migrating legacy CPU `step` tensors to `p.device`), keeping CPU/mixed fallback (`20.01 -> 7.03 ms`, **2.85x**, `74 -> 0` allocs, 0 syncs; total `HybridMuonAdamW.step()` `98.93 -> 85.69 ms`, **-13.4%**).
  - `make_adamw_optimizer`: uses `fused=True` on CUDA with `foreach=True` -> default fallback (`33.92 -> 11.97 ms`, **2.83x**).
  - `_newton_schulz_5`: row-major ping-pong scratch buffers scoped to `_step_muon_group` (0 persistent VRAM) + `_inplace_ok` skipping redundant `copy=True` (`35.0 -> 20.0` allocs/call, **-42.9%**, bit-exact `0.00e+00` diff).
  - `_all_gather_1d_shards`: single contiguous `torch.empty` + `dist.all_gather_into_tensor`, skipping `torch.cat` when shard lengths are balanced.
- **Distributed & Safety Audits**: Verified `no_sync()` wraps all `grad_accum - 1` micro-steps, `zero_grad(set_to_none=True)` in both scripts, wired `#8` HPC non-finite guards/alerts, and preserved `1e-4` 2-rank FSDP Muon parity & DCP resume parity.

### Track 3: Dataloader & Host I/O (`dataloader-io`)
- **Files**: `src/looped_tf/data.py` (`+24/-18`), `src/looped_tf/chat_template.py` (`+142/-23`), `src/looped_tf/sft_data.py` (`+25/-12`), `tests/test_opt_dataloader.py` (new, 6 tests). No call-site edits required in `train.py`/`sft.py`.
- **Memmap Pretraining (`data/pilot_mix_shards`, 5.6 GB, `uint16`, `vocab_size=50304`)**:
  - Copies raw `uint16`/`uint32` into a single pinned host buffer -> 1× async H2D DMA (8× fewer PCIe bytes than two int64 slices) -> GPU lossless `.to(torch.long)` (verified up to `65535` and `4294967295`) -> `[:-1]` / `[1:]` views.
  - `pilot_150m` (`mb=32, seq=2048`): `0.115 -> 0.037 ms/batch` async (**3.11x**), `0.187 -> 0.049 ms` synced (**3.82x**); **`0.0056%`** of a ~2s A100 step.
  - `prod_1b` (`mb=4, seq=4096`): `0.037 -> 0.024 ms/batch` async (**1.54x**), `0.056 -> 0.026 ms` synced (**2.15x**); **`<0.01%`** of A100 step.
  - Unpinned CPU path honest note: `+3 us` (`0.0185 -> 0.0215 ms/batch`), negligible vs 3.11×–3.82× CUDA training win.
- **SFT & ChatML Tokenization (`looped_50k`)**:
  - Baseline `cProfile` showed `Tokenizer.encode` was 72.7% of wall time. Added weak-keyed boundary cache (`1.16x` on `encode_chat_tokens`) and cross-conversation Rayon `encode_batch` (`encode_chunk_size=64`) + cursor compaction (`4.64x` on `pack_chat_examples`, bit-exact).
  - Fixed unpinned blocking H2D in `SFTBatchLoader` (`pin_memory=True` default + contiguous `(2, B, T)` NumPy-filled pinned buffer + 1× async DMA -> `11.151 -> 2.858 ms/batch`, **3.90x**, `2,866.5 k tok/s`), and eliminated unused tensor allocs in `load_state_dict` (`117.23 -> 26.28 ms`, **4.46x**).
  - Multi-worker `num_workers=2, persistent_workers=True` deterministic resume verified across shard boundaries and epoch wraparound in `tests/test_opt_dataloader.py`.

### Track 4: CDB, KV Cache & Serving (`cdb-serving`)
- **Files**: `src/looped_tf/halting.py` (`+324/-114`), `src/looped_tf/kv_cache.py` (`+197/-19`), `src/looped_tf/serving.py` (`+9/-8`), `tests/test_opt_serving.py` (new, 11 tests). `scripts/serve.py` audited, untouched. Preserved Iter 10 (`v_scratch.zero_()`), Iter 14 (`enable_gqa`), Iter 15 (`active_prev_log_p`).
- **KV Cache (`kv_cache.py`)**:
  - Added `needs_commit` (`True` only on `CopyOnExitCache`), identity-guarded `set_step_hint`/`clear_step_hint` (cleared in `finally` & `reset()`), zero-copy `B=1, q=1` direct slice write/view + `mask=None`, ragged `q=1` fast write + contiguous-slot view + per-step cached mask, and pre-allocated `_arange` across all 3 cache classes (`59.97 -> 29.90 us/call`, **2.01x**).
- **CDB Scheduler (`halting.py`)**:
  - Eliminated redundant second `_flush_coda` `run_coda` pass and double `commit_exit` when `halting_probe="coda"` (reuses `_probe_logits` directly; defers `[1, V]` alloc for `n_total=1`).
  - Replaced per-step GPU metadata tensors/syncs (`active_depth`, `active_req_ids`, `has_prev_flag`, `nonzero`, 4× `.tolist()`, `keep_mask.any()`) with CPU-mirrored Python lists.
  - Skipped intermediate `_probe_logits` / `log_softmax` / KL when `tau == 0.0` or `d < r_min - 1`, dropped 1 of 3 `[B, V]` fp32 temporaries (`delta.mul_(cp.exp())`), and gated `commit_exit` on `cache.needs_commit`.
- **Streaming Engine (`serving.py`)**:
  - Replaced O(N²) full-history `tokenizer.decode(generated_ids)` with O(N) incremental UTF-8 `pending_ids` buffering; reduced `top_p` sampling from 2 GPU syncs to 1 (`sorted_indices[sampled_pos].item()`); dropped redundant `list(depths)` copy.
- **Apples-to-Apples CUDA `bf16` Benchmarks**:
  - `bench_cdb.py`: `1,781.81 -> 2,429.32 tok/s` (**1.36x / +36.3%**; `3.29x` vs fixed `r=32`, `acc=1.0000`, `pred_match=1.0000`, `depth_match=1.0000`).
  - Serving decode `V=50304`: `tau=0, r=4, new=64`: `47.72 -> 81.71 tok/s` (**1.71x**); `tau=10, r=8, new=64`: `77.61 -> 115.55 tok/s` (**1.49x**); `tau=10, r=8, new=256`: `91.27 -> 136.47 tok/s` (**1.50x**).
  - Batched CDB `V=50304` (`N=64, B=16, K=4, r=4`): `tau=0`: `797.21 -> 1,489.74 tok/s` (**1.87x**); `tau=10`: `1,397.13 -> 1,969.30 tok/s` (**1.41x**).

### Track 5: HPC Reliability & Fault Tolerance (`hpc-reliability`)
- **Files**: `.gitignore` (`+1`), `configs/prod_1b.yaml` (`+1/-1`), `scripts/launch_hpc.sh` (`+20/-3`), `src/looped_tf/checkpoint.py` (`+230/-57`), `src/looped_tf/telemetry.py` (`+213/-8`), `tests/test_opt_hpc.py` (new, 6 tests).
- **Checkpoint Atomicity & Guards**: Fsynced file/dir writes, `.old_step_*` backup swap with rollback on failed `os.replace`, `ENOSPC`/error temp cleanup, FSDP-safe `check_checkpoint_finite()` (`NonFiniteCheckpointError`, default `check_finite=True`), strict non-empty validation (`st_size > 0`, `dcp/.metadata`), valid-only pruning, corrupt/traversal-safe `latest.txt` fallback.
- **Telemetry & Non-Finite Tracking**: `NonFiniteTracker` (consecutive non-finite skip/fatal abort + absolute/EMA grad-norm spike alerts), strict RFC 8259 JSON (`allow_nan=False` + `sanitize_json_value`), fsynced `TelemetryLogger.log_alert`, `OSError`-resilient write/flush/close.
- **Launch & Config Audit**: All 3 YAMLs verified with zero unknown keys and frozen dims/`vocab_size=50304`/`halting_probe="coda"` intact; `prod_1b.yaml` `checkpoint_interval: 1000 -> 100`; `launch_hpc.sh` exports `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`, parses `--data-dir`, and skips `meta.json` in `sft` mode; `.gitignore` ignores `runs/` and `data/pilot_mix_shards/` while keeping `tokenizers/looped_50k/` tracked.
