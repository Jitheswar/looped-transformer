# AGENTS.md — Engineering Manual for `looped-transformer`

High-signal engineering reference for coding agents working in `looped-transformer` (`looped-tf`), a weight-shared **Prelude–Core–Coda Looped Transformer** in PyTorch 2.5+ targeting multi-GPU distributed training (DDP / FSDP1) and Continuous Depth Batching (CDB) inference.

---

## 1. Repository Orientation & Toolchain

- **Package**: `looped-tf` v0.1.0 (`pyproject.toml`, `setuptools` `src` layout under `src/looped_tf/`).
- **License**: Root `LICENSE` — `MIT + NO CLAUDE License (MITNC-1.0)` (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, source-available; not OSI open source). Preserve the license notice and Section 2 flow-down in redistributions/derivatives.
- **Runtime**: Python `>=3.10`, PyTorch `>=2.5.0` (required for native SDPA `enable_gqa`). Verified with Python `3.12.16`, PyTorch `2.16.0+cu132`, Triton `3.9.0` on a single consumer GPU. The configs are sized for a reference distributed training node with 3 GPUs × 80 GB; scale `world_size`, micro-batch, and grad accumulation to the available GPUs.
- **Dependencies** (`pyproject.toml`):
  - Core: `torch>=2.5.0`, `safetensors>=0.4.0`, `pyyaml>=6.0`, `numpy>=1.26.0`, `tiktoken>=0.7.0`, `tokenizers>=0.20.0,<1.0.0`.
  - Extras: `dev` (`pytest>=8.0`), `eval` (`lm-eval>=0.4.0`).
  - Lazy-imported optional deps (never top-level imports in core modules): `datasets`, `pyarrow` (`data_mix.py`, `sft_data.py`, `decontaminate.py`).
- **Virtualenv & test runner**: Always invoke `.venv/bin/python`, `.venv/bin/pytest`, and `.venv/bin/torchrun`. `pyproject.toml` sets `testpaths = ["tests"]` and `addopts = "-q"`. Serialize concurrent GPU runs with `flock /tmp/looped_tf_gpu.lock ...`.
- **Git branches**:
  - `main`: integrated mainline (all features, 5-track swarm optimizations, distributed-training hardening, warmup tuning).
  - `opt/autonomous-hill-climb`: historical 15-iteration autonomous hill-climb branch (`opt(iter-N): ... | metrics`).
- **`.gitignore` boundaries**:
  - **Never commit**: `.venv/`, `data/`, `checkpoints/`, `runs/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `*.pyc`, `/tmp/`.
  - **Keep tracked**: `tokenizers/looped_50k/{tokenizer.json,tokenizer_meta.json}` (production 50,304-vocab BPE artifact).

---

## 2. Complete Codebase Map

### `src/looped_tf/` (23 modules)

| File | Responsibility & Key Symbols |
|---|---|
| `__init__.py` | Public package re-exports (`__all__`, 63 symbols). |
| `config.py` | `LoopedTransformerConfig`, `TrainConfig` (aliases `micro_batch_size <-> batch_size`, `total_steps <-> max_steps`; rejects `dtype="float16"` and non-positive/bool `log_interval`), `load_yaml_config` (nested or flat YAML; rejects unknown YAML keys), valid enum sets (`VALID_KV_CACHE_MODES`, `VALID_STRATEGIES`, `VALID_DTYPES`, `VALID_OPTIMIZERS`, `VALID_HALTING_PROBES`). |
| `norms.py` | `RMSNorm` (fp32 variance/rsqrt and weight multiply, cast to `torch.promote_types(x.dtype, self.weight.dtype)`), `SandwichNorm` (`x + norm_post(sublayer(norm_pre(x)))`). |
| `attention.py` | `RotaryEmbedding` (`ensure_capacity`, `get_cos_sin`), `apply_rotary_emb`, `repeat_kv`, `GQAAttention` (native SDPA `enable_gqa`, optional `use_qk_norm`, optional `use_gated_attn`). |
| `blocks.py` | `SwiGLUMLP`, `TransformerBlock` (`sandwich_norm=False` for Prelude/Coda/MTP, `True` for Core). Keep `type(block) is TransformerBlock` intact for FSDP `ModuleWrapPolicy`. |
| `stateloop.py` | `StateLoopCell` (Song et al. arXiv:2610.35544): opt-in persistent per-token loop memory (`use_stateloop=False` default). |
| `model.py` | `PreludeCoreCodaLM`, `MTPHead`, `ModelOutput`, `_ChunkedLinearCrossEntropyFn`, `_ce_inplace_fwd_bwd_kernel` (Triton), `chunked_linear_cross_entropy`, `compile_modules`, `set_activation_checkpointing`, `save_pretrained`/`from_pretrained`. |
| `sampling.py` | `sample_lognormal_poisson`, `sample_depth_distributed`, `sample_depths_distributed(count=grad_accum)` (rank-0 samples `(r, aux_step_idx)` on CPU generator and runs 1 `dist.broadcast` + 1 host sync per optimizer step). |
| `train_step.py` | `tbptt_forward_and_loss`, `TrainStepOutput` — enforces TBPTT (`k_bptt >= 1`), routes through DDP/FSDP wrapper, computes `loss_main + aux_w * loss_aux + mtp_w * loss_mtp`. |
| `optim.py` | `HybridMuonAdamW`, `build_optimizer`, `make_adamw_optimizer`, `_newton_schulz_5`, `_all_gather_1d_shards`. |
| `kv_cache.py` | `BaseLoopedKVCache`, `RecycledFinalStateCache` (default), `CopyOnExitCache`, `ExactDepthCache`, `create_kv_cache`. |
| `halting.py` | `compute_step_kl`, `adaptive_halting_step`, `AdaptiveHaltingOutput`, `ContinuousDepthBatcher`, `CDBRequest`, `CDBResult`. |
| `serving.py` | `sample_next_token`, `CDBStreamingEngine` (`from_checkpoint`, `stream_token_ids`, incremental UTF-8 decode), `StreamChunk`, `GenerationStats`. |
| `tokenizer.py` | `LoopedTokenizer` supporting `hf:<path>.json`, `tiktoken` names, and `byte` (`vocab=257`); `encode`, `encode_batch`, `decode`, `token_to_id`. |
| `data.py` | `MemmapShardDataset` (flat `uint16`/`uint32` shards + `meta.json`, single pinned host buffer -> 1× async H2D DMA -> GPU `.to(torch.long)`), `load_data_meta`, `has_split`. |
| `data_mix.py` | Multi-domain streaming reader (`.txt`, `.jsonl[.gz]`, `.parquet`, `hf:<ds>[:cfg][@split]` with `data_dirs`), `format_openr1_math_row`, `validate_mix_config`. |
| `decontaminate.py` | Word-level 13-gram `blake2b(digest_size=8)` index (`DecontaminationIndex`, `build_decontamination_index`, binary magic `b"LTFDEC13"`). |
| `chat_template.py` | ChatML formatting (`<\|im_start\|>`/`<\|im_end\|>`/`<\|think\|>`), `IGNORE_INDEX=-100`, piece-by-piece boundary-safe encoding, `encode_chat_example`, `pack_chat_examples` (Rayon `encode_batch` chunk=64). |
| `sft_data.py` | SFT dataset streaming (`smoltalk`, `tulu3`, `openr1_math`, `messages`/`sharegpt`), `SFTBatchLoader` (pinned `(2, B, T)` buffer + linear skip resume). |
| `checkpoint.py` | Atomic fsynced checkpointing (`.tmp_step_*` -> `.old_step_*` swap + rollback), DCP / single-device save & load, `check_checkpoint_finite` (`NonFiniteCheckpointError`), `PreemptionSignalHandler`, `find_latest_checkpoint`, RNG state capture/restore. |
| `telemetry.py` | `TelemetryLogger` (strict RFC 8259 JSON, `flush()`, `log_alert()`), `NonFiniteTracker`, `StepHealth`, `sanitize_json_value`, `estimate_peak_tflops`, `estimate_tbptt_step_flops`, `evaluate_contraction_and_depths`, `check_contraction_health`. |
| `eval_adapter.py` | `lm-eval` harness adapter (`@register_model("looped_tf")`, `LoopedTFHarnessLM`) for fixed-depth and CDB modes (`halting_probe="coda"` default). |
| `synthetic_tasks.py` | Deterministic zero-dep multi-hop generators (`PointerChasingGenerator`, `ModularChainGenerator`, `VOCAB_SIZE=256`, `COMPACT_OP_IDS`). |

### `scripts/` (15 executables)

| File | Purpose |
|---|---|
| `train.py` | Pretraining entry point (single / DDP / FSDP1, TBPTT, grad accum with `no_sync`, Muon+AdamW, DCP/safetensors, `NonFiniteTracker`, preemption auto-resume). |
| `sft.py` | ChatML SFT trainer (loads safetensors/DCP/`model_optim.pt` via `--init-from`, packing, `disable_mtp` default, preemption auto-resume, exports `tokenizer_spec.json`). |
| `prepare_data.py` | Builds memmap `uint16`/`uint32` token shards + `meta.json` with weighted domain mixing, batched tokenization (`--encode-batch-size 1024`), and optional 13-gram decontamination. |
| `train_tokenizer.py` | Trains 50,304-vocab byte-level BPE (`looped_50k`) with locked special tokens `0..5` and `abl2_latex` code/LaTeX/digit-pure pre-tokenizer. |
| `bench_tokenizer.py` | Benchmarks tokenizers (`bytes_per_token`, non-digit B/tok, digit purity, indent/op/LaTeX hygiene, roundtrip) vs `gpt2`/`cl100k_base`. |
| `ablate_local.py` | Controlled 2.048M-token WikiText-103 local ablation harness (`2-4-2, d=256, r=4..64`); auto-prepares `data/wikitext103_ablate` if absent. |
| `bench_reasoning_depth.py` | Trains & audits `PointerChasingGenerator` and `ModularChainGenerator` (ID/OOD `k × r` matrix, KV-cache parity audit, CDB `coda` vs `logit_lens`). |
| `eval_scaling.py` | Evaluates multi-depth loss/PPL/contraction norms on **synthetic** repeating-prefix random batches (`_make_val_batch`). |
| `eval_sweep.py` | Runs `lm-eval` across fixed depths + CDB `tau` grid; writes `sweep_results.json` and `pareto_report.md`. |
| `serve.py` | Interactive CLI (`/reset`, `/stats`, `/quit`) and OpenAI-compatible HTTP/SSE server (`GET /health`, `POST /v1/chat/completions`) over `CDBStreamingEngine`. |
| `bench_cdb.py` | Benchmarks CDB vs fixed-depth `r_max` on synthetic 50/50 easy/hard workload + `CopyOnExitCache` parity (`--verify` asserts accuracy, throughput, zero padding). |
| `calc_hpc_batch.py` | Analytical FSDP1 VRAM & wall-time estimator for a given world size and per-GPU VRAM (defaults: 3 GPUs × 80 GB) using `meta`-device exact param counts. |
| `launch_hpc.sh` | Multi-GPU `torchrun` launcher (defaults to 3 GPUs) (`pilot \| prod \| sft <ckpt>`) with env exports, pre-flight checks, `--dry-run`, `--resume auto`, worker-direct `SIGUSR1` preemption (`PREEMPT_GRACE_SECONDS=300`) with `LOOPED_TF_PREEMPT_DONE_FILE` sentinel preserving exit `0`. |
| `launch_pilot.sh` | Legacy single/N-GPU launcher (`NUM_GPUS=1`, `--resume auto`, `TERM`/`USR1`/`INT` traps with `LOOPED_TF_PREEMPT_FILE`/`DONE_FILE` exiting `0` on clean preemption; used by `verify_multigpu_fsdp.sh`). |
| `verify_multigpu_fsdp.sh` | 2-GPU FSDP1 + DCP verification (`[SKIP]` exit 0 if `<2` GPUs): runs FSDP pytest + 50-step `pilot_150m` smoke & resume drill. |

### `configs/`, `docs/`, `tokenizers/`, `ablation_runs/`

| Directory / File | Contents |
|---|---|
| `configs/tiny_debug.yaml` | `2-4-2`, `d=256`, `V=2048`, `seq=128`, `bs=4`, `max_steps=30`, `ddp` — fast CPU/single-GPU smoke tests. |
| `configs/pilot_150m.yaml` | `2-6-2`, `d=768`, `h=12/4`, `mlp=2560`, `V=50304`, **161,939,584 unique params** (comment says `~153M`), `mb=32, ga=3, seq=2048` (589,824 tok/step @3GPU), `warmup=200`, `total_steps=5053`, `fsdp`, `muon`, `qk_norm+gated_attn+mtp`, `halting_probe="coda"`, `ckpt_interval=1000`. |
| `configs/prod_1b.yaml` | `4-6-4`, `d=2304`, `h=18/6`, `mlp=6144`, `V=50304`, **1,103,110,656 unique params**, `mb=4, ga=24, seq=4096` (1,179,648 tok/step @3GPU), `warmup=100`, `total_steps=2527`, `fsdp`, `muon`, `qk_norm+gated_attn+mtp`, `halting_probe="coda"`, `ckpt_interval=100`. |
| `configs/data_pilot_mix.yaml` | 4-domain pretraining mix: `fineweb_edu` (0.55), `code` (`bigcode/starcoderdata`, 0.25), `finemath` (0.15), `openr1_math` (0.05); `uint16`, `looped_50k`, 13-gram decontam (`arc_challenge`, `hellaswag`, `gsm8k`). |
| `configs/sft_general.yaml` | General SFT: `smoltalk` (0.85) + `openr1_math` (0.15), `smoltalk` test val, `bs=4, seq=2048, lr=3e-5, muon, fsdp, packing=true, disable_mtp=true, max_steps=2000`. |
| `docs/RESEARCH_DOSSIER.md` | 2025–2026 literature synthesis & architectural selection/rejection rationale. |
| `docs/ABLATION_RESULTS.md` | Controlled WikiText-103 upgrade ablation table (`baseline` -> `combined_plus_qknorm`, `-128.9` PPL). |
| `docs/OPTIMIZATION_LOG.md` | 15-iteration autonomous hill-climb log (`509.58 -> 374.60` PPL, `-58%` VRAM, `+28%` train tok/s, `+31%` CDB tok/s). |
| `docs/REASONING_DEPTH_REPORT.md` | Multi-step reasoning (`Z_16` Modular + Pointer Chasing), KV-cache degradation audit, `coda` probe lock, Core-bypass ablation. |
| `docs/TOKENIZER_OPT_LOG.md` | `looped_50k` pre-tokenizer ablations (`abl2_latex`), non-digit compression, `encode_batch` 2.56×–5.26× speedup. |
| `docs/HPC_PREFLIGHT.md` | Reference 3-GPU × 80 GB analytical VRAM (`pilot`: 48.69 GB, `prod`: 60.55 GB), preemption drill (`|Δloss| = 0.000e+00`), launch commands. |
| `docs/SWARM_OPT_LOG.md` | 5-track parallel optimization & reliability log (kept wins, verified bugfixes, 12 reverted experiments). |
| `tokenizers/looped_50k/` | Tracked production tokenizer: `tokenizer.json` (50,304 vocab, 1 GB corpus, 165,397 docs) and `tokenizer_meta.json`. |
| `ablation_runs/` | 19 tracked result artifacts: 8 WT103 JSONs, 5 `core_bypass_*.json` + `core_bypass_wt103.md`, 5 `reasoning_depth_*.json`. |

### `tests/` (24 core files, 171 tests + 78 Pass-1 audit tests = 249 pre-Pass-2 baseline, plus Pass-2 audit suites)

No custom pytest markers are declared; GPU/CUDA/FSDP tests skip at runtime via `pytest.skip` or `@pytest.mark.skipif(not torch.cuda.is_available(), ...)`. Distributed tests default to `gloo` (except `test_checkpoint_resume.py` FSDP test using `nccl` when run under `torchrun` on CUDA).

| Test File | # | Skip / Hardware Behavior | Guarded Subsystems |
|---|---:|---|---|
| `test_checkpoint_resume.py` | 10 | CUDA-skip on bf16 & FSDP DCP | Single fp32/bf16 resume parity, FSDP DCP resume & reshard, RNG sync, rolling/rollback retention, `pilot_150m` config. |
| `test_compile.py` | 3 | CUDA-skip on bf16 & FSDP+compile | Zero recompiles across varying `r`, bf16 compile-vs-eager parity, 2-rank FSDP `ModuleWrapPolicy` + compile (`buffer_dtype=fp32`, 0 recompiles). |
| `test_data_pipeline.py` | 7 | CPU (subprocess) | `prepare_data.py` memmap, domain mix weights, `uint32`, rank-sharded exact resume. |
| `test_decontaminate.py` | 7 | CPU (subprocess) | 13-gram index roundtrip/filtering, `data_pilot_mix.yaml` validation, `openr1_math` format. |
| `test_distributed.py` | 4 | CPU (`gloo`, `mp`) | Rank-0 depth broadcast, 1-vs-2-rank DDP loss determinism (real `DDP.forward`), safetensors contract, DDP+Muon DCP reshard. |
| `test_eval_adapter.py` | 12 | `importorskip("lm_eval")` | `LoopedTFHarnessLM` fixed & CDB, `recycled`/`copy_on_exit`, stats, stop strings, `byte` tok, registry. |
| `test_eval_sweep.py` | 1 | `importorskip("lm_eval")` | `eval_sweep.py` CLI writing `sweep_results.json` & `pareto_report.md`. |
| `test_hpc_preflight.py` | 5 | CPU (subprocess) | Reference 3-GPU × 80 GB config schema/VRAM gate, `calc_hpc_batch.py --json`, `launch_hpc.sh` dry runs. |
| `test_kv_equivalence.py` | 18 | CUDA-skip on bf16 parity | `r`-invariant KV memory, fp32/bf16 parity, `Recycled` vs `CopyOnExit`, fixed-point parity, `v_scratch` reset, cached `log_p`. |
| `test_norms_stability.py` | 4 | CUDA-skip on bf16 | SandwichNorm, no step emb default, noise-matched `s_0` RMS, bounded RMS & zero NaN/Inf `r=1..64`. |
| `test_opt_compile.py` | 4 | All 4 CUDA-skip (`compile`, `triton`) | `position_ids` 0 graph breaks + RoPE growth, fp32 master + autocast 0 `recompile_limit`, fullgraph Triton CE. |
| `test_opt_dataloader.py` | 6 | CPU/CUDA (parametrized) | `uint16/32->int64` exactness, `num_workers=2` resume, ChatML boundary cache & batch packing, `SFTBatchLoader` pinned async & skip. |
| `test_opt_hotloop.py` | 10 | CUDA-skipif fused AdamW | NS5 ping-pong bit-exact parity, `HybridMuonAdamW` fused AdamW & CPU step migration, `make_adamw_optimizer` fused CUDA, `zero_grad(set_to_none=True)`, `no_sync()` + non-finite guard, 1- & 2-rank `sample_depths_distributed`. |
| `test_opt_hpc.py` | 6 | CPU (subprocess) | `NonFiniteTracker` skip/abort/spike, RFC 8259 JSON & `ENOSPC`, non-finite ckpt reject, backup rollback, corrupt `latest.txt`, `launch_hpc.sh`. |
| `test_opt_serving.py` | 11 | CPU | `needs_commit`, recycled hint fast-path/stale guard, CDB `coda` logit reuse, `CopyOnExit` single commit, staggered `r_min`/step-emb, `CDBStreamingEngine` incremental UTF-8 & `top_p`. |
| `test_preemption.py` | 8 | CPU/CUDA (subprocess) | `SIGTERM` + `--resume auto` for `train.py` & `sft.py`, fresh start without ckpt, incomplete dir ignore. |
| `test_reasoning_depth.py` | 7 | CPU (subprocess) | Pointer/modular determinism & truth, causal trace masking, `bench_reasoning_depth` smoke, `halting_probe="coda"` default, `core_norm_post` knobs. |
| `test_recurrence.py` | 3 | CPU | Invariant param count across `r`, linear FLOPs scaling, mandatory adapter injection every step. |
| `test_serve.py` | 9 | CPU (HTTP) | Streaming vs non-streaming CDB greedy parity, `<\|im_end\|>` stop handling, HTTP/SSE endpoints & errors. |
| `test_sft.py` | 12 | CUDA-skipif bf16 Triton | ChatML masking, no cross-boundary packing loss, chunked CE `IGNORE_INDEX`, TBPTT masked labels, SFT adapters, 3-step smoke & reload. |
| `test_tbptt_vram.py` | 4 | CUDA-skip on peak VRAM | Log-Normal Poisson bounds/mean, flat peak VRAM across `r=8,32,64` (`aux=0.0,0.1`), full grad flow. |
| `test_telemetry.py` | 3 | CPU (subprocess) | `tiny_debug` telemetry JSONL & multi-depth val ppl, contraction warning triggers. |
| `test_tokenizer.py` | 6 | CPU (`importorskip("lm_eval")` on harness section) | Custom BPE training, `LoopedTokenizer` backends, code/LaTeX/digit purity, `encode_batch` & `prepare_data` bit-exact parity. |
| `test_upgrades.py` | 11 | CUDA-skip on flat VRAM & FSDP | QK-Norm, Gated Attn, StateLoop, MTP roundtrips (`r>1` recycled/COE + safetensors/YAML before CUDA); Muon routing, 2-rank FSDP parity (`1e-4`), 2-rank FSDP DCP resume; chunked CE; `_all_gather_1d_shards` empty/bf16/cached-lens. |

---

## 3. Architectural Invariants & Contracts

### Prelude–Core–Coda & Initialization (`src/looped_tf/model.py`, `config.py`, `norms.py`)
- **Mandatory structure**: `LoopedTransformerConfig` enforces `prelude_layers >= 0`, `core_layers >= 1`, `coda_layers >= 0`. There is no Core bypass path; only Coda bypass exists (`run_logit_lens(s) = lm_head(final_norm(s))`).
- **Mandatory `[s, e]` input injection**: `PreludeCoreCodaLM.adapter = nn.Linear(2*D, D, bias=False)` is always present and invoked at every Core step (`s_in = adapter(cat([s, e], dim=-1))`). `_init_weights()` initializes `adapter.weight` to `[0.5 * I_D, 0.5 * I_D]` (strict spectral radius 0.5, preserves Prelude/Coda residual basis).
- **Core SandwichNorm residual scaling**: Core `TransformerBlock`s use `SandwichNorm` (`x + norm_post(sublayer(norm_pre(x)))`), which washes out sublayer weight scaling. `_init_weights()` initializes `block.attn_block.norm_post.weight` and `block.mlp_block.norm_post.weight` to `core_norm_post_init_scale / sqrt(2 * core_layers)` (default `core_norm_post_init_scale=0.02`). Prelude/Coda/MTP blocks use standard pre-norm with `o_proj`/`down_proj` scaled by `1 / sqrt(2 * total_physical_layers)`.
- **Recurrent state initialization**: `init_recurrent_state(e, generator)` draws `noise * (rms(e.detach()) * init_state_scale)` with `rms` computed in fp32 clamped `>= 1e-6`. **Never initialize `s_0 = e`.**
- **Weight tying & safetensors**: `if config.tie_word_embeddings: self.lm_head.weight = self.tok_emb.weight` runs *after* `_init_weights()`. `save_pretrained()` omits `lm_head.weight` when tied; `from_pretrained()` restores the tie and loads with `strict=True`.

### Attention, Norms, MTP, StateLoop & Chunked CE (`attention.py`, `norms.py`, `stateloop.py`, `model.py`)
- **Native GQA SDPA**: `GQAAttention` calls `F.scaled_dot_product_attention(..., enable_gqa=(self.n_rep > 1))` directly (no `repeat_kv` tensor copies in the hot path). Supports optional `use_qk_norm` (`q_norm`, `k_norm`: `RMSNorm(head_dim)`) and `use_gated_attn` (`sigmoid(attn_gate(x))` per head before `o_proj`).
- **RoPE capacity vs `torch.compile`**: `RotaryEmbedding.get_cos_sin` skips `position_ids.max().item()` when `torch.compiler.is_compiling()` is True to eliminate Dynamo graph breaks (`gb0124`). `forward`, `core_step`, `run_coda`, `run_prelude`, `core_step_stateful`, and `run_coda_hidden` all call `self.rope.ensure_capacity(...)` outside compiled blocks when `position_ids is not None and self._compiled_mode is not None and not torch.compiler.is_compiling()`.
- **RMSNorm fp32 promotion**: `RMSNorm.forward` computes variance/rsqrt in fp32, multiplies by `self.weight.float()`, then casts to `torch.promote_types(x.dtype, self.weight.dtype)`. Under `autocast(bf16)` with fp32 master weights, this promotes output to fp32 (compensated by widening guards in `model.py`; do not replace with `F.rms_norm`, see Section 6).
- **MTP position/mask forwarding**: `MTPHead` (sequential D=1 DeepSeek-V3 head sharing `tok_emb`, `final_norm`, `lm_head`) predicts `labels[:, 1:]`. `PreludeCoreCodaLM.forward` calls `self.mtp_head(h_coda[:, :-1, :], e_next, rope=self.rope, position_ids=mtp_position_ids, attn_mask=mtp_attn_mask)`, forwarding sliced `mtp_position_ids` and `mtp_attn_mask` in both chunked-CE and full-logits paths.
- **StateLoop (`stateloop.py`)**: Opt-in (`use_stateloop=False` default), `state_dim = max(16, round(D * stateloop_dim_ratio))`, fp32 selective decay, `init_loop_state(e)` zeros, detached alongside `s` at TBPTT boundaries.
- **Chunked linear + CE precision**: `_ChunkedLinearCrossEntropyFn` (zero-recompute, saves only `(grad_h, grad_w)` so it is FSDP-reshard safe) runs Triton `_ce_inplace_fwd_bwd_kernel` (`BLOCK_SIZE=min(4096, next_pow2(V))`, `num_warps=8`, `chunk_size=1024`) on CUDA and accumulates `grad_w_f` in fp32 across multi-chunk non-fp32 runs (`n_tokens > chunk_size and compute_dtype != torch.float32`); single-chunk Triton accumulates `grad_w_c` in `compute_dtype`, and the PyTorch/CPU fallback accumulates `grad_w_f` in fp32.

### TBPTT, Gradient Accumulation, Losses & Activation Checkpointing (`train_step.py`, `model.py`, `scripts/train.py`)
- **TBPTT invariant**: `tbptt_forward_and_loss` requires `k_bptt >= 1` and `num_steps >= 1`. First `warmup = max(0, r - tbptt_k)` Core steps run under `torch.no_grad()`; `s` and `loop_state` are detached; last `min(r, tbptt_k)` steps run with autograd. Peak VRAM stays flat across `r = 8, 32, 64`.
- **Distributed depth sync**: `sample_depths_distributed(count=grad_accum)` (`sampling.py`) samples `(r, aux_step_idx)` for all micro-batches on rank 0 (CPU generator) and runs **1** `dist.broadcast` + **1** host sync (`payload.tolist()`) per optimizer step (down from `2 * grad_accum` syncs / `grad_accum` broadcasts, e.g. 48 syncs at `prod_1b.yaml` `grad_accum=24`) to prevent NCCL hangs from divergent loop counts.
- **Loss**: `loss = loss_main + aux_depth_loss_weight * loss_aux + mtp_loss_weight * loss_mtp` (no halting/KL loss in training; KL is eval/inference-only). `aux_step_idx` is sampled within the active TBPTT window `[max(0, r - k_bptt), r - 1)`. `estimate_tbptt_step_flops(..., has_aux=True)` charges `3 * (coda + lm_head)` instead of `3 * estimate_flops(..., num_steps=1)`.
- **Gradient accumulation**: `scripts/train.py` wraps micro-steps `0 .. grad_accum - 2` in `model.no_sync()` (DDP/FSDP), divides backward loss by `grad_accum`, accumulates detached GPU loss scalars, keeps FSDP `MixedPrecision(buffer_dtype=torch.float32)` (so RoPE buffers stay fp32 during forwards), and defers `.item()` to logging/preemption steps (**3** CUDA host syncs per non-logging distributed step: 1 sampler `.tolist()` + 1 `grad_norm.item()` + 1 `preemption.check_preempted()` `.item()`). Non-fatal skipped steps still advance `final_step` (matching `token_offset`) and execute boundary eval/checkpoint/preemption checks.
- **Activation checkpointing**: `set_activation_checkpointing(True)` wraps Core blocks with non-reentrant `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Automatically disabled when `kv_cache is not None`, `not self.training`, or `not torch.is_grad_enabled()`.

### KV-Cache Modes, CDB & Serving (`kv_cache.py`, `halting.py`, `serving.py`, `scripts/serve.py`)
- **Three KV-cache modes** (all `[layers, B, H_kv, max_seq_len, head_dim]`, dispatched by `create_kv_cache`):
  - `RecycledFinalStateCache` (`mode="recycled"`, default, `needs_commit=False`): `L_prelude + L_core + L_coda` slots (`r`-invariant memory). Overwrites Core slot each loop step. Has `set_step_hint`/`clear_step_hint` (cleared in `finally` & `reset()`), zero-copy `B=1, q=1` slice view with `mask=None`, and cached ragged mask.
  - `CopyOnExitCache` (`mode="copy_on_exit"`, `needs_commit=True`): `r`-invariant persistent main cache + scratch buffer `(L_core + L_coda, B, H_kv, max_scratch_len, head_dim)`. `commit_exit(slot_indices=None, position_ids=None, layers="all", scratch_indices=None)` commits finalized Core and/or Coda scratch to main. **`reset()` must zero both `k_scratch` and `v_scratch`** (Iter 10 regression). `memory_footprint_bytes()` reports persistent main cache only (scratch is `scratch_memory_bytes()`).
  - `ExactDepthCache` (`mode="exact_depth"`, `needs_commit=False`): `L_prelude + r * L_core + L_coda` slots for fixed-depth parity audits.
- **`ContinuousDepthBatcher` (`halting.py`)**:
  - Slot-refill scheduler guarantees `padded_core_slots == 0`. Scheduler metadata (`depths`, `req_ids`, `positions`, `slots`, `has_prev`) is mirrored on CPU to avoid per-step GPU syncs.
  - **`halting_probe="coda"` is the locked default** across all serving/eval/benchmark entry points (`"logit_lens"` is opt-in). Under `"coda"`, probe logits are reused directly on exit (no second `_flush_coda` pass or double `commit_exit`).
  - Caches `active_prev_log_p` across loop steps (Iter 15) and skips intermediate probe/KL when `tau == 0.0` or `d < r_min - 1`.
  - **Ragged `step_idx` contract**: when `kv_cache_mode="exact_depth"` and active slots have mixed depths, `ContinuousDepthBatcher.run()` buckets rows by depth and passes each bucket's `step_idx=d_val` (or `active_depths[0]` when uniform). When only `step_emb` is enabled, it passes `active_depths[0]` if uniform or a 1D per-row `torch.tensor(active_depths, device=device, dtype=torch.long)`.
- **`adaptive_halting_step` (`halting.py`)**: Reduces KL via `kl_all[:, -1]` when `seq_len > 1`, commits per-halted-subset (and remaining unhalted slots at `r_max`) with `layers="core" if use_logit_lens else "all"`, reuses Coda probe logits directly on exit, and only runs final `model.run_coda` + `commit_exit(..., layers="coda")` when `use_logit_lens=True`.
- **`CDBStreamingEngine` (`serving.py`) & `scripts/serve.py`**:
  - Pre-warms `rope._build_cache(max_seq_len, device)` for `@torch.inference_mode()`. Stops on `{eos_id, <|im_end|>}`. Uses O(N) incremental UTF-8 `pending_ids` buffering and single-sync `top_p`. Prefills prompt tokens one-by-one (`max_active_slots=1`, `sync_cuda=False`) to preserve bit-exact CDB greedy parity.
  - `scripts/serve.py` hardcodes `kv_cache_mode="recycled"` and `halting_probe="coda"`, restricts `--dtype` to `{float32, bfloat16}`, and serializes HTTP requests with a single `threading.Lock()`.

### Hybrid Muon + AdamW Optimizer (`src/looped_tf/optim.py`)
- **Parameter routing (`build_optimizer`)**: `_clean_param_name` strips `_fsdp_wrapped_module.`, `_orig_mod.`, and `module.` prefixes.
  1. `len(orig_shape) == 2` and clean name contains none of `_ADAMW_ONLY_TOKENS = ("tok_emb", "lm_head", "step_emb")` -> **Muon** (note: this includes 2D projections in `mtp_head` or future probes).
  2. Remaining `len(orig_shape) >= 2` -> **AdamW decay** (`weight_decay`).
  3. Optional 4th group when `core_norm_post_lr_mult != 1.0`: `clean_name.startswith("core.") and clean_name.endswith(".norm_post.weight")` -> **AdamW no-decay** at `lr * core_norm_post_lr_mult`.
  4. Remaining 1D params -> **AdamW no-decay** (`weight_decay=0.0`).
- **Mandatory `orig_shapes` under FSDP1**: Capture `{name: tuple(p.shape) for name, p in base_model.named_parameters()}` from the **unsharded** `base_model` *before* FSDP wrapping flattens parameters to 1D shards, and pass it as `orig_shapes` to `build_optimizer`.
- **Muon math**: 5-step Newton-Schulz (`_newton_schulz_5`, quintic `(3.4445, -4.7750, 2.0315)`, bf16 CUDA / fp32 CPU, per-call row-major ping-pong `_scratch_pool` with 0 persistent VRAM), Nesterov momentum `0.95`, decoupled weight decay, and **RMS-matching LR scale `0.5 * math.sqrt(max(rows, cols))`**.
- **FSDP1 `_all_gather_1d_shards` hardening**: `momentum_buffer` stays sharded (`p.shape`, DCP-compatible). Empty shards (`p.numel() == 0`) **must** enter `_all_gather_1d_shards` with `torch.empty(0, device=p.device, dtype=comm_dtype)` (`bf16` on CUDA, `fp32` on CPU) to prevent hangs/dtype mismatches. Shard lengths are cached in `_shard_lens_cache[(id(p), world_size)]` after step 1; gathers use a single contiguous `dist.all_gather_into_tensor` buffer.
- **Fused AdamW (`_step_adamw_group`)**: Buckets CUDA params by `(device, dtype)`, auto-migrates legacy CPU `step` tensors to `p.device`, **must call `torch._foreach_add_(steps, 1.0)` before `torch._fused_adamw_`** (omitting causes `1 - beta1**0 = 0` -> NaN on step 1).

### `torch.compile` Discipline (`src/looped_tf/model.py`)
- Call `base_model.set_activation_checkpointing(True)` and `base_model.compile_modules(mode=...)` **before** `DDP`/`FSDP` wrapping.
- `compile_modules` uses in-place `Module.compile(mode=mode)` on individual submodules (`prelude`, `adapter`, `core`, `stateloop`, `coda`, `mtp_head.proj`, `mtp_head.block`). **Never** wrap the outer variable-`r` loop with `torch.compile`, and never replace modules with `OptimizedModule` wrappers (breaks `isinstance(block, TransformerBlock)` for FSDP `ModuleWrapPolicy` and introduces `_orig_mod.` state-dict prefixes).
- Pass constant `layer_idx=0, step_idx=0` whenever `kv_cache is None` (`run_prelude`, `core_step_stateful`, `run_coda_hidden`) to prevent Dynamo guard specialization.
- Keep lossless dtype-widening guards (`s_in = s_in.to(s.dtype)` in `core_step_stateful`, `fused = fused.to(h_prev.dtype)` in `MTPHead.forward`) so `adapter`/`mtp_head.proj` bf16 outputs match fp32 `RMSNorm` outputs under fp32 master + `autocast(bf16)` without doubling compiled block graphs (`recompile_limit(8)`).
- Keep `compile_mode="default"` (never plain `"max-autotune"` — CUDA graphs conflict with variable `r` and FSDP resharding).

### Data, Tokenizer, Decontamination & ChatML SFT (`data.py`, `tokenizer.py`, `decontaminate.py`, `chat_template.py`, `sft_data.py`)
- **Tokenizer (`looped_50k`)**: Locked special IDs `0..5`: `<|endoftext|>=0`, `<|pad|>=1`, `<|im_start|>=2`, `<|im_end|>=3`, `<|think|>=4`, `<|/think|>=5`; `vocab_size=50304`. In `train_tokenizer.py`, **`ByteLevel(use_regex=False)` is mandatory** after `Split(PRETOKENIZER_PATTERN, behavior="isolated")` so GPT-2's built-in regex does not override `PRETOKENIZER_PATTERN`.
- **Memmap shards (`data.py`, `prepare_data.py`)**: `dtype="uint16"` enforces `vocab_size <= 65535` (use `uint32` above). `MemmapShardDataset` copies raw `uint16`/`uint32` into one pinned host buffer -> 1× async H2D DMA -> GPU `.to(torch.long)` -> `[:-1]` / `[1:]` views, and serializes `{shard_idx, token_offset, epoch}` for exact rank-sharded resume.
- **13-gram decontamination (`decontaminate.py`)**: Normalizes text (lowercase + `[\W_]+` -> space), hashes word 13-grams with 64-bit little-endian `blake2b(digest_size=8)`, binary format magic `b"LTFDEC13"` (`arc_challenge`, `hellaswag`, `gsm8k`).
- **ChatML SFT (`chat_template.py`, `sft_data.py`)**: Formats `<|im_start|>role\ncontent<|im_end|>\n` (optional assistant `thinking` wrapped in `<|think|>\n...\n<|/think|>\n`). Encodes **piece-by-piece** with `WeakKeyDictionary` boundary-token cache so BPE never merges across special tokens; `pack_chat_examples` uses cross-conversation Rayon `encode_batch(encode_chunk_size=64)` separated by masked `<|endoftext|>`. Only assistant body + closing `<|im_end|>` are unmasked (`True`); everything else is `IGNORE_INDEX = -100`. `SFTBatchLoader` fills a contiguous pinned `(2, B, T)` buffer; `load_state_dict` fast-forwards linearly using `state.get("examples_consumed", target_batches * self.batch_size)`.

### Checkpointing & Fault Tolerance (`checkpoint.py`, `telemetry.py`)
- Resumable checkpoints live in `<output_dir>/checkpoints/step_XXXXXXXX`: staged in `.tmp_step_XXXXXXXX`, swapped with `.old_step_XXXXXXXX` backup + rollback on `os.replace` failure, fsynced files/dirs, atomic `.latest.txt.tmp -> latest.txt` (with corrupt/path-traversal guards). Distributed uses `dcp.save` (`dcp/.metadata`); single-device uses `model_optim.pt`; per-rank `rank_<r>_state.pt` stores RNG + dataloader state.
- `check_checkpoint_finite()` (`check_finite=True` default) scans local shards (no all-gather) + `all_reduce(MAX)` and raises `NonFiniteCheckpointError` rather than persisting NaN/Inf weights.
- `PreemptionSignalHandler` traps `SIGTERM` / `SIGUSR1` and synchronizes across ranks via `all_reduce(MAX)`. Through `scripts/launch_hpc.sh`, `SIGTERM`/`SIGUSR1` creates `LOOPED_TF_PREEMPT_FILE` and signals `torchrun` worker PIDs directly with `SIGUSR1` (avoiding `torchrun`'s `USR1` rc=138 kill and hardcoded 30s `SIGKILL` timer; escalation grace period defaults to `PREEMPT_GRACE_SECONDS=300`). Workers finish the current step, save the preemption checkpoint, write `LOOPED_TF_PREEMPT_DONE_FILE` after `dist.barrier()`, and exit `0`; `launch_hpc.sh` preserves exit `0` if `LOOPED_TF_PREEMPT_DONE_FILE` exists (sending `USR1`/`TERM` directly to `torchrun`, bypassing `launch_hpc.sh`, still hits native `torchrun` behavior). `--resume auto` resumes latest valid checkpoint or starts fresh.
- Normal completion exports `model.safetensors` + `config.json` (plus `tokenizer_spec.json` in `sft.py`); preemption and NaN abort skip slow `FULL_STATE_DICT` offload and never overwrite `model.safetensors`. After 5 consecutive non-finite steps, both `scripts/train.py` and `scripts/sft.py` flush a `NONFINITE_ABORT` alert, print `[FATAL]` to stderr, and raise `RuntimeError` (**exiting non-zero, rc=1**; `train.py` also destroys the process group).
- `TelemetryLogger` writes strict RFC 8259 JSON (`allow_nan=False` + `sanitize_json_value`) to `<output_dir>/metrics.jsonl`, fsyncs `log_alert()`, and swallows `OSError` to avoid crashing training.

---

## 4. Verified Commands

### Tests (`pytest`)
```bash
# Full suite (171 core + 78 Pass-1 audit = 249 pre-Pass-2 baseline, plus Pass-2 audit suites; serialize GPU access on shared dev box)
flock /tmp/looped_tf_gpu.lock .venv/bin/pytest -v --tb=short

# CPU-only run (automatically skips CUDA-gated tests)
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q

# Fast targeted optimization / distributed launch / serving checks
.venv/bin/pytest tests/test_opt_hpc.py tests/test_opt_serving.py tests/test_opt_dataloader.py tests/test_hpc_preflight.py -q

# 2-GPU FSDP + DCP verification (exits 0 with [SKIP] if <2 GPUs)
bash scripts/verify_multigpu_fsdp.sh
```

### Training, SFT & Distributed Launch
```bash
# Dry-run the multi-GPU launcher (verifies env, artifacts, resolved torchrun cmd;
# `sft` checks `-e <ckpt>` even under `--dry-run`, so pass a real checkpoint dir or an
# existing placeholder path such as `configs/pilot_150m.yaml` when none exists yet)
./scripts/launch_hpc.sh pilot --dry-run
./scripts/launch_hpc.sh prod --dry-run
./scripts/launch_hpc.sh sft configs/pilot_150m.yaml --dry-run

# Launch multi-GPU runs (auto-resumes via --resume auto; handles SIGTERM/SIGUSR1)
./scripts/launch_hpc.sh pilot
./scripts/launch_hpc.sh prod
./scripts/launch_hpc.sh sft checkpoints/pilot_150m

# Analytical VRAM & wall-time sizing (set --world-size / --gpu-vram-gb to the available GPUs)
.venv/bin/python scripts/calc_hpc_batch.py --world-size 3 --gpu-vram-gb 80.0

# Direct single-GPU / debug pretraining
.venv/bin/python scripts/train.py --config configs/tiny_debug.yaml --output-dir runs/debug --strategy single --max-steps 20

# Direct SFT (local JSONL smoke)
.venv/bin/python scripts/sft.py --config configs/sft_general.yaml --init-from runs/debug \
  --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl --strategy single --no-compile --max-steps 5 --output-dir runs/sft_smoke

# Legacy single/N-GPU launcher (used by verify_multigpu_fsdp.sh)
NUM_GPUS=1 bash scripts/launch_pilot.sh --config configs/tiny_debug.yaml --output-dir runs/pilot_smoke --max-steps 10 --no-resume
```

### Data & Tokenizer Pipeline
```bash
# Validate data mix YAML offline (no network calls)
.venv/bin/python scripts/prepare_data.py --config configs/data_pilot_mix.yaml --validate-config

# Build memmap token shards from mix config (batched Rust encoding + 13-gram decontam)
.venv/bin/python scripts/prepare_data.py --config configs/data_pilot_mix.yaml --encode-batch-size 1024

# Train 50,304-vocab byte-level BPE tokenizer
.venv/bin/python scripts/train_tokenizer.py --config configs/data_pilot_mix.yaml --output-dir runs/tok_50k --vocab-size 50304 --max-bytes 1000000000

# Benchmark tokenizer compression & hygiene vs gpt2/cl100k_base
.venv/bin/python scripts/bench_tokenizer.py --tokenizer looped_50k=hf:tokenizers/looped_50k/tokenizer.json
```

### Ablations, Reasoning Benchmarks, Eval & Serving
```bash
# Controlled WikiText-103 local ablation (promoted stack)
.venv/bin/python scripts/ablate_local.py --name check_run --qk-norm --gated-attn --mtp --optimizer muon

# Multi-hop reasoning depth + KV-cache + CDB benchmark
.venv/bin/python scripts/bench_reasoning_depth.py --task modular --loss-mode trace --max-steps 4500

# Synthetic repeating-prefix depth scaling diagnostic (NOT real dataset shards)
.venv/bin/python scripts/eval_scaling.py --checkpoint checkpoints/pilot_150m --depths 1,2,4,8,16,32,64

# lm-eval fixed-depth + CDB Pareto sweep (halting_probe="coda" default)
.venv/bin/python scripts/eval_sweep.py --checkpoint checkpoints/pilot_150m \
  --tokenizer hf:tokenizers/looped_50k/tokenizer.json --tasks arc_challenge,hellaswag,gsm8k \
  --depths 4,8,16,32 --include-cdb --cdb-taus 5e-4,1e-3 --r-max 32

# CDB throughput + CopyOnExitCache parity verification gate
.venv/bin/python scripts/bench_cdb.py --verify

# Serve checkpoint (interactive CLI or OpenAI-compatible HTTP/SSE)
.venv/bin/python scripts/serve.py --checkpoint checkpoints/sft_general --mode cli --show-depth
.venv/bin/python scripts/serve.py --checkpoint checkpoints/sft_general --mode http --host 127.0.0.1 --port 8000
```

---

## 5. Configuration & Known Footguns

1. **`scripts/train.py` missing negation flags & MTP log field**: `train.py` only defines `--compile` and `--activation-checkpointing` as `store_true` — there are **no** `--no-compile` or `--no-activation-checkpointing` CLI flags (override in YAML instead; `sft.py` *does* have `--no-compile`, `--no-packing`, `--enable-mtp`). Also `train.py` logs `loss_main` and `loss_aux` only, omitting `loss_mtp` (whereas `sft.py` logs `loss_mtp`).
2. **`scripts/train.py` step-0 logging & dead helper**: `train.py` checks `step == 0` for initial logging (not `step == start_step` like `sft.py`), so resumed runs wait until the next `log_interval` boundary. `build_adamw_optimizer` defined in `train.py` is dead/unused (`optim.build_optimizer` is called instead).
3. **Gated code dataset in `configs/data_pilot_mix.yaml`**: `bigcode/starcoderdata` is gated on Hugging Face and requires `HF_TOKEN`. For ungated local ablations, substitute `bigcode/the-stack-smol-xl` (`data/python`, `data/c`, `data/rust`).
4. **Stale param-count comments & older docs**: `configs/pilot_150m.yaml` line 1 comments `~153M`, but actual unique parameter count is **`161,939,584`** (`161.9M`). `configs/prod_1b.yaml` is **`1,103,110,656`** (`1,103.1M`) after aligning `vocab_size` to `50304` (`docs/ABLATION_RESULTS.md` and `docs/REASONING_DEPTH_REPORT.md` cite pre-alignment `1,018.8M` at 32k).
5. **`scripts/calc_hpc_batch.py` unit label**: Computes memory in binary **GiB** (`1024**3`) but prints the label `GB`.
6. **`scripts/launch_pilot.sh` feature gap**: Uses `--resume auto`, traps `TERM`/`USR1`/`INT` with `LOOPED_TF_PREEMPT_FILE`/`DONE_FILE` (`PREEMPT_GRACE_SECONDS=300`), and exits `0` on confirmed preemption save, but lacks `--dry-run` and `TOKENIZERS_PARALLELISM=false`. Prefer `scripts/launch_hpc.sh` for multi-GPU / scheduled jobs.
7. **`SFTConfig` lacks `grad_accum` & linear resume skip**: `scripts/sft.py` always runs 1 micro-batch per optimizer step (no `grad_accum`). `SFTBatchLoader.load_state_dict` fast-forwards on resume by iterating `state.get("examples_consumed", target_batches * self.batch_size)` packed examples (CPU time scales linearly with step count).
8. **`scripts/eval_scaling.py` uses synthetic data**: Evaluates on `_make_val_batch` repeating-prefix random token batches, not real validation shards.
9. **`NonFiniteTracker.check_step(..., is_dist=False)`**: Both `train.py` and `sft.py` pass only the already-reduced `grad_norm` with `is_dist=False`, relying on distributed `clip_grad_norm_` to have synchronized non-finite gradients across ranks. Do not replace `clip_grad_norm_` with a rank-local norm without flipping `is_dist=True`.
10. **`prepare_data.py` mid-batch `--max-tokens` counters**: `docs_seen` and `docs_dropped_decontam` exclude buffered unflushed docs if `--max-tokens` is hit mid-batch; `dtype=uint16` strictly rejects `vocab_size > 65535`.
11. **FLOPs & KV memory reporting omissions**: `estimate_flops` omits MTP compute; `CopyOnExitCache.memory_footprint_bytes()` reports only the persistent main cache (scratch is reported separately via `scratch_memory_bytes()`).
12. **`ablation_runs/*.json` `decision` field**: The 13 WT103 / `core_bypass_*.json` files store `"PENDING"` (except `baseline.json`: `"BASELINE"`), while the 5 `reasoning_depth_*.json` files have no `decision` key; authoritative keep/reject decisions live in `docs/ABLATION_RESULTS.md` and `docs/REASONING_DEPTH_REPORT.md`.

---

## 6. Regression Guardrails & Lessons Learned

Do **not** re-introduce these already-tested and rejected changes without new hardware/mathematical justification:

| Subsystem | Rejected / Reverted Idea | Why It Failed (Measured) | Keep Instead |
|---|---|---|---|
| **Norms** (`norms.py`) | Fused `F.rms_norm` (Iter 1, 2, 9) | Iter 1 broke `test_compile` (`autocast(bf16)` promotes `F.rms_norm` output to fp32 -> graph split); Iter 2 (`autocast(False)`) regressed `+3.78` PPL; Iter 9 post-H1 was `-1.85%/-3.30%` tok/s. | Custom `RMSNorm` + widening guards in `model.py`. |
| **Loss / Triton** (`model.py`) | Eager PyTorch chunked CE (Iter 4); `exp2`/`log2` or `BLOCK_SIZE=8192/16384` or `num_warps=4/16` in Triton CE | Eager CE lost `-20.5%` tok/s; kernel is 100% memory-bound and larger blocks/warps hurt registers & GPU occupancy on the reference 80 GB datacenter GPUs (`25–75%` vs `87.5%`). | Triton in-place chunked CE (`chunk_size=1024, BLOCK_SIZE=4096, num_warps=8`). |
| **Compile** (`configs/*.yaml`) | `compile_mode="max-autotune"` or `"max-autotune-no-cudagraphs"` default | Plain `"max-autotune"` CUDA graphs fail on variable `r` / FSDP; `-no-cudagraphs` took 3.4×–4.7× longer to compile with identical tok/s. | `compile_mode="default"`. |
| **Optimizer** (`optim.py`) | Muon RMS scale `1.0 * sqrt(max(r,c))` (Iter 8); Polar Express NS5 (Iter 11); NS5 `.contiguous()` / col-major `out=` prealloc | Scale `1.0` overshot `+16.47` PPL; Polar Express failed 2-rank FSDP `1e-4` parity (`0.00010014`); `.contiguous()`/`out=` caused `~1.5–2e-3` cuBLAS drift & slower speed. | Quintic NS5 `(3.4445, -4.7750, 2.0315)`, RMS scale `0.5 * sqrt(max(r,c))`, row-major ping-pong scratch. |
| **Core Init & Arch** (`model.py`, `configs/`) | Scaling `norm_post` by `core_layers * r_mean` (Iter 13); `1-6-1` or `norm_post` init `0.05`/`0.10`; `use_stateloop=True` default | `core_layers*r_mean` was flat/+0.11 PPL & hurt depth gain; `1-6-1` regressed WT103 `+4.69` PPL; `init=0.05/0.10` regressed `+2.74..+10.49` PPL (and Pointer `k>=2` over unary `[HOP_ID]*k` stalled even without Core bypass); `StateLoop` regressed `+7.95` PPL on WT103. | `pilot_150m` `2-6-2`, `prod_1b` `4-6-4`, `core_norm_post_init_scale=0.02`, `core_norm_post_lr_mult=1.0`, `use_stateloop=False` (opt-in). |
| **Halting / Serving** (`halting.py`, `kv_cache.py`, `serving.py`) | Zero-shot `logit_lens` default; pre-allocated all-True bool mask for `B=1, q=1`; batched prompt prefill in `CDBStreamingEngine` | `logit_lens` was inverted on `Z_16` (`8–12×` more Core steps); non-`None` bool mask disabled fast SDPA (`-10.4%` tok/s); batched prefill breaks bit-exact CDB greedy parity. | `halting_probe="coda"` default; `mask=None` on `B=1, q=1`; per-token prefill. |
| **KV-Cache OOD Audit** (`kv_cache.py`) | Assuming `RecycledFinalStateCache` matches `ExactDepthCache` on unconverged OOD multi-hop chains | On `Z_16` `k=24`, `Recycled` & `CopyOnExit` both dropped `-6.25%` (`r=16`) / `-3.12%` (`r=32`), narrowing to `-1.56%` (`r=64`) due to overwriting unconverged Core K/V (not a scratch bug). | Keep `Recycled` default; audit deep OOD reasoning with `ExactDepthCache`. |
| **Data I/O** (`data.py`, `chat_template.py`) | Multi-worker `DataLoader` as `train.py` default; 4-slot pinned ring buffer; per-conversation `encode_batch` | Multi-worker `DataLoader` was `3.9×–5.0×` slower on local NVMe (IPC overhead); ring buffer had 0 gain over caching host allocator; per-conv `encode_batch` was slower than single cached `encode`. | Direct `MemmapShardDataset` pinned `uint16/32` DMA; cross-conv `encode_batch(chunk=64)`. |
| **Tokenizer** (`train_tokenizer.py`) | `max_token_length=16/32`; dropping `[\r\n]*` on punct; ` ?\p{L}+`; oversampling code/math past 55/25/15/5 | All regressed weighted B/tok or broke `:\n`/`self.`/indent merges (`TOKENIZER_OPT_LOG.md`). | `abl2_latex` regex, `min_frequency=2`, `max_token_length=None`, 55/25/15/5 mix. |
| **Literature Rejections** (`RESEARCH_DOSSIER.md`) | MeSH step-indexed routers; Ouro/LoopLM pretraining exit gate; RLT; Rectified Looped Transformer | Break depth extrapolation, flat-VRAM TBPTT, or token-parallel causal training. | Keep Log-Normal Poisson `r`, TBPTT, random `aux_step_idx`, inference KL+CDB. |

---

## 7. Verification Checklist & Git Conventions

### Subsystem -> Guarding Tests Map
- **Model / Norms / Recurrence / TBPTT**: `test_recurrence.py`, `test_norms_stability.py`, `test_tbptt_vram.py`, `test_upgrades.py`.
- **`torch.compile` / Triton CE / RoPE**: `test_compile.py`, `test_opt_compile.py` (must report `0` graph breaks and `0` `recompile_limit` warnings).
- **Optimizer / Hot Loop / Distributed**: `test_distributed.py`, `test_upgrades.py`, `test_opt_hotloop.py` (must preserve `1e-4` 2-rank FSDP Muon parity).
- **KV Cache / CDB / Serving**: `test_kv_equivalence.py`, `test_opt_serving.py`, `test_serve.py`, plus `scripts/bench_cdb.py --verify`.
- **Data / Tokenizer / Decontam / SFT**: `test_tokenizer.py`, `test_data_pipeline.py`, `test_decontaminate.py`, `test_sft.py`, `test_opt_dataloader.py`.
- **Checkpointing / Preemption / Launch / Telemetry**: `test_checkpoint_resume.py`, `test_preemption.py`, `test_telemetry.py`, `test_hpc_preflight.py`, `test_opt_hpc.py`, plus `launch_hpc.sh {pilot,prod,sft ...} --dry-run`.
- **Eval / Reasoning Depth**: `test_eval_adapter.py`, `test_eval_sweep.py`, `test_reasoning_depth.py`.

### Definition of Done
1. Run the targeted test files for every subsystem touched, then run the full suite (`flock /tmp/looped_tf_gpu.lock .venv/bin/pytest -v --tb=short`) and confirm `0` failures and `0` `recompile_limit` warnings.
2. Never weaken existing test tolerances or assertions (especially `1e-4` 2-rank FSDP Muon parity, flat TBPTT VRAM, `0` compile recompiles, and `padded_core_slots == 0`).
3. If modifying `halting.py`, `kv_cache.py`, or `serving.py`, run `.venv/bin/python scripts/bench_cdb.py --verify`.
4. If modifying `configs/*.yaml`, `scripts/launch_hpc.sh`, `checkpoint.py`, or `calc_hpc_batch.py`, run `./scripts/launch_hpc.sh pilot --dry-run`, `prod --dry-run`, and `sft <existing-ckpt-or-placeholder> --dry-run` (e.g. `configs/pilot_150m.yaml` since `--dry-run` enforces `-e` on `<ckpt>`).
5. Check `git status` to ensure no ignored or stray artifacts (`data/`, `checkpoints/`, `runs/`, temp files) are staged.

### Git Commit Conventions
- **Mainline (`main`)**: Conventional Commits `type(scope): imperative summary` (e.g., `feat(launch): ...`, `fix(kv_cache): ...`, `perf(all): ...`, `docs(agents): ...`, `chore: ...`).
- **Hill-climb optimization branches** (`opt/*`): `opt(iter-N): <change> | <measured metric deltas>` (e.g., `opt(iter-15): cache active_prev_log_p in ContinuousDepthBatcher | cdb 1992->2079 tok/s (1.38x at V=50304), ppl 374.60`).

---

## 8. Autonomous Training & Research Agent Mode

### Environment & Software Setup
- On a fresh distributed training node, inspect first: GPUs (`nvidia-smi`), CUDA / NCCL versions, Python / `uv` / `conda`, the job scheduler (if applicable), and scratch/home disk quotas.
- Create/activate the environment and install missing Python packages, CUDA-matched PyTorch wheels, or user-space tools without root. Keep the `.venv/bin/{python,pytest,torchrun}` convention from Section 1.
- Before every launch, save a reproducibility snapshot into the run directory: `git rev-parse HEAD`, SHA-256 of the config YAML(s), `nvidia-smi` output, and `uv pip list` / `pip freeze`.

### Researcher Workflow
- `MILESTONES.md` is the master roadmap and holds the post-pilot decision tree ("Autonomous Post-Pilot Decision Tree").
- For unfamiliar errors, scaling anomalies, or post-pilot upgrade evaluation: research docs, papers, and repo history (`git log`, `docs/*.md`, Section 6 guardrails) on your own, state a clear hypothesis, validate it with a cheap diagnostic or smoke test first, and log findings instead of guessing.

### Pilot Execution & Guardrails (`pilot_150m`)
- **Flow**: pre-flight (clean `main`, GPU health, disk quota, `data/pilot_mix_shards/` integrity via `sha256sum`, `./scripts/launch_hpc.sh pilot --dry-run`) → train & monitor (loss, grad norm, VRAM, step time, tok/s from `metrics.jsonl`) → read-only Day-1 diagnostics from `MILESTONES.md` (latent trajectory flip rate, ECE/Brier vs. `r`, strict `r > r_max` extrapolation) → handoff report.
- **Auto-abort**: stop immediately on `NaN`/`Inf`, unrecoverable OOM, or NCCL deadlock. Also abort if grad norm stays `> 5×` its baseline for `10+` steps, loss rises monotonically for `50+` steps, or tok/s drops `> 30%` for `> 15 min`. (The built-in `NonFiniteTracker` already aborts after 5 consecutive non-finite steps.)
- **Recovery**: auto-resume (`--resume auto`) up to **2×** on transient infra faults, from the latest verified checkpoint.
- **Disk hygiene**: keep only the **best** + **last 2** rolling checkpoints; prune older ones only after verifying the newest checkpoint is readable. `configs/pilot_150m.yaml` sets `keep_last_n: 3` and `checkpoint.py` prunes the rolling set itself, so until a change to that is approved (Ask First), keep the built-in last 3 and preserve the best one by copying it outside `checkpoints/`; do not delete inside `checkpoints/` while training runs. Pause if free disk is `< 15%` or `< 100 GB`.

### Boundaries
- **Always**: bootstrap/fix software environments, run pre-flight checks, launch and monitor training, prune old checkpoints (as above), auto-resume up to 2× on infra faults, run read-only Day-1 evals, and do autonomous research and diagnostics.
- **Ask first**: any hyperparameter, code, or config change; retrying after numerical divergence or after more than 2 infra failures; a disk-quota breach; creating post-pilot bake-off branches from `MILESTONES.md`.
- **Never**: modify `main` source, configs, tests, or `data/pilot_mix_shards/` before `pilot_150m` completes; touch or merge `feat/dory2-upgrades` (its post-pilot retry is an ask-first bake-off); change `halting_probe="coda"`; commit secrets or tokens.

### Distributed & Offline Environment Guardrails
- **Offline-first compute nodes**: assume compute nodes may have restricted or no outbound internet. Stage wheels, tokenizers, and datasets on shared storage from an internet-enabled node before launching jobs. Default to `WANDB_MODE=offline` alongside the local `metrics.jsonl` logging (the repo has no WandB dependency today; `TelemetryLogger` JSONL is the source of truth).
- **Shard checksum verification**: during pre-flight, verify `data/pilot_mix_shards/` against a `SHA256SUMS` manifest generated locally before upload (`sha256sum -c`). Keep the manifest outside the shard directory so the shards stay untouched. Abort the launch if any shard is missing or fails validation.
- **Wall-time & checkpoint cadence**: check the job scheduler's max job wall-time (if applicable) before launching. Rolling checkpoints should land every ~30–60 minutes to limit lost GPU time on preemption, and a clean resume from the latest checkpoint must be verified. Note: `configs/pilot_150m.yaml` uses `checkpoint_interval: 1000` steps, about `2.6h` at the planned `~13.4h` / 5,053 steps (~190–380 steps would hit 30–60 min). Changing it is a config change (ask first); until then, rely on the `SIGTERM`/`SIGUSR1` preemption checkpoint and size jobs against the wall-time limit.
- **Git & secrets boundary**: treat the training node as read-only for Git unless it is explicitly configured with a scoped deploy key or PAT. Never write credentials into repo files, logs, or scripts, and ask before pushing branches from the training node.
