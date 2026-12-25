# Looped Transformer — Milestones

> Do not advance to the next phase until every acceptance gate in the current phase passes.

## Frozen Invariants

- **Architecture**: `Prelude -> Core -> Coda` (`src/looped_tf/{model,attention,blocks,halting,kv_cache}.py`).
- **Tokenizer & Vocab**: `tokenizers/looped_50k/tokenizer.json`, `vocab_size = 50304`; reserved IDs `<|endoftext|>=0`, `<|pad|>=1`, `<|im_start|>=2`, `<|im_end|>=3`, `<|think|>=4`, `<|/think|>=5`.
- **Adaptive Compute**: `halting_probe="coda"`, `RecycledFinalStateCache`, `ContinuousDepthBatcher`.
- **Optimizer / Distributed / Loss**: Hybrid Muon + AdamW (`fused=True`), FSDP1 `FULL_SHARD`, Triton chunked `lm_head` + CE (`ignore_index=-100`).
- **Target Hardware**: `3× NVIDIA A100-80GB` (240 GB VRAM).
- **Test Baseline**: `.venv/bin/pytest -q` 100% green (`128+` tests, `0` `torch.compile` graph breaks or recompile warnings).

## Phase 5 — HPC Pilot Canary (`configs/pilot_150m.yaml`) `[NEXT — JAN 27]`

**Tasks**
- [ ] Pack `data/pilot_mix_shards/` as uncompressed `.tar`, verify `sha256sum` on cluster, clone repo, install `.venv`, pass `./scripts/launch_hpc.sh pilot --dry-run`.
- [ ] Pretrain 5,053 steps (2.98B tokens, ~13.9h): `./scripts/launch_hpc.sh pilot`.
- [ ] Pilot SFT on `configs/sft_general.yaml`: `./scripts/launch_hpc.sh sft checkpoints/pilot_150m/model.safetensors`.
- [ ] Adaptive-depth sanity check: `scripts/serve.py --checkpoint <sft_ckpt> --show-depth` — confirm exit depth `r_t` increases on math/code vs. simple prose.

**Acceptance Gates**
- [ ] Steps 1–100: `0` `torch.compile` recompiles, `0` NaN/Inf spikes, peak VRAM `≤ 55 GB/GPU`, steady MFU `≥ 30%`.
- [ ] Smooth val loss convergence from `~10.8` (`ln 50304`) to target pilot PPL.
- [ ] Clean preemption + `--resume auto` verified if cluster timeout occurs.

## Phase 6 — 1.1B Pretraining & Mid-Training (`configs/prod_1b.yaml`)

**Staged Dataset Strategy (Stages 1–2)**
1. **Stage 1 — Base Pretraining (85–90% of `prod_1b` token budget):**
   - Do NOT replace broad web data with narrow "quality-only" sets from Step 0 (avoids style overfitting and world-knowledge gaps).
   - Use a high-quality filtered web backbone (research best from internet at that time) blended with clean code and math corpora (~60–70% filtered web, ~20–25% code, ~10–15% math/stem) to build broad fluency and world knowledge.
2. **Stage 2 — Mid-Training / Annealing (Final 10–15% of `prod_1b` tokens during LR decay):**
   - Swap to **strictly highest-quality sets** (curated textbooks, clean math/code, synthetic reasoning traces, and high-signal technical data) while decaying the learning rate to sharpen reasoning and benchmark performance without losing general fluency.

**Tasks**
- [ ] Add WSD LR schedule (`lr_schedule: "wsd"`: linear warmup → constant stable LR → configurable decay) in `src/looped_tf/config.py` and `scripts/train.py` (enables pause/eval/budget extension or MoE upcycling).
- [ ] Optimizer safety (`src/looped_tf/optim.py`): verify `HybridMuonAdamW` uses Moonlight shape-adjusted RMS scaling (`0.2 · √max(A, B)`) with decoupled weight decay.
- [ ] **MuonClip / QK-Clip safeguard** (`src/looped_tf/optim.py`): add as a drop-in safeguard if attention logit spikes appear at `r_mean=32` — track per-head max attention logit `S_max^h` and rescale `W_q^h, W_k^h` by `√(τ / S_max^h)` when `S_max^h > τ` (`τ = 100`).
- [ ] Build 15B–30B token shards on HPC (FineWeb-Edu, StarCoderData / The Stack v2, FineMath, Cosmopedia v2).
- [ ] Stage 1 (Stable): launch `./scripts/launch_hpc.sh prod` at constant LR after `warmup_steps`.
- [ ] Stage 2 (Annealing, final 10–15% tokens): run WSD decay on high-density reasoning/math (`OpenR1-Math-220k`, `OpenThoughts3`) and clean code (`Python-Edu`).

**Acceptance Gates**
- [ ] `tests/test_wsd.py`: schedule math + exact checkpoint resume across warmup, stable, and decay boundaries.
- [ ] Measurable held-out val PPL drop during annealing on math, code, and prose.

## Phase 7 — Post-Training Stack (1.1B)

### 7A — Grounded, Tool-Use & Abstention SFT (`src/looped_tf/chat_template.py`, `src/looped_tf/sft_data.py`, `scripts/sft.py`, `configs/sft_prod.yaml`)

**Staged Dataset Strategy (Stage 3 — SFT, `scripts/sft.py`)**
- Strictly ultra-clean, zero-filler demonstrations: multi-turn chat, `<|think|>` reasoning traces, grounded/tool-use demonstrations (with tool-output loss masking), and ~5–10% calibrated abstention examples.

**Tasks**
- [ ] Add structured tool-call/tool-response formatting (`<|tool_call|>` / `<|tool_response|>` or ChatML `tool` role); mask all tool-response tokens with `labels = -100`.
- [ ] Build `configs/sft_prod.yaml` mix: SmolTalk / Tulu-3-SFT-Mix general chat, grounded QA/RAG with citations, multi-turn tool use, ~5–10% honesty/abstention on unanswerable/missing-context/false-premise prompts, ~15% `<|think|>...<|/think|>` reasoning traces.

**Acceptance Gate**
- [ ] `tests/test_sft_tools.py`: 100% of system, user, tool-response, and `<|pad|>` tokens masked (`-100`); assistant text, `<|think|>`, `<|/think|>`, tool-call invocations, and closing `<|im_end|>` unmasked.

### 7B — Verifiable-Reward RL / DAPO & Dr. GRPO (`scripts/rlvr.py`, `src/looped_tf/verifiers.py`)

**Tasks**
- [ ] Critic-free RLVR (`G ∈ {4, 8}` completions/prompt, KL regularization to SFT reference), replacing vanilla GRPO defaults with DAPO & Dr. GRPO fixes:
  - **Clip-Higher (DAPO)**: asymmetric clip bounds (`ε_low = 0.2`, `ε_high = 0.28`) to prevent entropy collapse.
  - **Unbiased Advantage & Token-Level Loss (Dr. GRPO / DAPO)**: `Â_i = r_i - mean(r)` (no `1/|y_i|` or group-std division); normalize loss over total batch tokens.
  - **Dynamic Sampling (DAPO)**: drop/resample prompt groups where all `G` completions score identically (`0%` or `100%`).
  - **GSPO note**: if upcycling to `4B` MoE later (Phase 8), switch to sequence-level importance ratios.
- [ ] Deterministic verifiers in `src/looped_tf/verifiers.py`: math (`sympy` + boxed extraction), code (sandboxed Python + timeouts + unit tests), tool use (strict JSON/schema validation).
- [ ] **Unpenalized CoT (Mandatory)**: score final answer after `<|/think|>` only; never attach length/style/monitor penalties to `<|think|>...<|/think|>` or penalize CDB exit depth `r_t`.
- [ ] **Asymmetric Calibration Reward**: `+1.0` verified correct, `0.0` explicit well-formatted abstention, `-1.0` confident incorrect (incentivizes abstention at confidence `< 50%`).

**Acceptance Gate**
- [ ] `tests/test_rlvr.py`: unit tests for all verifiers + `+1 / 0 / -1` scoring; assert gradients flow through `<|think|>` via sequence-level outcome reward with zero auxiliary penalties on `<|think|>` or `r_t`; 2-step offline tiny-model GRPO smoke test (finite loss, valid KL, checkpoint save/reload).

### 7C — Pairwise Preference Tuning (`scripts/dpo.py`)

**Tasks**
- [ ] Post-RLVR DPO / SimPO on preference pairs (e.g., UltraFeedback), small `β ∈ [0.05, 0.1]` + small SFT NLL anchor on chosen responses to preserve RLVR gains.

**Acceptance Gate**
- [ ] `tests/test_dpo.py`: DPO/SimPO loss parity, assistant-only masking on chosen/rejected pairs, 3-step offline smoke test with decreasing loss and `0` `torch.compile` recompiles.

### 7D — Adaptive Depth Calibration *(Optional, Post-Training / Inference — `src/looped_tf/halting.py`)*

**Tasks**
- [ ] Optional post-training calibration to avoid under-allocating recurrence loops on hard queries: either two-stage learned exit-gate training (entropy-regularized uniform prior → adaptive gate) or calibrating a per-domain `r_min` / exit threshold (`tau`) on ~200 unlabelled prompts.

## Phase 8 — Optional Post-1.1B Scaling *(start only after Phase 7 is evaluated and green)*

- [ ] Open-weights distillation (`scripts/distill_data.py`): batched vLLM on `3× A100-80GB` using Apache 2.0 teachers (e.g., research from internet best agents at that time) for targeted on-policy SFT/RLVR data.
- [ ] Sparse upcycling (`1.1B` dense → `4B` MoE): branch from Phase 6 WSD stable checkpoint, duplicate FFNs to `E = 8` experts (top-2 active, load-balanced router), continue pretraining (~1.4B active FLOPs).

## Agent Operating Rules

- **Offline-first testing**: lazy-import `datasets`/external hub deps; every new script ships a fast offline `pytest` smoke test.
- **Benchmark-or-revert**: keep optimizations only with logged before/after speedup or VRAM win.
- **Zero math drift**: never silently alter `vocab_size`, `halting_probe="coda"`, or pretraining loss math.
- **Git hygiene**: keep `data/`, `runs/`, `checkpoints/` gitignored; always track `configs/`, `tokenizers/looped_50k/`, `tests/`.
