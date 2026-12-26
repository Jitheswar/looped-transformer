# Looped Transformer — Milestones

> Do not advance to the next phase until every acceptance gate in the current phase passes.

## Frozen Invariants

- **Architecture**: `Prelude -> Core -> Coda` (`src/looped_tf/{model,attention,blocks,halting,kv_cache}.py`).
- **Tokenizer & Vocab**: `tokenizers/looped_50k/tokenizer.json`, `vocab_size = 50304`; reserved IDs `<|endoftext|>=0`, `<|pad|>=1`, `<|im_start|>=2`, `<|im_end|>=3`, `<|think|>=4`, `<|/think|>=5`. **All `50,304` IDs (`0..50303`) are occupied** (0 spare slots).
- **Adaptive Compute**: `halting_probe="coda"`, `RecycledFinalStateCache`, `ContinuousDepthBatcher`.
- **Optimizer / Distributed / Loss**: Hybrid Muon + AdamW (`fused=True`), FSDP1 `FULL_SHARD`, Triton chunked `lm_head` + CE (`ignore_index=-100`).
- **Reference Hardware**: configs are sized for a distributed training node with `3` GPUs × `80 GB` (`240 GB` total VRAM); scale `world_size`, micro-batch, and grad accumulation to the available GPUs.
- **Runtime**: Python `>=3.10`, PyTorch `>=2.5.0` (required for native SDPA `enable_gqa`).
- **Test Baseline**: `.venv/bin/pytest -q` 100% green (`171` core + `78` Pass-1 audit = `249` pre-Pass-2 baseline, plus Pass-2 audit suites; `0` `torch.compile` graph breaks or recompile warnings).

## Evaluation & Reporting Hygiene — Recurrence-Depth Extrapolation (`arXiv:2611.35712`)

- **Rule (applies to all `pilot_150m` and `prod_1b` reporting)**: a gain at a higher inference depth counts as **recurrence-depth extrapolation** only when it is measured strictly **beyond the maximum loop depth seen in training** (e.g. if training clamps at `r_max = 32`, evaluate at `r = 48, 64, 96`). Gains at depths up to the training `r_max` are reported as **in-distribution depth gain**, not extrapolation.
- **Current configs**: both `configs/pilot_150m.yaml` and `configs/prod_1b.yaml` sample training depths clamped to `r_max = 64` (`sampling.py`). So the existing `val_ppl_r64 ≤ val_ppl_r32 + 0.5` checks in the Phase 5 and Phase 6 gates measure in-distribution stability at `r_max`. Extrapolation claims need evaluations at `r > 64` (e.g. `r = 96, 128`), and reports must state the training `r_max` next to every depth result.
- **Synthetic-eval caution — dynamic operand location (`arXiv:2612.12889`)**: looped models extrapolate well on **fixed-offset** tasks but degrade when operands must be **located dynamically at variable positions** (e.g. ragged trees, or streams with decoys). Do not treat fixed-offset synthetic results (e.g. `synthetic_tasks.py` `PointerChasingGenerator` / `ModularChainGenerator`, `scripts/eval_scaling.py` repeating-prefix batches) as proof of general reasoning; pair them with variable-position or decoy variants and real held-out benchmarks.

## Phase 5 — Pilot Canary (`configs/pilot_150m.yaml`) `[NEXT — JAN 27]`

**Tasks**
- [ ] Pack `data/pilot_mix_shards/` as uncompressed `.tar` (rebuild first with token-deficit mixing & content-hash train/val split if replacing legacy shards), verify `sha256sum` on the target node, clone repo, install `.venv`, pass `./scripts/launch_hpc.sh pilot --dry-run`.
- [ ] Pretrain 5,053 steps (2.98B tokens, ~13.4h @ 35% MFU): `./scripts/launch_hpc.sh pilot`.
- [ ] Pilot SFT on `configs/sft_general.yaml`: `./scripts/launch_hpc.sh sft checkpoints/pilot_150m/model.safetensors`.
- [ ] Adaptive-depth sanity check: `scripts/serve.py --checkpoint <sft_ckpt> --show-depth` — confirm exit depth `r_t` increases on math/code vs. simple prose.
- [ ] Unconditional preemption & resume drill on the target GPU environment: send `SIGUSR1`/`SIGTERM` mid-run, confirm launcher exits `0` after clean checkpoint save, then restart with `--resume auto` and verify seamless continuation.

**Acceptance Gates**
- [ ] Steps 1–100: `0` `torch.compile` recompiles, `0` NaN/Inf spikes, peak VRAM `≤ 55 GB/GPU`, steady MFU `≥ 30%`.
- [ ] Held-out val convergence (`data/pilot_mix_shards/val_0000.bin`): loss drops smoothly from `~10.83` (`ln 50304`) to **`val_ppl_r32 ≤ 30.0`** (loss `≤ 3.40`) on `pilot_150m` (`2.98B` tokens), with **`val_ppl_r32 < val_ppl_r4`** (positive depth gain) and `val_ppl_r64 ≤ val_ppl_r32 + 0.5` (stable extrapolation).
- [ ] **Unconditional** preemption + `--resume auto` drill passes on the target GPU environment: clean exit `0`, zero skipped/duplicated steps, finite weights, and checkpoint metadata valid.

### Post-Pilot Diagnostic — Latent Reasoning Trajectory Check (`arXiv:2610.18127`) *(run immediately after `pilot_150m` finishes)*

- [ ] Lightweight, read-only diagnostic on the finished `pilot_150m` checkpoint (no training, no change to the frozen baseline): log **per-iteration top-1 token flip rates** and **accuracy across `r = 1..32`** on held-out val (`data/pilot_mix_shards/val_0000.bin`) to check whether the Core improves steadily with depth or degrades past the early iterations.
  - The same study reports that post-hoc confidence/KL readouts match or beat learned exit gates, which supports the locked `halting_probe="coda"` choice (see 7D's learned-exit-gate caveat).
  - Feed the result into Phase 6 depth settings (`r_mean`, `r_max`, Delayed Mixed Depth) and 7D `r_min` / `tau` calibration.
- [ ] **Calibration vs. loop depth (`arXiv:2612.36998`, `scripts/eval_sweep.py`)**: add **ECE and Brier score vs. loop depth `r`** as a post-pilot eval metric, to measure whether extra recurrence improves self-assessment and calibration compared with longer explicit CoT. Report it per fixed depth and for CDB, with the training `r_max` stated (see Evaluation & Reporting Hygiene). This is a new metric to add later; `eval_sweep.py` does not compute it today.

## Autonomous Post-Pilot Decision Tree

> Locked execution order once `pilot_150m` finishes. Each step's phase gates, the Frozen Invariants, and every caveat in the linked items still apply; this order does not override them or any item marked as needing explicit approval.

1. **Day-1 post-pilot diagnostics (`scripts/eval_sweep.py`)**: latent trajectory flip-rate check (`2610.18127`), ECE / Brier vs. `r` (`2612.36998`), and strict `r > r_max` extrapolation (`2611.35712`; `r > 64` for current configs).
   - *If norms drift or accuracy degrades past early loops*: apply DeepLoop (`2607.13491`) first, then FPRM (`2606.18206`) or STARS (`2605.26733`), before scaling.
2. **Zero-retraining serving (`serving.py`)**: benchmark Late Entry + Wake Verification (`2611.24576`) and TAPS (`2609.36653`) on the finished `pilot_150m` checkpoint; each must pass the exact-parity check against the fixed-depth path. Fall back to Self-Speculative Decoding / LoopFold (`2610.35556`) if decode latency is still a bottleneck.
3. **Pre-`prod_1b` Core & optimizer bake-off**, in priority order: **OLT (`2612.24410`) → Rectified Looped Transformer (`2611.16265`) → Inkling 2 Mini Cross-Pass → Polyphase (`2612.39608`)**, all before retrying `feat/dory2-upgrades` (Adaptive-Delta). Optional `optim.py` bake-off: MeqMuon (`2609.35701`). Keep `halting_probe="coda"` locked.
4. **Phase 7B RLVR (`scripts/rlvr.py`)**: baseline DAPO / Dr. GRPO (unpenalized CoT, fixed `r` per prompt group) → upgrade with **RLTT (`2602.10520`)** + Dory 2.0 difficulty-aware loop routing.
5. **Phase 8 (post-RL & MoE)**: on-policy depth distillation (`r = 32` regression `≤ 1.0 pp` guard) → MoE sparse upcycling (use the Tying the Loop variant if VRAM / checkpoint size is tight).

## Phase 6 — 1.1B Pretraining & Mid-Training (`configs/prod_1b.yaml`)

**Compute Budget & Config Reconciliation**
- Current `configs/prod_1b.yaml` points at `data/pilot_mix_shards` (`2.98B` train tokens) with `total_steps: 2527` (`1,179,648` tok/step @ 3 GPUs) → **`~132.9h` (`~5.5 days`)** on the reference 3-GPU × 80 GB node at 35% MFU.
- Scaling to **`15B–30B` tokens** requires **`12,716–25,431` steps** and **`~669–1,337h` (`~28–56 days`)** on the reference 3-GPU × 80 GB node at 35% MFU. Reconcile the target token budget against the actual GPU allocation before launching Stage 1 (update `total_steps`, `warmup_steps`, `data_dir`, and compute/hardware plan accordingly).

**Staged Dataset Strategy (Stages 1–2)**
1. **Stage 1 — Base Pretraining (85–90% of `prod_1b` token budget):**
   - Do NOT replace broad web data with narrow "quality-only" sets from Step 0 (avoids style overfitting and world-knowledge gaps).
   - Use a high-quality filtered web backbone (research best from internet at that time) blended with clean code and math corpora (~60–70% filtered web, ~20–25% code, ~10–15% math/stem) to build broad fluency and world knowledge.
2. **Stage 2 — Mid-Training / Annealing (Final 10–15% of `prod_1b` tokens during LR decay):**
   - Swap to **strictly highest-quality sets** (curated textbooks, clean math/code, synthetic reasoning traces, and high-signal technical data) while decaying the learning rate to sharpen reasoning and benchmark performance without losing general fluency.
   - **Multi-epoch headroom note (`arXiv:2612.13385`)**: weight-shared cycle-order looping (our Core design) acts as a structural regularizer under multi-epoch repetition (up to `8×` repetition gave lower validation loss than unlooped baselines). This gives headroom to **repeat high-quality math/code corpora** in Stage 2 rather than diluting them. Still track held-out val PPL per domain as epochs increase, and keep repeated sets decontaminated.

**Delayed Mixed Depth Schedule (Dory 2.0 drop-in — `prod_1b` only; the Jan 27 `pilot_150m.yaml` baseline stays frozen)**
1. **Shallow phase — first 50% of Stage 1 tokens:** train at a low fixed loop depth (`r = 1`, or a low `r_mean` such as `2–4`) to build broad representations cheaply. The mandatory `[s, e]` adapter injection, noise-initialized `s_0`, and Coda path stay unchanged; only the sampled `r` changes.
2. **Mixed-depth phase — second 50% of Stage 1 tokens + all of Stage 2 (annealing):** switch to the standard Log-Normal Poisson sampler with `r_mean = 32` / `r_max = 64`, targeting **`~1.3×` the shallow-base compute** instead of deep looping for the full run (the exact ratio is reported from `estimate_tbptt_step_flops`, not assumed).
- **Boundary contract (`configs/prod_1b.yaml`, `src/looped_tf/config.py`, `scripts/train.py`):**
  - Add an explicit config block (e.g. `depth_schedule: {mode: "delayed_mixed", switch_token_frac: 0.5, shallow_r: 1}`) that defaults to *off*, so existing configs and the pilot baseline behave exactly as before.
  - The active depth phase must be a **pure function of the global step / tokens consumed** (never of wall-clock or in-memory counters), so `--resume auto` recomputes it identically. Record the schedule and the switch step in checkpoint metadata and fail loudly if a resumed config disagrees with it.
  - The shallow→mixed switch happens **within the same Stage-1 shards** and must **not** reset the `MemmapShardDataset` cursor `{shard_idx, token_offset, epoch}`, the optimizer, the WSD scheduler, or the `sample_depths_distributed` RNG state. Only the later Stage-2 shard swap resets the dataset cursor, as described below.
  - With `r = 1`, the TBPTT warmup is empty and the `aux_step_idx` window `[max(0, r - k_bptt), r - 1)` is empty too: the shallow phase must skip or zero-weight `loss_aux` explicitly instead of sampling from an empty range. Rank-0 sampling + 1 broadcast per optimizer step must still hold in both phases.
  - Re-check `0` `torch.compile` recompiles and flat TBPTT VRAM across the switch (`r = 1` → `r_max = 64`).

**Tasks**
- [ ] Implement the opt-in **Delayed Mixed Depth** schedule above (`config.py`, `sampling.py`, `scripts/train.py`, `configs/prod_1b.yaml`), including checkpoint metadata and the boundary contract.
- [ ] Reconcile `configs/prod_1b.yaml` token target & allocation: either confirm a smaller budget (e.g. `3B–6B` tokens) or update `data_dir`, `total_steps` (`12,716` for 15B / `25,431` for 30B), `warmup_steps`, and multi-job wall-time plan (`~28–56 days` on the reference 3-GPU × 80 GB node, or add nodes/GPUs).
- [ ] Expand decontamination (`src/looped_tf/decontaminate.py`, `configs/data_pilot_mix.yaml`): extend `SUPPORTED_BENCHMARKS` beyond `arc_challenge`, `hellaswag`, `gsm8k` to include **`MATH`** (and any additional Phase 7 eval sets, e.g., HumanEval/MBPP/MMLU), handle short items (`< 13` words), and invalidate/rebuild cached indexes whenever the benchmark list changes.
- [ ] Add WSD LR schedule (`lr_schedule: "wsd"`: linear warmup → constant stable LR → configurable decay) in `src/looped_tf/config.py` and `scripts/train.py` (enables pause/eval/budget extension or MoE upcycling).
- [ ] Optimizer scaling (`src/looped_tf/optim.py`): keep verified **RMS-matching LR scale `0.5 · √max(rows, cols)`** with decoupled weight decay (already implemented and validated in `docs/OPTIMIZATION_LOG.md` Iter 5: `val_ppl_r32` `392.90 → 376.68`; do **not** revert to Moonlight's `0.2 · √max(A, B)` or raise to `1.0` which overshot `+16.47` PPL).
- [ ] **MeqMuon optimizer bake-off (`arXiv:2609.35701`, optional, post-pilot, before launching `configs/prod_1b.yaml`)**: evaluate **MeqMuon** (Matrix-Equilibrating Muon) as an opt-in `optim.py` candidate against the current Hybrid Muon + AdamW, targeting faster convergence and smaller FSDP optimizer state by eliminating second-moment state.
  - Opt-in only (e.g. a new `optimizer` enum value); the default stays the verified quintic NS5 + RMS scale `0.5 · √max(rows, cols)` (`AGENTS.md` Section 6).
  - Gate: at matched tokens (`scripts/ablate_local.py` scale), equal or lower `val_ppl_r32`, measured optimizer-state bytes/GPU and tok/s, 2-rank FSDP parity within `1e-4`, sharded DCP resume, and `_ADAMW_ONLY_TOKENS` routing unchanged.
- [ ] **Scaling stability — DeepLoop visit-aware residual scaling (`arXiv:2607.13491`, conditional)**: scale residual branches by total parameter visits (`r × L`) instead of the nominal layer count `L`. **Designated first-line fix** if scaling from `pilot_150m` to `prod_1b`, or pushing `r_max = 64`, triggers loss spikes or activation-norm drift; FPRM (`arXiv:2606.18206`) and STARS (`arXiv:2605.26733`) in the Post-Pilot Research Backlog are the next fallbacks.
  - **Prior-result caveat**: `AGENTS.md` Section 6 records that scaling Core `norm_post` init by `core_layers * r_mean` (Iter 13) was flat / `+0.11` PPL and hurt depth gain on stable runs. Apply DeepLoop only when the trigger above fires, as an opt-in config change, and re-check depth gain (`val_ppl_r32 < val_ppl_r4`) and the extrapolation rule against the unscaled run.
- [ ] **QK-Norm gain clipping safeguard** (`src/looped_tf/optim.py`, `src/looped_tf/attention.py`): both `pilot_150m.yaml` and `prod_1b.yaml` enable `use_qk_norm: true` (`RMSNorm(head_dim)` before RoPE/SDPA), so rescaling `W_q^h`/`W_k^h` (vanilla MuonClip/QK-Clip) is **cancelled out by QK-Norm** and ineffective. If attention logit spikes appear at `r_mean=32`, clip/rescale the **QK-Norm learnable gain weights** (`q_norm.weight`, `k_norm.weight`) instead. Note the **SDPA visibility constraint**: fused FlashAttention/SDPA does not expose per-head max attention logits `S_max^h`, so monitoring requires either a periodic diagnostic eager/math attention pass or a custom Triton kernel returning `lse`/max logits.
- [ ] Build Stage-1 & Stage-2 token shards on the target environment (FineWeb-Edu, StarCoderData / The Stack v2, FineMath, Cosmopedia v2; Stage 2: `OpenR1-Math-220k`, `OpenThoughts3`, `Python-Edu`).
  - **Source access caveat**: **The Stack v2** and **Python-Edu** ship **Software Heritage (`blob_id`) file IDs**, NOT raw source text — fetch file contents from Software Heritage S3 (or a pre-materialized text mirror such as `starcoderdata` / `the-stack-smol-xl`) before running `scripts/prepare_data.py`, rather than assuming direct `hf:` text streaming.
- [ ] Stage 1 (Stable): launch `./scripts/launch_hpc.sh prod` at constant LR after `warmup_steps`.
- [ ] Stage 2 (Annealing, final 10–15% tokens): swap `data_dir` to Stage-2 shards and run WSD decay.
  - **Dataset cursor handling on shard swap**: `MemmapShardDataset` persists `{shard_idx, token_offset, epoch}` in `rank_<r>_state.pt`. Add an explicit flag/behavior to reset the dataset cursor to `{shard_idx: 0, token_offset: 0, epoch: 0}` on shard swap while preserving model, optimizer, step, and WSD scheduler state.

**Acceptance Gates**
- [ ] `tests/test_wsd.py`: schedule math + exact checkpoint resume across warmup, stable, and decay boundaries (including shard-swap cursor reset).
- [ ] **Controlled annealing gate**: Stage-2 WSD decay achieves lower held-out val PPL on math, code, and prose than a **matched Stage-1-mix control run** (identical WSD decay on Stage-1 shards, isolating data-quality gain from LR decay alone).
- [ ] Clean decontamination report covering `arc_challenge`, `hellaswag`, `gsm8k`, and `MATH`.
- [ ] `tests/test_depth_schedule.py`: depth phase is a deterministic function of global step; preemption + `--resume auto` exactly at, just before, and just after the shallow→mixed switch reproduces the uninterrupted loss trajectory (`|Δloss| = 0` on CPU fp32) with an unchanged dataset cursor; `loss_aux` is handled for `r = 1`; `0` recompiles across the switch; schedule off ⇒ bit-identical to current behavior.
- [ ] **Delayed-mixed-depth ablation gate** (`scripts/ablate_local.py` scale before `prod_1b`): at matched tokens, delayed mixed depth reaches `val_ppl_r32` within `≤ 1%` of the full-run mixed-depth control with `val_ppl_r32 < val_ppl_r4` and `val_ppl_r64 ≤ val_ppl_r32 + 0.5` (depth gain and extrapolation preserved), and logs the measured compute / wall-clock saving.

## Phase 7 — Post-Training Stack (1.1B)

### 7A — Grounded, Tool-Use & Abstention SFT (`src/looped_tf/chat_template.py`, `src/looped_tf/sft_data.py`, `scripts/sft.py`, `configs/sft_prod.yaml`)

**Staged Dataset Strategy (Stage 3 — SFT, `scripts/sft.py`)**
- Strictly ultra-clean, zero-filler demonstrations: multi-turn chat, `<|think|>` reasoning traces, grounded/tool-use demonstrations (with tool-output loss masking), and ~5–10% calibrated abstention examples.

**Tasks**
- [ ] Structured tool-call/tool-response formatting: **all `50,304` IDs in `looped_50k` are already occupied** — adding new `<|tool_call|>` / `<|tool_response|>` special tokens *after* pretraining requires resizing `tok_emb`/`lm_head` and violates frozen `vocab_size=50304`. Either (a) **use the ChatML `tool` role** (`<|im_start|>tool\n...<|im_end|>\n` using existing IDs `2`/`3` plus structured JSON/XML tool-call blocks inside assistant turns), or (b) reserve slots **before** Phase 5/6 pretraining if retraining the tokenizer. Mask all tool-response tokens with `labels = -100`.
- [ ] Build `configs/sft_prod.yaml` mix: SmolTalk / Tulu-3-SFT-Mix general chat, grounded QA/RAG with citations, multi-turn tool use, ~5–10% honesty/abstention on unanswerable/missing-context/false-premise prompts, ~15% `<|think|>...<|/think|>` reasoning traces.

**Acceptance Gate**
- [ ] `tests/test_sft_tools.py`: 100% of system, user, tool-response, and `<|pad|>` tokens masked (`-100`); assistant text, `<|think|>`, `<|/think|>`, tool-call invocations, and closing `<|im_end|>` unmasked.
- [ ] Eval gate vs. Phase 6 base: tool-call JSON/schema validity `≥ 90%` on held-out tool-use prompts; held-out unanswerable-prompt abstention rate `≥ 70%` with answerable-prompt false-abstention rate `≤ 10%`; positive gain on `arc_challenge`, `hellaswag`, `gsm8k`, and `MATH` over base checkpoint (exact deltas logged).

### 7B — Verifiable-Reward RL / DAPO vs. Dr. GRPO (`scripts/rlvr.py`, `src/looped_tf/verifiers.py`)

**Tasks**
- [ ] Critic-free RLVR (`G ∈ {4, 8}` completions/prompt), selecting **one** explicitly configured objective rather than mixing incompatible defaults:
  - **DAPO**: **drops the KL penalty (`β_KL = 0`)**, uses asymmetric **Clip-Higher** bounds (`ε_low = 0.2`, `ε_high = 0.28`), **token-level loss** (averaged over all valid generated tokens in the batch), **dynamic sampling** (drop/resample prompt groups where all `G` completions score identically), and group-normalized advantages `(r_i - mean(r)) / (std(r) + ε)`.
  - **Dr. GRPO**: removes `1/|y_i|` length normalization (divides sequence loss by a **fixed constant** `max_tokens`) and removes group-std division (`Â_i = r_i - mean(r)`). KL regularization to SFT reference is optional (`β_KL ≥ 0`) and explicitly configured.
  - **Policy depth contract for log-probs**: Because `PreludeCoreCodaLM` has variable recurrence depth `r`, rollouts **must record the executed depth(s)** (either fixed `r = default_r` or per-token exit depths `r_t` under CDB) and replay the **exact same depth(s)** when computing `π_old(y|x)`, `π_θ(y|x)`, and (if used) `π_ref(y|x)` so importance ratios `π_θ / π_old` remain unbiased (`1.0` at step 0).
  - **GSPO note**: if upcycling to MoE later (Phase 8), switch to sequence-level importance ratios.
- [ ] **Difficulty-Aware GRPO Loop Routing (Dory 2.0 drop-in)**:
  - **One fixed loop count per prompt**: assign a single `r_prompt` to each prompt, shared by **all `G` rollouts in that GRPO group**, and replay that same `r_prompt` for `π_old`, `π_θ`, and `π_ref`. This removes the undefined-depth log-prob ambiguity (no per-token CDB exit depths during RL rollouts), and group-relative advantages compare completions generated at the same compute. Bucket rollouts and log-prob passes by `r_prompt` (as `ContinuousDepthBatcher` buckets `exact_depth` rows), so every forward runs at a uniform depth.
  - **Difficulty-aware curriculum**: before RL, estimate each training prompt's pass rate `p_0` with the Phase 7A SFT checkpoint (`K` samples at the default depth, decontaminated train split only), and route harder prompts (lower `p_0`) to deeper loop budgets (e.g. tiers `r ∈ {4, 16, 32, 64}`).
  - **Shallow-heavy rollout mix**: keep the per-batch tier ratio shallow-heavy (e.g. `4:1:1:1` shallow-to-deep) to keep rollout generation throughput high. Log per-tier pass rate, reward, and rollout tok/s, and refresh `p_0` periodically as the policy improves.
  - Depth is **assigned by the curriculum, never rewarded or penalized**, which keeps the Unpenalized CoT rule below intact.
- [ ] **RLTT — Rewarding Latent Thought Trajectories (`arXiv:2602.10520`, post-pilot RLVR upgrade candidate)**: used alongside DAPO / Dr. GRPO and the difficulty-aware loop routing above. Assign RL credit across the **intermediate latent loop trajectory** rather than only the final loop's output, to stabilize monotonic convergence over loop steps and improve accuracy at every loop budget.
  - **VRAM trade-off**: per-loop log-probs make memory grow linearly with loop count, which lowers the maximum packed sequence length per GPU. The paper reports this is offset by `~10%` shorter responses and faster total RL wall-time; measure both on the target GPU environment before adopting.
  - **Contracts**: per-loop log-probs are read through the locked `halting_probe="coda"` path at the same replayed `r_prompt` for `π_old` / `π_θ` / `π_ref` (`π_θ / π_old == 1.0` at step 0 for every loop index). Credit is outcome-based only: the Unpenalized CoT rule below still holds (no penalty on `<|think|>` content or on depth `r_t`).
  - Gate (opt-in, ablated vs. the same DAPO / Dr. GRPO objective without RLTT): accuracy at every routed depth tier is equal or better on held-out `gsm8k` / `MATH`, per-loop accuracy is non-decreasing in loop index, and peak VRAM and max packed sequence length are reported.
- [ ] Deterministic verifiers in `src/looped_tf/verifiers.py`: math (`sympy` + boxed extraction), code (sandboxed Python + timeouts + unit tests), tool use (strict JSON/schema validation).
- [ ] **Unpenalized CoT (Mandatory)**: score final answer after `<|/think|>` only; never attach length/style/monitor penalties to `<|think|>...<|/think|>` or penalize CDB exit depth `r_t`.
- [ ] **Calibration Reward & Malformed Output Handling** (avoiding 1.1B abstention collapse):
  - At 1.1B scale, accuracy `p` on hard math/reasoning can be `< 50%`, so naive `+1.0 / 0.0 / -1.0` yields `E[r] = 2p - 1 < 0` and causes **abstention collapse** (always abstaining).
  - Mitigate by separating answerable vs. unanswerable prompt rewards (or tuning `r_abstain` / wrong-answer penalty relative to baseline accuracy `p_0`, e.g. mild penalty or reward-shaping threshold `< p_0`), monitoring abstention rate + selective accuracy on answerable sets, and assigning **malformed / unparseable / truncated outputs** a strictly worse penalty than abstention (e.g., `-1.0` vs. abstention) so the policy cannot reward-hack formatting errors.

**Acceptance Gate**
- [ ] `tests/test_rlvr.py`: unit tests for all verifiers, malformed-output scoring, DAPO (`β_KL = 0`, token-level norm, Clip-Higher) vs. Dr. GRPO (constant length norm, unscaled `r_i - mean(r)`) loss parity, and policy-depth replay (`π_θ / π_old == 1.0` at step 0); assert gradients flow through `<|think|>` via sequence-level outcome reward with zero auxiliary penalties on `<|think|>` or `r_t`; 2-step offline tiny-model smoke test (finite loss, checkpoint save/reload).
- [ ] `tests/test_rlvr.py` (loop routing): all `G` rollouts in a group share one `r_prompt`, which is replayed exactly for `π_old` / `π_θ` / `π_ref` (`π_θ / π_old == 1.0` at step 0 for every depth tier); difficulty routing is monotone in `p_0`; realized tier mix matches the configured ratio (e.g. `4:1:1:1`) within sampling tolerance.
- [ ] Eval gate vs. Phase 7A SFT: `≥ +5 pp` on held-out `gsm8k` or `MATH` (and non-regression on code/tool-use verifiers), with answerable-set abstention rate `≤ 15%` (no abstention collapse) and malformed-output rate `≤ 2%`.

### 7C — Pairwise Preference Tuning (`scripts/dpo.py`)

**Tasks**
- [ ] Post-RLVR preference tuning on curated pairs (e.g., UltraFeedback), plus a small SFT NLL anchor on chosen responses to preserve RLVR gains:
  - **DPO**: requires reference model `π_ref`, small **`β ∈ [0.05, 0.1]`**, using the same explicit **policy-depth contract** (matched fixed `r` or replayed `r_t`) for `π_θ` and `π_ref`.
  - **SimPO** (reference-free alternative): length-normalized average log-prob per sequence with **`β ∈ [2.0, 2.5]`** and target reward margin `γ` (typically `γ / β ≈ 0.5`, i.e., `γ ≈ 1.0–1.4`) — do **not** use DPO's `0.05–0.1` scale for SimPO.

**Acceptance Gate**
- [ ] `tests/test_dpo.py`: DPO (`β ∈ [0.05, 0.1]`) and SimPO (`β ∈ [2.0, 2.5]`) loss parity, assistant-only masking on chosen/rejected pairs, matched policy-depth log-prob evaluation, 3-step offline smoke test with decreasing loss and `0` `torch.compile` recompiles.
- [ ] Eval gate vs. Phase 7B: held-out preference pair accuracy/margin improves (e.g. `≥ 60%` reward accuracy on held-out split) while `gsm8k`, `MATH`, and tool-use schema validity regress by `≤ 1.0 pp`.

### 7D — Adaptive Depth Calibration *(Optional, Post-Training / Inference — `src/looped_tf/halting.py`)*

**Tasks**
- [ ] **Default aligned path (no architecture/invariant conflict)**: calibrate per-domain `r_min` and KL exit threshold `tau` on ~200 unlabelled prompts using the frozen `halting_probe="coda"` probe and `ContinuousDepthBatcher`.
- [ ] **Optional learned exit-gate caveat**: a two-stage entropy-regularized learned exit gate conflicts with both the frozen **`halting_probe="coda"`** invariant and the **Ouro/LoopLM rejection** recorded in `docs/RESEARCH_DOSSIER.md` (computing full vocab-logit exit distributions across `1..r_max` breaks flat-VRAM TBPTT during pretraining). If ever attempted as a separate post-training experiment, it must be explicitly approved as an opt-in override, operate strictly on hidden states (not full vocab logits at every loop step), and **add any new router/gate 2D parameter name to `_ADAMW_ONLY_TOKENS` in `src/looped_tf/optim.py`** so it routes to AdamW rather than Muon.

**Acceptance Gate**
- [ ] Calibrated CDB matches fixed `r=32` accuracy within `≤ 1.0 pp` on held-out `gsm8k`/`arc_challenge`/`hellaswag` while reducing mean executed Core steps by `≥ 25%` and reporting both mean exit depth and mean executed steps (with `padded_core_slots == 0`).

### 7E — Self-Speculative Decoding *(Serving Optimization — `src/looped_tf/serving.py`, `scripts/serve.py`)*

**Tasks**
- [ ] **Self-speculative decoding (Dory 2.0 drop-in)**: no extra draft model and no retraining. Draft `γ` candidate tokens at low depth (`r = 1` or `r_min`) and verify them **in parallel at the target high depth** with the same checkpoint. Accept the longest matching prefix (greedy) or apply the standard speculative-sampling accept/resample rule (sampling), so the output distribution is unchanged.
  - **Opt-in only**: add as a flag (e.g. `--speculative --draft-r 1 --draft-len γ`). Defaults stay `kv_cache_mode="recycled"` + `halting_probe="coda"`, and the CDB path is untouched.
  - **KV-cache correctness**: shallow-draft Core K/V must never persist as target-depth state. The verify pass overwrites the K/V of accepted positions at target depth, and rejected positions are rolled back (truncate sequence position / discard scratch, e.g. via `CopyOnExitCache` scratch + `commit_exit` or a separate draft cache), with `reset()` clearing any added scratch.
  - **Parity caveat**: verification is a multi-token (`q > 1`) pass, while `CDBStreamingEngine` prefills one token at a time *because* batched prefill broke bit-exact CDB greedy parity. Exact parity is therefore defined against **fixed-depth target-`r` decode using the same verify kernel path**, and any fp drift versus per-token decode must be measured and reported, not tolerated silently.

- [ ] **LoopFold (`arXiv:2610.35556`, post-pilot, only if deep-loop decode latency is still a bottleneck)**: batched predictor/corrector parallelization across recurrent depths (reported up to `46%` decode latency reduction vs. sequential looping), evaluated alongside Self-Speculative Decoding.
  - Opt-in flag only; defaults stay `kv_cache_mode="recycled"` + `halting_probe="coda"` and the CDB path is untouched.
  - Same parity contract as self-speculative decoding: define exactness against fixed-depth target-`r` decode, measure and report any fp drift, leave no stale Core K/V, and keep `bench_cdb.py --verify` passing.

- [ ] **Late Entry + Wake Verification (`arXiv:2611.24576`, top-tier post-pilot serving candidate, zero retraining)**: evaluated alongside Self-Speculative Decoding and LoopFold.
  - **Late entry**: new candidate tokens skip the early passes and enter only the final `K` passes over a full-depth context cache, then backfill their true `1 → T` KV states inside later forward calls at zero extra serial calls.
  - **Wake verification**: checks exact `T`-pass greedy equivalence (`τ = 0`) inside the same output GEMM, avoiding the shallow-KV context degradation of standard early exit.
  - **Target**: `5.2×–8.4×` greedy-exact decode speedup at `T ∈ {8, 16, 32, 64}` (up to `12.5×` lossy, reported separately and never as exact).
  - **Cache caveat**: the default `RecycledFinalStateCache` keeps one Core slot per layer (the final-state K/V), so per-pass state for the final `K` passes and the backfill needs its own cache path (e.g. `ExactDepthCache`-style or `CopyOnExitCache`-style scratch). Report its extra memory, keep it opt-in, and leave the `recycled` + `coda` defaults and the CDB path untouched.
  - Same parity contract as the items above: greedy-exact against fixed-depth `T`-pass decode, no stale or shallow K/V persisted, any fp drift measured and reported, and `bench_cdb.py --verify` still passes.

- [ ] **TAPS — Scheduling Recursive Reasoning (`arXiv:2609.36653`, zero-retraining, zero-parameter inference-time experiment on `pilot_150m` checkpoints)**: track an Adam-style EMA of the per-loop updates `Δ_k` to separate persistent motion from oscillation, then **over-relax** (`η_k > 1`) for faster convergence and **damp** (`η_k < 1`) when oscillating.
  - Opt-in flag in `serving.py` / `scripts/eval_sweep.py` only; flag off ⇒ bit-identical decode. It changes the Core state the trained model sees, so the recycled Core K/V and CDB KL exit decisions shift with it.
  - Report: quality (val PPL and `eval_sweep.py` tasks) and mean executed Core steps vs. plain looping at matched depth and under CDB, with `padded_core_slots == 0` and the training `r_max` stated.

**Acceptance Gate**
- [ ] `tests/test_speculative.py`: greedy self-speculative output is token-identical to non-speculative fixed-depth target-`r` decode on fp32 CPU (and bf16 CUDA where available); rejected drafts leave no stale K/V; the sampling path matches the target distribution in a seeded statistical test; flag off ⇒ bit-identical to current serving.
- [ ] Benchmark (`scripts/bench_cdb.py` or a new `scripts/bench_speculative.py`): **`≥ ~1.7×` batch-1 decode tok/s** versus fixed-depth target-`r` decode at exact greedy parity, reporting draft acceptance rate per domain (math/code/prose); `bench_cdb.py --verify` still passes.

## Phase 8 — Optional Post-1.1B Scaling *(start only after Phase 7 is evaluated and green)*

- [ ] **On-Policy Depth Distillation (Dory 2.0 drop-in — primary distillation track, `scripts/distill_depth.py`)**: this replaces external-teacher logit distillation, which suffers from tokenizer mismatch and off-policy drift, with **on-policy self-distillation down a depth ladder**.
  - **Teacher**: freeze the post-RLVR checkpoint (Phase 7B/7C) evaluated at max depth (`r = 32` / `r_max`). It shares the `looped_50k` tokenizer, so full-vocab per-token logit KL is valid.
  - **Ladder**: distill step by step to shallower loop counts (e.g. `32 → 16 → 8 → 4 → 2 → 1`, down to `r_min`). Each rung initializes from the previous rung's student, and the **student generates its own rollouts** at its current depth. The loss is per-token (reverse) KL to the frozen teacher's logits on those student samples. No external reward model or verifier is required.
  - **Weight-sharing caveat**: every depth shares the same Core weights, so pushing shallow depths can regress deep-depth behavior. Mix in prompts evaluated at the higher rungs (or a teacher-depth self-consistency term) and gate on non-regression at `r = 32`.
  - **Implementation notes**: teacher forwards run `no_grad`/`inference_mode` at fixed depth. The full-vocab KL (`V = 50304`) needs a chunked soft-target kernel (the current Triton chunked CE only supports hard labels). Any new 2D parameters must follow `_ADAMW_ONLY_TOKENS` routing. Re-run 7D CDB calibration (`r_min`, `tau`) afterwards, because exit depths will shift.
- [ ] *(Secondary / optional)* Open-weights distillation (`scripts/distill_data.py`): batched vLLM on the available GPUs using Apache 2.0 teachers (selected via current research) to generate **off-policy** teacher-distilled SFT/RLVR data (not on-policy student rollouts).
  - **Tokenizer mismatch caveat**: student uses custom `looped_50k` (`vocab_size=50304`), so **logit/KL distillation is incompatible** with external teachers without cross-tokenizer alignment/projection; restrict to text/sequence-level distillation.
  - **vLLM `TP=3` head-count divisibility**: while `prod_1b` itself (`n_heads=18, n_kv_heads=6`) is divisible by 3, many Apache 2.0 teachers use power-of-2 head counts (e.g., `n_kv_heads=4/8`, `n_heads=32/40/64`) that fail `tensor_parallel_size=3`. Select a teacher with `n_heads % 3 == 0` and `n_kv_heads % 3 == 0`, or run vLLM with `TP=1`/`TP=2` or data-parallel replicas.
- [ ] Sparse upcycling (`1.1B` dense → MoE, `E = 8` experts, top-2 active): branch from Phase 6 WSD stable checkpoint, duplicate FFNs (`42.47M` params/layer in `prod_1b`: `d=2304, mlp=6144`), add load-balanced routers, and continue pretraining.
  - **Realistic parameter counts** (computed from `configs/prod_1b.yaml`, `4-6-4`, `1,103,110,656` unique dense params):
    - **Core-only MoE (`6` Core layers)**: **`~2.89B` total / `~1.36B` active** (`2,886,849,024` / `1,358,025,216`).
    - **All-layers MoE (`14` physical layers: `4+6+4`)**: **`~5.27B` total / `~1.70B` active** (`5,265,166,848` / `1,697,911,296`).
  - **Optimizer routing**: add MoE router 2D weights to `_ADAMW_ONLY_TOKENS` in `src/looped_tf/optim.py` so routers optimize with **AdamW** (not Muon).

**Acceptance Gates**
- [ ] On-policy depth distillation: closes the shallow-vs-deep gap by `≥ 50%` at `r = r_min` (and reports every ladder rung) on held-out `gsm8k`/`MATH`, with `r = 32` accuracy regressing `≤ 1.0 pp` and the abstention, malformed-output, and tool-use gates from Phase 7 still passing. `tests/test_distill_depth.py`: chunked KL matches a dense reference, student rollouts are generated at the student depth, teacher is frozen (no grads), and a 2-step offline tiny-model smoke test passes.
- [ ] Distillation: off-policy distilled dataset passes decontamination + verifier filters; student SFT/RLVR gains `≥ +3 pp` on target held-out math/code benchmarks over Phase 7 baseline without regressing abstention/tool-use gates.
- [ ] MoE upcycling: offline unit test verifies router routing to AdamW, exact total/active param counts, and load-balancing loss; continued pretraining beats Phase 6 dense WSD checkpoint on held-out val PPL at matched tokens (with balanced expert utilization and no router collapse).

### Post-Pilot Research Backlog (Late-2026 Candidates) *(bake off only after `pilot_150m` completes)*

> Not scheduled work. Each item runs on its own branch off post-pilot `main`, is opt-in (default off ⇒ bit-identical to current behavior), and must pass the existing Frozen Invariants, test baseline, and `AGENTS.md` Section 6 guardrails before any merge. Code, configs, tests, and data on `main` stay frozen at the `9e044aa` baseline until the Jan 27 pilot is done.

- [ ] **Inkling 2 Mini Cross-Pass Messages (Core architecture bake-off)**: on a separate branch, compare against `feat/dory2-upgrades` (Adaptive-Delta). Anchor every Core pass to the original Prelude output and inject the previous-pass state through **4 low-rank gated projections** (e.g. rank-32/64) into the Q, K, V, and MLP inputs.
  - Keep the mandatory `[s, e]` adapter injection and noise-initialized `s_0`; the cross-pass messages are added on top, never as a replacement.
  - Zero-init (or closed-gate) the new projections so step 0 matches the baseline, and decide explicitly whether the new low-rank 2D weights route to Muon or AdamW (add to `_ADAMW_ONLY_TOKENS` if AdamW).
  - Gate: at matched tokens, beat both the baseline and Adaptive-Delta on `val_ppl_r32`, keep `val_ppl_r32 < val_ppl_r4` and `val_ppl_r64 ≤ val_ppl_r32 + 0.5`, report ms/step overhead, and preserve flat TBPTT VRAM and `0` recompiles.
- [ ] **Rectified Looped Transformer (RLT, arXiv:2611.16265, zero-param feedback)**: test RLT's parameter-free feedback stabilization as a zero-overhead alternative to Adaptive-Delta, aiming for the stability benefit without the `+10.9%` step-time cost.
  - **Reported result**: parameter-free remaining-time interpolation cut perplexity by `4.2%–5.5%` across Pile, FineWeb-Edu (FWE), and OpenWebText (OWT) at `K = 4`. **Prioritize this bake-off ahead of the `feat/dory2-upgrades` Adaptive-Delta retry.**
  - **Prior rejection caveat**: RLT / Rectified Looped Transformer is listed under Literature Rejections in `AGENTS.md` Section 6 / `docs/RESEARCH_DOSSIER.md` (breaks depth extrapolation, flat-VRAM TBPTT, or token-parallel causal training). The bake-off must show it no longer breaks any of these before it can be kept.
  - Gate: same depth-gain and extrapolation gates as above, ms/step within noise of baseline, flat TBPTT VRAM across `r = 8, 32, 64`, and `0` recompiles.
- [ ] **Orthogonal Looped Transformer — OLT (`arXiv:2612.24410`, high-priority Core bake-off, alongside Rectified Looped Transformer)**: controls the direction of residual updates across loop iterations to remove redundant passes. Reported: matches an 8-loop baseline's perplexity in 4 loops while improving decoding throughput by `65%–67%`.
  - Opt-in; keep the mandatory `[s, e]` adapter injection and noise-initialized `s_0`; decide Muon vs. AdamW routing for any new parameters.
  - Gate: report `val_ppl` at matched loop counts (e.g. OLT `r = 4` vs. baseline `r = 8`) and matched tokens, keep `val_ppl_r32 < val_ppl_r4` and the reporting-hygiene extrapolation rule, flat TBPTT VRAM, `0` recompiles, and measured decode tok/s.
- [ ] **Polyphase Looped Language Models (`arXiv:2612.39608`, Coda/decoding bake-off; validated at 140M–1.3B)**: after `R` loops, parameterize a neighborhood around the final latent state, shift it by `K` learned phases, evaluate all `K` states in one parallel pass, and average their decoded next-token distributions. Reported gains over standard looped baselines on ARC, HellaSwag, PIQA, and BBH after pretraining, plus GSM8K and MATH-500 after post-training at 370M+.
  - Opt-in; the `K` phases multiply Coda + `lm_head` cost per token, so report the compute and tok/s overhead. Define how the averaged distribution feeds the locked `halting_probe="coda"` KL exit and the CDB path before any serving use, and route any new phase parameters explicitly (`_ADAMW_ONLY_TOKENS` if AdamW).
  - Gate: at matched tokens and compute, gains on `arc_challenge` / `hellaswag` (and PIQA / BBH if added to `eval_sweep.py`) over the same checkpoint without polyphase, with `bench_cdb.py --verify` still passing.
- [ ] **Stability fallback references — FPRM (`arXiv:2606.18206`) and STARS (`arXiv:2605.26733`)**: consult only if `pilot_150m` shows activation-norm drift or oscillation at `r = 32/64` (Post-Pilot Diagnostic, `check_contraction_health` / contraction telemetry). FPRM: residual scaling + damped feedback for pre-norm stability. STARS: stabilizes state-scale drift when `T_test > T_train`. Any adoption follows the same opt-in bake-off and gates as above.
- [ ] **Phase 8 MoE upcycling variant: Tying the Loop (ICLR 2027)**: add an optional memory-efficient upcycling mode that **shares expert weights across Core layers** while keeping the **routers and attention untied**, to keep quality while cutting VRAM and checkpoint size.
  - Routers stay per-layer and route to AdamW (`_ADAMW_ONLY_TOKENS`), as in the main sparse upcycling task.
  - Gate: report exact total/active param counts and checkpoint size against the untied Core-only MoE (`~2.89B` total / `~1.36B` active), and match its held-out val PPL at matched tokens within a stated tolerance, with balanced expert utilization and no router collapse.

## Post-`prod_1b` Downstream Applications *(optional, only once `prod_1b` is trained)*

- [ ] **Loop2Vec (`arXiv:2612.07682`)**: extract the **vertical hidden-state trajectory across loop passes at the final token position** to repurpose the checkpoint as a compact dense reasoning embedder / retriever. Read-only use of the trained checkpoint; no change to training or the Frozen Invariants.

## Future v2 Architecture Backlog *(ideas only — not scheduled, not part of v1 phases)*

- *(No active items.)* Recurrent Looped Transformer (`arXiv:2610.07591`) was dropped from this backlog: matched LM ablations show worse language-modeling perplexity at `~19–20×` higher GPU-hours, because its per-token sequential decoding cannot be batched. This is unrelated to the Rectified Looped Transformer (`arXiv:2611.16265`).

## Agent Operating Rules

- **Offline-first testing**: lazy-import `datasets`/external hub deps; every new script ships a fast offline `pytest` smoke test.
- **Benchmark-or-revert**: keep optimizations only with logged before/after speedup or VRAM win.
- **Zero math drift**: never silently alter `vocab_size`, `halting_probe="coda"`, or pretraining loss math.
- **Git hygiene**: keep `data/`, `runs/`, `checkpoints/` gitignored; always track `configs/`, `tokenizers/looped_50k/`, `tests/`.
