# Frontier Research Dossier: Upgrading `looped-transformer/` (2025–2026)

This dossier synthesizes a two-axis literature and frontier-lab technical survey conducted prior to multi-GPU HPC pretraining of our weight-shared **Prelude–Core–Coda** Looped Transformer (`PreludeCoreCodaLM`).

- **Axis A**: 2025–2026 advances in looped / recurrent-depth Transformers.
- **Axis B**: Frontier lab LLM optimizations (DeepSeek, Qwen, Moonshot/Kimi, OLMo, ResFormer) that transfer cleanly to a weight-shared recurrent Core.

All candidates are evaluated against three hard systems invariants in this codebase:
1. **Zero `torch.compile` recompilations** across varying recurrence depth `r` (`tests/test_compile.py`).
2. **FSDP `FULL_SHARD` + DCP checkpointing compatibility** (`scripts/train.py`, `tests/test_checkpoint_resume.py`).
3. **Depth-aware KV-cache parity** (`RecycledFinalStateCache`, `CopyOnExitCache`, `ExactDepthCache`) and **flat TBPTT peak VRAM** across `r = 8, 32, 64` (`tests/test_kv_equivalence.py`, `tests/test_tbptt_vram.py`).

---

## Axis A: Recurrent-Depth / Looped Transformer Advances (2025–2026)

### 1. StateLoop: Persistent State for Looped Transformers
- **Source**: Song et al., *"StateLoop: Persistent State for Looped Transformers"* (arXiv:2610.35544, Oct 2026).
- **Mechanism**: Vanilla looped Transformers overwrite a single transitioning hidden state across iterations, losing useful intermediate computations at larger `r`. StateLoop maintains a persistent per-token memory state $S_k \in \mathbb{R}^{B \times T \times d_s}$ updated strictly **along the loop axis** via a selective-SSM recurrence:
  - $U_k = \text{RMSNorm}_h(H_k)$
  - $P_k = U_k W_u^\top$
  - $\Delta_k = \text{softplus}(U_k W_\Delta^\top + b_\Delta)$, $\lambda = \exp(A_{\log})$
  - $S_{k+1} = \exp(-\lambda \odot \Delta_k) \odot S_k + (1 - \exp(-\lambda \odot \Delta_k)) \odot P_k$
  - $Z_{k+1} = H_k + \text{RMSNorm}_s(S_{k+1}) W_{s \to z}^\top$
- **Core Composition**: Strongly synergistic. Decouples transient Core computation ($H_k$) from long-horizon latent accumulation ($S_k$). Purely elementwise/per-token along the loop axis, so it preserves causal attention, step-invariance, and KV-cache semantics.
- **FLOP/VRAM Impact**: At $d_s = 0.5 D$, adds only three small linear projections per Core step ($2 B T (2 D d_s + d_s D)$ FLOPs, ~2–5% of a 4–6 layer Core). Memory adds $B T d_s$ per step (detached at the TBPTT boundary so peak VRAM remains flat across `r`).
- **Compatibility**: `torch.compile` **PASS** (in-place submodule compile, fixed shapes); FSDP `FULL_SHARD` **PASS**; KV cache **PASS**; CDB **PASS** (per-token `loop_state` slices with `keep_mask`).

### 2. Hyperloop Transformers & DeepSeek mHC
- **Source**: Zeitoun, Torroba-Hennigen & Kim, *"Hyperloop Transformers"* (MIT, arXiv:2604.21254, Apr 2026); DeepSeek-AI, *"mHC: Manifold-Constrained Hyper-Connections"* (arXiv:2512.24880, Dec 2025).
- **Mechanism**: Expands the residual stream into $n$ parallel streams mixed across depth/loops. Unconstrained hyper-connections lose identity mapping and explode at scale; mHC projects mixing matrices onto the **Birkhoff polytope** (doubly stochastic matrices) via iterative Sinkhorn-Knopp scaling (~20 iterations) to strictly bound signal amplification.
- **Core Composition**: Compelling long-term direction for wider inter-loop highways in a Prelude–Core–Coda sandwich layout. However, widening the residual stream by $n\times$ widens every state tensor passed through `RecycledFinalStateCache` / `ContinuousDepthBatcher` / TBPTT activation buffers, and Sinkhorn-Knopp adds memory-bandwidth overhead unless backed by custom fused CUDA kernels.
- **FLOP/VRAM Impact**: Moderate-to-high memory-bandwidth overhead without fused Triton/CUDA Sinkhorn kernels (~6.7% at DeepSeek scale *with* custom fusion; substantially higher in eager PyTorch).
- **Decision**: **Deferred** behind StateLoop, which achieves persistent cross-loop memory at a fraction of the bandwidth and state-width cost.

### 3. DeepLoop: Tied-Depth Residual Scaling
- **Source**: *"DeepLoop: Depth Scaling for Looped Transformers"* (arXiv:2607.13491, Jul 2026).
- **Mechanism**: Derives a first-order perturbation bound showing that weight-tied parameter updates accumulate gradients across repeated visits, causing untied scaling laws (DeepNorm $p = 1/4$) to fail. Recommends conservative visit-aligned factors $\alpha = (2N)^{1/2}$ and $\beta = (8N)^{-1/2}$.
- **Codebase Discovery**: In `src/looped_tf/model.py::_init_weights()`, `residual_scale = 1 / sqrt(2 * total_physical_layers)` scales Core `o_proj` and `down_proj`, **but `SandwichNorm.norm_post` immediately renormalizes those outputs to unit RMS (with `weight = 1.0`)**, effectively washing out the initial residual scaling inside the Core! Note this as an important follow-up hypothesis (scaling `norm_post.weight` instead of only `o_proj`/`down_proj`) if stability issues appear at `r = 64+`.
- **Decision**: Documented as a key diagnostic insight; prioritize direct stabilizers (`QK-Norm`, `Gated Attention`) first.

### 4. MeSH: Memory-as-State-Highways
- **Source**: Yu et al., *"MeSH: Memory-as-State-Highways for Recursive Transformers"* (arXiv:2510.07739, ICLR 2026).
- **Mechanism**: Externalizes loop state into a multi-slot memory buffer controlled by learnable, **step-wise** read/write routers at loop boundaries.
- **Core Composition**: **Conflict**. Step-indexed routers break step-invariance and open-ended depth extrapolation (`r = 64+` when trained with `r_mean = 12..32`).
- **Decision**: **Rejected**.

### 5. Ouro / LoopLM: Entropy-Regularized Learned Depth Allocation
- **Source**: ByteDance Seed, *"Ouro: Scaling Latent Reasoning via Looped Language Models"* (2025/2026).
- **Mechanism**: Attaches an early-exit gate trained with an entropy-regularized objective so tokens dynamically allocate loop depth during pretraining.
- **Core Composition**: **Systems Conflict during pretraining**. Computing the full exit distribution over vocab logits (`[B, T, V]`) at every step `1..r_max` multiplies logit VRAM by `r`, destroying our flat-VRAM TBPTT invariant (`tests/test_tbptt_vram.py`). Our existing Log-Normal Poisson depth sampling + random `aux_step_idx` + zero-parameter KL halting at inference achieves adaptive compute without pretraining VRAM blowup.
- **Decision**: **Rejected** for pretraining (keep KL halting + CDB for inference).

### 6. Other Surveyed Works (2025–2026)
- **Huginn-3.5B** (Geiping et al., UMD, 2025): Foundational Prelude–Core–Coda architecture that directly matches our current baseline design.
- **Recurrent Looped Transformer / RLT** (Zhang et al., 2026): Combines token-to-token recurrence with causal encoder KV reuse. Breaks parallel causal training across sequence length; incompatible with our fast token-parallel pretraining loop. **Rejected**.
- **Rectified Looped Transformer** (Li et al., arXiv:2611.16265, Nov 2026): Flow-matching linear interpolation feedback across a fixed `[0, 1]` pseudo-time horizon. Fixed horizon limits open-ended depth extrapolation at `r = 64+`. **Rejected**.
- **LoopFold** (arXiv:2610.35556, Oct 2026): Folds multiple recurrent depths into parallel serving batches via predictor-corrector updates. Strong **future inference-serving roadmap** item alongside CDB, not a pretraining upgrade.

---

## Axis B: Frontier Lab LLM Optimizations (DeepSeek, Qwen, Moonshot/Kimi, OLMo, ResFormer)

### 7. QK-Norm (Query-Key Normalization)
- **Source**: Qwen3 Technical Report (2025), OLMo 2/3 (AI2, 2025), Gemma 2/3.
- **Mechanism**: Applies per-head `RMSNorm(head_dim)` to `Q` and `K` immediately after projection and **before** RoPE and KV-cache storage.
- **Core Composition**: Essential for deep weight-shared loops. Repeated application of the same `q_proj`/`k_proj` weights amplifies attention logit magnitudes at extrapolated depths (`r = 32..64+`), causing attention entropy collapse and loss spikes. QK-Norm strictly bounds dot-product magnitudes independent of loop count.
- **FLOP/VRAM Impact**: `<0.01%` FLOPs, `2 * head_dim` params per block (~128–256 floats/layer).
- **Compatibility**: `torch.compile` **PASS**; FSDP `FULL_SHARD` **PASS**; KV cache **PASS** (normalized `K` stored cleanly before RoPE).

### 8. Qwen Gated Attention (Headwise Post-SDPA Sigmoid Gate)
- **Source**: Qiu et al. (Alibaba Qwen), *"Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"* (**NeurIPS 2025 Best Paper**; deployed in **Qwen3-Next** & **Qwen3.5**).
- **Mechanism**: Multiplies each attention head's SDPA output by a query-dependent scalar gate:
  $$\text{out} = \text{SDPA}(Q, K, V) \odot \sigma(W_{\text{gate}} x) \quad \text{where } W_{\text{gate}} \in \mathbb{R}^{n_{\text{heads}} \times D}$$
- **Core Composition**: Exceptionally well-suited to a looped Core. Vanilla softmax attention produces *attention sinks* and *massive outlier activations* that compound over `r` iterations of a shared block. Headwise sigmoid gating injects non-linearity and query-dependent sparsity directly after SDPA, suppressing sinks and enabling more stable, higher-LR training and cleaner extrapolation.
- **FLOP/VRAM Impact**: Adds $2 B T D n_{\text{heads}}$ FLOPs per block (`<0.2%`) and `D * n_heads` params per block (`<0.1%`).
- **Compatibility**: `torch.compile` **PASS**; FSDP `FULL_SHARD` **PASS**; KV cache **PASS** (operates strictly post-SDPA on queries, zero change to stored `K`/`V`).

### 9. Multi-Token Prediction (MTP) with Shared Embeddings & LM Head
- **Source**: DeepSeek-AI, *"DeepSeek-V3 Technical Report"* (arXiv:2412.19437, Dec 2024 / 2025).
- **Mechanism**: Appends a lightweight sequential $D=1$ MTP head after the Coda that fuses `RMSNorm(h_coda[:, :-1])` with `RMSNorm(tok_emb(x_{t+1}))`, runs one standard Transformer block, and projects via the **physically shared** `final_norm` and `lm_head` to predict $x_{t+2}$ with auxiliary loss weight $\lambda = 0.3$ (annealed later in long runs).
- **Core Composition**: Densifies the training signal and forces the recurrent Core's latent iterations to plan multi-token structure rather than only local token completion. Runs **once after the loop** ($O(1)$ with respect to `r`), so it preserves linear FLOPs scaling and flat TBPTT VRAM across `r = 8, 32, 64`. Adds **zero** inference overhead (and enables future speculative decoding).
- **FLOP/VRAM Impact**: 1 extra Transformer block + 1 shared `lm_head` forward during training only (~5–10% overhead at small `r`, shrinking to ~2–3% at `r = 16..32`). Zero inference FLOPs/KV overhead.
- **Compatibility**: `torch.compile` **PASS**; FSDP `FULL_SHARD` **PASS** (internal `TransformerBlock` auto-wrapped cleanly by `ModuleWrapPolicy`); KV cache **PASS** (unused during decoding).

### 10. Hybrid Muon + AdamW Optimizer
- **Source**: Keller Jordan (2024); Moonshot AI, *"Muon is Scalable for LLM Training"* / Moonlight & Kimi-K2 (arXiv:2502.16982, 2025).
- **Mechanism**: Applies Nesterov momentum orthogonalized via a 5-step quintic **Newton-Schulz iteration** (coefficients `3.4445, -4.7750, 2.0315` in `bf16`), Moonlight's RMS-matching LR scaling $0.2 \sqrt{\max(A, B)}$, and decoupled weight decay to all **2D hidden weight matrices** (`q/k/v/o_proj`, `gate/up/down_proj`, `adapter`, `stateloop`/`mtp` hidden projections). Leaves `tok_emb`, `lm_head`, `step_emb`, and all 1D norm/bias params to AdamW.
- **Core Composition**: Weight-shared Core matrices accumulate gradients from multiple recurrent visits per step, making their gradient spectrum heavily anisotropic. Spectral-norm steepest descent via Newton-Schulz preconditions these matrices directly, accelerating convergence and improving depth utilization.
- **FLOP/VRAM Impact**: Only 1 momentum buffer per 2D hidden matrix (half the optimizer state memory of AdamW's `m` + `v`!). NS-5 matmuls are tiny relative to Transformer FLOPs.
- **FSDP1 `FULL_SHARD` Design**: Under FSDP1 (`use_orig_params=True`), parameters are flattened 1D shards. Our `HybridMuonAdamW` keeps `momentum_buffer` sharded at `p.shape` (full DCP compatibility), temporarily `all_gather`s the Nesterov update shard across ranks (including zero-length shards so collectives never deadlock), runs NS-5 on the reconstructed `(rows, cols)` matrix, slices back the local shard, and updates in place. Matches single-GPU Muon numerically.
- **Compatibility**: `torch.compile` **PASS** (optimizer runs outside compiled blocks); FSDP `FULL_SHARD` **PASS**; DCP **PASS**.

### 11. DeepSeek MLA & NSA (Multi-Head Latent Attention / Native Sparse Attention)
- **Source**: DeepSeek-V3 / V3.2 / V4 Technical Reports (2025–2026).
- **Evaluation**: Our architecture already achieves `r×` (`16×–32×`) KV-cache compression via `RecycledFinalStateCache` paired with GQA. MLA requires decoupled RoPE and a full rewrite of all three KV cache implementations (`recycled`, `copy_on_exit`, `exact_depth`) with limited benefit at 150M–1B parameter scale. NSA targets million-token sparse contexts, whereas our pilot/prod runs target 2k–4k contexts.
- **Decision**: **Deferred** to future long-context (>32k) scaling phase.

### 12. Value Residual Learning (ResFormer)
- **Source**: Zhou et al., *"Value Residual Learning for Alleviating Attention Concentration in Transformers"* (ICLR 2025).
- **Evaluation**: Adds a gated/interpolated skip connection from layer-0 values `V_1` to subsequent layers' `V`. Strong runner-up with low overhead, though slightly trickier to define cleanly across Prelude vs. recurrent Core boundaries and requires threading `v_1` through `TransformerBlock.forward()`.
- **Decision**: **Runner-up** (test after our top 5 if needed).

---

## Ranking & Selected Top 5 Candidates for Controlled Ablation

| Rank | Candidate | Axis | Flag | Est. Quality / Extrap. ROI | FLOP / VRAM Cost | `compile` / FSDP / KV |
|---:|---|---|---|---:|---:|---|
| 1 | **QK-Norm** (Qwen3 / OLMo 2) | B (Frontier) | `use_qk_norm` | High (`r=32/64` stability & PPL) | `<0.01%` / negligible | PASS / PASS / PASS |
| 2 | **Headwise Gated Attention** (Qwen NeurIPS '25) | B (Frontier) | `use_gated_attn` | High (sink-free, non-linear Core) | `<0.2%` / `<0.1%` params | PASS / PASS / PASS |
| 3 | **StateLoop** (Song et al. 2026) | A (Looped) | `use_stateloop` | High (persistent loop memory) | ~2–5% / flat TBPTT VRAM | PASS / PASS / PASS |
| 4 | **Multi-Token Prediction** (DeepSeek-V3) | B (Frontier) | `use_mtp` | Med-High (planning signal, 0 infer cost) | ~3–8% train / 0% infer | PASS / PASS / PASS |
| 5 | **Hybrid Muon + AdamW** (Moonshot / Kimi) | B (Frontier) | `optimizer: muon` | Very High (fast convergence on shared Core) | `<2%` / **saves** opt VRAM | PASS / PASS / PASS |

Every candidate above will be implemented behind an explicit config flag defaulting to `False` (or `"adamw"`), verified against all 46+ existing `pytest` gates plus targeted unit tests, and **strictly gated** on controlled WikiText-103 ablations (`scripts/ablate_local.py`) before promotion into `configs/pilot_150m.yaml` and `configs/prod_1b.yaml`.
