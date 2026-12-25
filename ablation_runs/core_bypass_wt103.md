# Controlled Local Ablation Results

Hardware: local GPU (RTX 3050 6GB), deterministic seed & fixed token budget on `data/wikitext103_ablate` (WikiText-103 raw, GPT-2 BPE, vocab=50304).

Model: Prelude-Core-Coda `2-4-2`, `d_model=256`, `n_heads=4`, `n_kv_heads=2`, `mlp_hidden_dim=688`, `tie_word_embeddings=True`, `r_min=2`, `r_max=32`, `r_mean=12.0`, `k_bptt=8`, `aux_w=0.1`, `bf16` + module-level `torch.compile`.

| Run | Params | Tokens | ppl r=4 | ppl r=8 | ppl r=16 | ppl r=32 | ppl r=64 | Gain (r4-r32) | Extrap (r64-r32) | tok/s | Peak VRAM (MB) | Recompiles | Warnings | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| core_bypass_A_1_6_1 | 19,683,712 | 2,048,000 | 380.51 | 379.29 | 379.26 | 379.29 | 379.32 | +1.22 | +0.02 | 11,539 | 1768.3 | 0 | none | PENDING |
| core_bypass_B1_init01_lr4x | 19,682,688 | 2,048,000 | 386.58 | 385.13 | 385.10 | 385.09 | 385.07 | +1.49 | -0.02 | 12,605 | 1489.7 | 0 | none | PENDING |
| core_bypass_B2_init005_lr4x | 19,682,688 | 2,048,000 | 381.59 | 380.40 | 380.39 | 380.40 | 380.39 | +1.20 | -0.01 | 12,344 | 1489.7 | 0 | none | PENDING |
| core_bypass_B3_init005_lr2x | 19,682,688 | 2,048,000 | 378.87 | 377.43 | 377.34 | 377.34 | 377.35 | +1.53 | +0.01 | 12,331 | 1489.7 | 0 | none | PENDING |
| core_bypass_B4_init002_lr4x | 19,682,688 | 2,048,000 | 375.95 | 374.93 | 374.81 | 374.81 | 374.80 | +1.14 | -0.00 | 12,899 | 1489.7 | 0 | none | PENDING |
