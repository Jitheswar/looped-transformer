# 3× NVIDIA A100-80GB HPC Pre-Flight Report

Pre-flight readiness summary for `looped-transformer/` ahead of the Jan 27 HPC allocation (`3× NVIDIA A100-80GB`, FSDP1 `FULL_SHARD`, `bfloat16`, Triton chunked `lm_head` + CE, Hybrid Muon + AdamW, `k_bptt=8`).

## Locked Config Comparison (`data/pilot_mix_shards` — 2,980,000,271 train tokens)

| Field | `configs/pilot_150m.yaml` | `configs/prod_1b.yaml` |
| --- | --- | --- |
| Unique Parameters | `161,939,584` (`161.9M`) | `1,103,110,656` (`1,103.1M`) |
| Architecture (`P-C-C`, `d_model`, `heads/kv`, `mlp`) | `2-6-2`, `768`, `12/4`, `2560` | `4-6-4`, `2304`, `18/6`, `6144` |
| `vocab_size` | `50304` | `50304` |
| `halting_probe` | `"coda"` | `"coda"` |
| `micro_batch_size` (per GPU) | `32` | `4` |
| `grad_accum` | `3` | `24` |
| `seq_len` | `2048` | `4096` |
| `global_batch_tokens` (`3 × mb × ga × seq`) | `589,824` (`0.59M`) | `1,179,648` (`1.18M`) |
| `total_steps` (3B / 2.98B train tokens) | `5,053` | `2,527` |
| Est. Peak VRAM / GPU (3× A100-80GB) | `48.69 GB` | `60.55 GB` |
| Headroom (for `torch.compile` & fragmentation) | `31.31 GB` | `19.45 GB` |
| Next Power-of-2 `micro_batch_size` VRAM | `93.03 GB` (`mb=64`, OOM) | `109.07 GB` (`mb=8`, OOM) |
| Est. Wall Time @ 35% MFU (2.98B tokens) | `13.4h` | `132.9h` |
| Tokenizer | `hf:tokenizers/looped_50k/tokenizer.json` | `hf:tokenizers/looped_50k/tokenizer.json` |
| Data Dir | `data/pilot_mix_shards` | `data/pilot_mix_shards` |
| Preemption Drill Status | **PASS** (`SIGTERM` + `--resume auto`, `0.000e+00` diff) | **PASS** (shared `train.py` / `checkpoint.py` path) |

> **Note:** `prod_1b.yaml` `vocab_size` was aligned from `32000` to `50304` to match `tokenizers/looped_50k/tokenizer.json` and `data/pilot_mix_shards` (increasing embedding/head parameters from `1,018.8M` to `1,103.1M` without changing any hidden width, head count, layer count, or recurrence parameter).

## Analytical VRAM Breakdown (`scripts/calc_hpc_batch.py`)

Modeled from exact `meta`-device parameter counts under FSDP1 `FULL_SHARD` (`world_size=3`, FP32 master weights/grads/optimizer states, `no_sync()` BF16 grad accumulation buffer, Triton in-place chunked CE `chunk_size=1024`, Core activation checkpointing, and `2.5 GiB + 12%` runtime/allocator overhead):

| Component | `pilot_150m.yaml` (`mb=32, ga=3, seq=2048`) | `prod_1b.yaml` (`mb=4, ga=24, seq=4096`) |
| --- | --- | --- |
| Sharded FP32 master weights | `0.20 GB` | `1.37 GB` |
| Sharded FP32 grads (+ `no_sync` BF16 buffer) | `0.50 GB` | `3.42 GB` |
| Sharded FP32 optimizer states (Hybrid Muon+AdamW) | `0.30 GB` | `1.66 GB` |
| FSDP transient buffers + Muon all-gather | `0.35 GB` | `1.31 GB` |
| Activations (checkpointed Core, `k_bptt=8`) | `39.59 GB` | `43.32 GB` |
| Chunked Triton `lm_head` + CE workspace | `0.31 GB` | `0.74 GB` |
| Runtime / CUDA / NCCL / compile overhead | `7.45 GB` | `8.72 GB` |
| **Total Peak VRAM / GPU** | **`48.69 GB`** | **`60.55 GB`** |
| **Free Headroom / GPU** | **`31.31 GB`** | **`19.45 GB`** |

Calibration check against local RTX 3050 6GB CUDA runs (`autocast(bf16)`, `activation_checkpointing=True`, `k_bptt=8`, `r=16`, `aux=True`):
- `pilot_150m` (`BT=2048`): measured peak activation delta `1,371.8 MB` (`685.9 KB/tok`, `peak_reserved/peak_alloc = 1.042` with `expandable_segments:True`).

## Preemption & Auto-Resume Verification

Hardened components:
- **`src/looped_tf/checkpoint.py`**: Atomic staging directory (`.tmp_step_XXXXXXXX` → `os.replace`), fsync'd `latest.txt.tmp` → `os.replace`, validation of `trainer_state.pt` + (`dcp/` or `model_optim.pt`), and signal-safe `PreemptionSignalHandler` (`SIGTERM` / `SIGUSR1`) with distributed `all_reduce(MAX)` consensus.
- **`src/looped_tf/telemetry.py`**: Added `TelemetryLogger.flush()` (`flush()` + `os.fsync()`).
- **`scripts/train.py` & `scripts/sft.py`**: Added `--resume auto` (distributed broadcast from rank 0; starts fresh if no checkpoint exists), gradient accumulation with `model.no_sync()` (`scripts/train.py`), clean post-step preemption stop (skipping slow safetensors offload), and fixed cold-start CUDA initialization before `torch.cuda.reset_peak_memory_stats(device)` (`scripts/sft.py`).

Local subprocess drill (`tests/test_preemption.py`, CUDA `bfloat16`, Hybrid Muon):
- Uninterrupted reference (steps 1..6): `ref_loss_6 = 8.78763390`
- Preempted run (`os.kill(pid, signal.SIGTERM)` after step >= 2): stopped cleanly after step `3` with `exit_code = 0` and valid checkpoint `step_00000003`.
- Resumed run (`--resume auto` to step 6): `steps = [1, 2, 3, 4, 5, 6]` (zero skipped, zero duplicated), `res_loss_6 = 8.78763390`, **`|Δloss| = 0.000e+00`** (well below `1e-2` GPU / `1e-3` CPU gate).
- SFT drill (`scripts/sft.py`, `SIGTERM` + `--resume auto`): **PASS** (`steps = [1, 2, 3, 4, 5]`, clean exit `0`).

## Jan 27 Launch Commands

`scripts/launch_hpc.sh` wraps `torchrun --standalone --nproc_per_node=3` with `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=4`, pre-flight artifact checks (`data/pilot_mix_shards/meta.json` and `tokenizers/looped_50k/tokenizer.json`), signal forwarding (`TERM`, `USR1`, `INT`), and `--resume auto` by default.

```bash
# Pilot 150M run (3x A100-80GB, auto-resumes on re-run after preemption)
./scripts/launch_hpc.sh pilot

# Production 1B run
./scripts/launch_hpc.sh prod

# General SFT from a completed checkpoint
./scripts/launch_hpc.sh sft checkpoints/pilot_150m

# Verify command and pre-flight checks without launching
./scripts/launch_hpc.sh pilot --dry-run
```
