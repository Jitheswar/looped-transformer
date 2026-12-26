#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Check GPU availability and count via nvidia-smi.
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[SKIP] nvidia-smi not found; >= 2 GPUs required for multi-GPU FSDP FULL_SHARD verification."
    exit 0
fi

if GPU_LINES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
    GPU_COUNT="$(printf '%s\n' "${GPU_LINES}" | sed '/^[[:space:]]*$/d' | wc -l | tr -d '[:space:]')"
else
    GPU_COUNT=0
fi
if [[ -z "${GPU_COUNT}" ]]; then
    GPU_COUNT=0
fi

# Respect CUDA_VISIBLE_DEVICES when set (nvidia-smi ignores it and lists all physical GPUs).
if [[ "${GPU_COUNT}" -gt 0 && -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    CVD_TRIMMED="$(printf '%s' "${CUDA_VISIBLE_DEVICES}" | tr -d '[:space:]')"
    if [[ -z "${CVD_TRIMMED}" || "${CVD_TRIMMED}" == "-1" || "${CVD_TRIMMED}" == "NoDevFiles" ]]; then
        GPU_COUNT=0
    else
        VISIBLE_COUNT=0
        IFS=',' read -r -a _cvd_entries <<< "${CVD_TRIMMED}"
        for _dev in "${_cvd_entries[@]}"; do
            if [[ -n "${_dev}" && "${_dev}" != "-1" && "${_dev}" != "NoDevFiles" ]]; then
                VISIBLE_COUNT=$((VISIBLE_COUNT + 1))
            fi
        done
        if [[ "${VISIBLE_COUNT}" -lt "${GPU_COUNT}" ]]; then
            GPU_COUNT="${VISIBLE_COUNT}"
        fi
    fi
fi

if [[ "${GPU_COUNT}" -lt 2 ]]; then
    echo "[SKIP] Detected ${GPU_COUNT} GPU(s); >= 2 GPUs required for multi-GPU FSDP FULL_SHARD verification."
    exit 0
fi

if [[ -x "${PROJECT_ROOT}/.venv/bin/torchrun" ]]; then
    TORCHRUN="${PROJECT_ROOT}/.venv/bin/torchrun"
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
else
    TORCHRUN="$(command -v torchrun)"
    PYTHON_BIN="$(command -v python3)"
fi

TORCH_GPU_COUNT="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)"
if [[ "${TORCH_GPU_COUNT}" =~ ^[0-9]+$ && "${TORCH_GPU_COUNT}" -lt "${GPU_COUNT}" ]]; then
    GPU_COUNT="${TORCH_GPU_COUNT}"
fi
if [[ "${GPU_COUNT}" -lt 2 ]]; then
    echo "[SKIP] Detected ${GPU_COUNT} GPU(s); >= 2 GPUs required for multi-GPU FSDP FULL_SHARD verification."
    exit 0
fi

echo "[verify_multigpu_fsdp] Detected ${GPU_COUNT} GPUs. Running 2-GPU FSDP + DCP (AdamW & Muon) pytest..."
"${TORCHRUN}" --standalone --nproc_per_node=2 -m pytest tests/test_checkpoint_resume.py -k test_fsdp_dcp_checkpoint_resume

SMOKE_DIR="$(mktemp -d -t pilot_fsdp_smoke_XXXXXX)"
cleanup() {
    rm -rf "${SMOKE_DIR}"
}
trap cleanup EXIT

echo "[verify_multigpu_fsdp] Running 2-GPU pilot_150m.yaml smoke test (steps 1..25)..."
timeout 600 env NUM_GPUS=2 bash scripts/launch_pilot.sh \
    --config configs/pilot_150m.yaml \
    --output-dir "${SMOKE_DIR}" \
    --max-steps 25 \
    --checkpoint-interval 25 \
    --log-interval 5 \
    --no-resume

if [[ ! -d "${SMOKE_DIR}/checkpoints/step_00000025/dcp" ]]; then
    echo "[verify_multigpu_fsdp] ERROR: Expected DCP checkpoint at ${SMOKE_DIR}/checkpoints/step_00000025/dcp" >&2
    exit 1
fi

echo "[verify_multigpu_fsdp] Restarting/resuming 2-GPU pilot_150m.yaml smoke test (steps 25..50)..."
timeout 600 env NUM_GPUS=2 bash scripts/launch_pilot.sh \
    --config configs/pilot_150m.yaml \
    --output-dir "${SMOKE_DIR}" \
    --max-steps 50 \
    --checkpoint-interval 25 \
    --log-interval 5 \
    --resume latest

"${PYTHON_BIN}" - "${SMOKE_DIR}" <<'PY'
import json
import math
import sys
from pathlib import Path

smoke_dir = Path(sys.argv[1])
assert (smoke_dir / "model.safetensors").is_file(), "Missing model.safetensors"
assert (smoke_dir / "config.json").is_file(), "Missing config.json"
metrics_path = smoke_dir / "metrics.jsonl"
assert metrics_path.is_file(), "Missing metrics.jsonl"

train_recs = []
for line in metrics_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    if rec.get("type") == "train":
        train_recs.append(rec)

steps = {int(r["step"]) for r in train_recs}
assert 25 in steps, f"Missing step 25 in logged steps: {sorted(steps)}"
assert 50 in steps, f"Missing step 50 in logged steps: {sorted(steps)}"
for rec in train_recs:
    assert math.isfinite(float(rec["loss"])), f"Non-finite loss: {rec}"
    assert math.isfinite(float(rec["grad_norm"])), f"Non-finite grad_norm: {rec}"

print(f"[verify_multigpu_fsdp] PASSED: verified finite losses across {len(train_recs)} records (steps up to {max(steps)}).")
PY
