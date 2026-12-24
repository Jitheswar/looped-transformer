#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Locate torchrun (prefer project venv).
if [[ -x "${PROJECT_ROOT}/.venv/bin/torchrun" ]]; then
    TORCHRUN="${PROJECT_ROOT}/.venv/bin/torchrun"
elif command -v torchrun >/dev/null 2>&1; then
    TORCHRUN="$(command -v torchrun)"
else
    echo "[launch_pilot] ERROR: torchrun not found in .venv/bin or PATH." >&2
    exit 1
fi

# Production NCCL / CUDA runtime environment defaults.
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

NUM_GPUS="${NUM_GPUS:-1}"
CONFIG="configs/pilot_150m.yaml"
OUTPUT_DIR="checkpoints/pilot_150m"
HAS_CONFIG=0
HAS_OUTPUT_DIR=0
HAS_RESUME=0
NO_RESUME=0
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-resume)
            NO_RESUME=1
            shift
            ;;
        --config)
            if [[ $# -lt 2 ]]; then
                echo "[launch_pilot] ERROR: --config requires a value." >&2
                exit 2
            fi
            CONFIG="$2"
            HAS_CONFIG=1
            FORWARD_ARGS+=("$1" "$2")
            shift 2
            ;;
        --config=*)
            CONFIG="${1#*=}"
            HAS_CONFIG=1
            FORWARD_ARGS+=("$1")
            shift
            ;;
        --output-dir)
            if [[ $# -lt 2 ]]; then
                echo "[launch_pilot] ERROR: --output-dir requires a value." >&2
                exit 2
            fi
            OUTPUT_DIR="$2"
            HAS_OUTPUT_DIR=1
            FORWARD_ARGS+=("$1" "$2")
            shift 2
            ;;
        --output-dir=*)
            OUTPUT_DIR="${1#*=}"
            HAS_OUTPUT_DIR=1
            FORWARD_ARGS+=("$1")
            shift
            ;;
        --resume)
            if [[ $# -lt 2 ]]; then
                echo "[launch_pilot] ERROR: --resume requires a value." >&2
                exit 2
            fi
            HAS_RESUME=1
            FORWARD_ARGS+=("$1" "$2")
            shift 2
            ;;
        --resume=*)
            HAS_RESUME=1
            FORWARD_ARGS+=("$1")
            shift
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

FINAL_ARGS=()
if [[ "${HAS_CONFIG}" -eq 0 ]]; then
    FINAL_ARGS+=("--config" "${CONFIG}")
fi
if [[ "${HAS_OUTPUT_DIR}" -eq 0 ]]; then
    FINAL_ARGS+=("--output-dir" "${OUTPUT_DIR}")
fi
FINAL_ARGS+=("${FORWARD_ARGS[@]}")

# Auto-detect latest resumable checkpoint in --output-dir unless disabled or overridden.
if [[ "${NO_RESUME}" -eq 0 && "${HAS_RESUME}" -eq 0 ]]; then
    CKPT_ROOT="${OUTPUT_DIR}/checkpoints"
    LATEST_CKPT=""
    if [[ -f "${CKPT_ROOT}/latest.txt" ]]; then
        REL_NAME="$(head -n 1 "${CKPT_ROOT}/latest.txt" | tr -d '[:space:]')"
        if [[ -n "${REL_NAME}" && -f "${CKPT_ROOT}/${REL_NAME}/trainer_state.pt" ]]; then
            LATEST_CKPT="${CKPT_ROOT}/${REL_NAME}"
        fi
    fi
    if [[ -z "${LATEST_CKPT}" && -d "${CKPT_ROOT}" ]]; then
        CANDIDATE="$(find "${CKPT_ROOT}" -maxdepth 1 -type d -name 'step_*' | sort | tail -n 1 || true)"
        if [[ -n "${CANDIDATE}" && -f "${CANDIDATE}/trainer_state.pt" ]]; then
            LATEST_CKPT="${CANDIDATE}"
        fi
    fi
    if [[ -n "${LATEST_CKPT}" ]]; then
        echo "[launch_pilot] Auto-resuming from ${LATEST_CKPT}"
        FINAL_ARGS+=("--resume" "${LATEST_CKPT}")
    fi
fi

CHILD_PID=""
forward_signal() {
    local sig="$1"
    if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        echo "[launch_pilot] Received ${sig}; forwarding to torchrun (pid=${CHILD_PID})..." >&2
        kill -"${sig}" "${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" 2>/dev/null || true
    fi
    exit 143
}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

echo "[launch_pilot] Launching: ${TORCHRUN} --standalone --nproc_per_node=${NUM_GPUS} scripts/train.py ${FINAL_ARGS[*]}"
"${TORCHRUN}" --standalone --nproc_per_node="${NUM_GPUS}" scripts/train.py "${FINAL_ARGS[@]}" &
CHILD_PID=$!
wait "${CHILD_PID}"
