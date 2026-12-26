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
if [[ "${NO_RESUME}" -eq 0 && "${HAS_RESUME}" -eq 0 ]]; then
    FINAL_ARGS+=("--resume" "auto")
fi
FINAL_ARGS+=("${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}")

LAUNCH_CMD=("${TORCHRUN}" "--standalone" "--nproc_per_node=${NUM_GPUS}" "scripts/train.py" "${FINAL_ARGS[@]}")

PREEMPT_GRACE_SECONDS="${PREEMPT_GRACE_SECONDS:-300}"
PREEMPT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/looped_tf_preempt.XXXXXX")"
export LOOPED_TF_PREEMPT_FILE="${PREEMPT_DIR}/stop"
export LOOPED_TF_PREEMPT_DONE_FILE="${PREEMPT_DIR}/done"

cleanup_preempt_dir() {
    rm -rf "${PREEMPT_DIR}"
}
trap cleanup_preempt_dir EXIT

CHILD_PID=""
PREEMPT_REQUESTED=0
SIGNALED_WORKERS=0

list_child_pids() {
    local parent="$1"
    ps -o pid= --ppid "${parent}" 2>/dev/null | awk '{print $1}' || true
}

signal_workers_usr1() {
    if [[ -z "${CHILD_PID}" ]]; then
        return
    fi
    local pids
    pids="$(list_child_pids "${CHILD_PID}")"
    if [[ -n "${pids}" ]]; then
        local wpid
        for wpid in ${pids}; do
            kill -USR1 "${wpid}" 2>/dev/null || true
        done
        SIGNALED_WORKERS=1
        echo "[launch_pilot] Signaled workers with USR1: ${pids//$'\n'/ }" >&2
    fi
}

handle_preempt() {
    local sig="$1"
    PREEMPT_REQUESTED=1
    : > "${LOOPED_TF_PREEMPT_FILE}"
    echo "[launch_pilot] Received ${sig}; initiating graceful preemption save (grace=${PREEMPT_GRACE_SECONDS}s)..." >&2
    if [[ "${SIGNALED_WORKERS}" -eq 0 ]]; then
        signal_workers_usr1
    fi
}

handle_int() {
    PREEMPT_REQUESTED=1
    : > "${LOOPED_TF_PREEMPT_FILE}"
    echo "[launch_pilot] Received INT; initiating graceful shutdown..." >&2
    if [[ "${SIGNALED_WORKERS}" -eq 0 ]]; then
        signal_workers_usr1
    fi
    if [[ "${SIGNALED_WORKERS}" -eq 0 && -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        kill -INT "${CHILD_PID}" 2>/dev/null || true
    fi
}

trap 'handle_preempt TERM' TERM
trap 'handle_preempt USR1' USR1
trap 'handle_int' INT

echo "[launch_pilot] Launching: ${LAUNCH_CMD[*]}"
( trap '' USR1; exec "${LAUNCH_CMD[@]}" ) &
CHILD_PID=$!
set +e
wait "${CHILD_PID}"
EXIT_CODE=$?
if kill -0 "${CHILD_PID}" 2>/dev/null; then
    GRACE_START="${SECONDS}"
    ESCALATED=0
    while kill -0 "${CHILD_PID}" 2>/dev/null; do
        if [[ "${PREEMPT_REQUESTED}" -eq 1 ]]; then
            if [[ "${SIGNALED_WORKERS}" -eq 0 ]]; then
                signal_workers_usr1
            fi
            ELAPSED=$((SECONDS - GRACE_START))
            if [[ "${ESCALATED}" -eq 0 && "${ELAPSED}" -ge "${PREEMPT_GRACE_SECONDS}" ]]; then
                echo "[launch_pilot] Preemption grace period (${PREEMPT_GRACE_SECONDS}s) expired; sending TERM to torchrun (pid=${CHILD_PID})..." >&2
                kill -TERM "${CHILD_PID}" 2>/dev/null || true
                ESCALATED=1
            fi
            sleep 0.2
        else
            wait "${CHILD_PID}"
            EXIT_CODE=$?
        fi
    done
    wait "${CHILD_PID}"
    EXIT_CODE=$?
elif [[ "${PREEMPT_REQUESTED}" -eq 1 ]]; then
    wait "${CHILD_PID}"
    EXIT_CODE=$?
fi
set -e

if [[ "${PREEMPT_REQUESTED}" -eq 1 && -f "${LOOPED_TF_PREEMPT_DONE_FILE}" ]]; then
    if [[ "${EXIT_CODE}" -ne 0 ]]; then
        echo "[launch_pilot] Clean preemption checkpoint confirmed (torchrun rc=${EXIT_CODE}); exiting 0." >&2
    fi
    EXIT_CODE=0
fi
exit "${EXIT_CODE}"
