#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

usage() {
    cat <<'EOF' >&2
Usage:
  ./scripts/launch_hpc.sh pilot [extra train.py args...]
  ./scripts/launch_hpc.sh prod  [extra train.py args...]
  ./scripts/launch_hpc.sh sft <ckpt> [extra sft.py args...]

Options:
  --dry-run        Run pre-flight checks, print resolved command, and exit 0.
  --no-resume      Do not inject '--resume auto'.
  --output-dir DIR Override default output directory.
  --resume VAL     Override default '--resume auto'.
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

MODE="$1"
shift

# Safe NCCL / CUDA / OpenMP runtime defaults for 3x A100-80GB.
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
NPROC_PER_NODE="${NPROC_PER_NODE:-3}"

# Locate torchrun (prefer project venv).
if [[ -x "${PROJECT_ROOT}/.venv/bin/torchrun" ]]; then
    TORCHRUN="${PROJECT_ROOT}/.venv/bin/torchrun"
elif command -v torchrun >/dev/null 2>&1; then
    TORCHRUN="$(command -v torchrun)"
else
    echo "[launch_hpc] ERROR: torchrun not found in .venv/bin or PATH." >&2
    exit 1
fi

SCRIPT_PATH=""
CONFIG_PATH=""
DEFAULT_OUT_DIR=""
INIT_FROM=""

case "${MODE}" in
    pilot)
        SCRIPT_PATH="scripts/train.py"
        CONFIG_PATH="configs/pilot_150m.yaml"
        DEFAULT_OUT_DIR="checkpoints/pilot_150m"
        ;;
    prod)
        SCRIPT_PATH="scripts/train.py"
        CONFIG_PATH="configs/prod_1b.yaml"
        DEFAULT_OUT_DIR="checkpoints/prod_1b"
        ;;
    sft)
        if [[ $# -lt 1 || "$1" == --* ]]; then
            echo "[launch_hpc] ERROR: 'sft' mode requires a <ckpt> path." >&2
            usage
            exit 2
        fi
        INIT_FROM="$1"
        shift
        SCRIPT_PATH="scripts/sft.py"
        CONFIG_PATH="configs/sft_general.yaml"
        DEFAULT_OUT_DIR="checkpoints/sft_general"
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "[launch_hpc] ERROR: Unknown mode '${MODE}'." >&2
        usage
        exit 2
        ;;
esac

DRY_RUN=0
NO_RESUME=0
HAS_OUTPUT_DIR=0
HAS_RESUME=0
OUTPUT_DIR="${DEFAULT_OUT_DIR}"
DATA_DIR="data/pilot_mix_shards"
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --no-resume)
            NO_RESUME=1
            shift
            ;;
        --output-dir)
            if [[ $# -lt 2 ]]; then
                echo "[launch_hpc] ERROR: --output-dir requires a value." >&2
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
                echo "[launch_hpc] ERROR: --resume requires a value." >&2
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
        --data-dir)
            if [[ $# -lt 2 ]]; then
                echo "[launch_hpc] ERROR: --data-dir requires a value." >&2
                exit 2
            fi
            DATA_DIR="$2"
            FORWARD_ARGS+=("$1" "$2")
            shift 2
            ;;
        --data-dir=*)
            DATA_DIR="${1#*=}"
            FORWARD_ARGS+=("$1")
            shift
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

# Pre-flight assertions: fail fast before spawning distributed workers.
DATA_META="${DATA_DIR}/meta.json"
TOKENIZER_JSON="tokenizers/looped_50k/tokenizer.json"

if [[ "${MODE}" != "sft" && ! -f "${DATA_META}" ]]; then
    echo "[launch_hpc] ERROR: Missing dataset metadata: ${DATA_META}" >&2
    exit 1
fi
if [[ ! -f "${TOKENIZER_JSON}" ]]; then
    echo "[launch_hpc] ERROR: Missing tokenizer artifact: ${TOKENIZER_JSON}" >&2
    exit 1
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "[launch_hpc] ERROR: Missing config file: ${CONFIG_PATH}" >&2
    exit 1
fi
if [[ "${MODE}" == "sft" && ! -e "${INIT_FROM}" ]]; then
    echo "[launch_hpc] ERROR: Initial SFT checkpoint not found: ${INIT_FROM}" >&2
    exit 1
fi

FINAL_ARGS=("--config" "${CONFIG_PATH}")
if [[ "${MODE}" == "sft" ]]; then
    FINAL_ARGS+=("--init-from" "${INIT_FROM}")
fi
if [[ "${HAS_OUTPUT_DIR}" -eq 0 ]]; then
    FINAL_ARGS+=("--output-dir" "${OUTPUT_DIR}")
fi
if [[ "${NO_RESUME}" -eq 0 && "${HAS_RESUME}" -eq 0 ]]; then
    FINAL_ARGS+=("--resume" "auto")
fi
FINAL_ARGS+=("${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}")

LAUNCH_CMD=("${TORCHRUN}" "--standalone" "--nproc_per_node=${NPROC_PER_NODE}" "${SCRIPT_PATH}" "${FINAL_ARGS[@]}")

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[launch_hpc] DRY-RUN OK (mode=${MODE})"
    echo "TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING}"
    echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
    echo "OMP_NUM_THREADS=${OMP_NUM_THREADS}"
    echo "TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM}"
    echo "${LAUNCH_CMD[*]}"
    exit 0
fi

CHILD_PID=""
forward_signal() {
    local sig="$1"
    if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        echo "[launch_hpc] Received ${sig}; forwarding to torchrun (pid=${CHILD_PID})..." >&2
        kill -"${sig}" "${CHILD_PID}" 2>/dev/null || true
    fi
}
trap 'forward_signal TERM' TERM
trap 'forward_signal USR1' USR1
trap 'forward_signal INT' INT

echo "[launch_hpc] Launching (${MODE}): ${LAUNCH_CMD[*]}"
"${LAUNCH_CMD[@]}" &
CHILD_PID=$!
set +e
wait "${CHILD_PID}"
EXIT_CODE=$?
# If wait was interrupted by a trapped signal, wait again for graceful child shutdown.
while kill -0 "${CHILD_PID}" 2>/dev/null; do
    wait "${CHILD_PID}"
    EXIT_CODE=$?
done
set -e
exit "${EXIT_CODE}"
