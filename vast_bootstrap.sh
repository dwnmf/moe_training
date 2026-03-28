#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PERSIST_ROOT="${PERSIST_ROOT:-/workspace/persist}"
HF_HOME="${HF_HOME:-$PERSIST_ROOT/hf_cache}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PERSIST_ROOT/outputs}"
BOOTSTRAP_MODE="${BOOTSTRAP_MODE:-ui}"
INSTALL_SCOPE="${INSTALL_SCOPE:-system}"
INSTALL_PROFILE="${INSTALL_PROFILE:-official-unsloth}"
FLASH_ATTN_MODE="${FLASH_ATTN_MODE:-force}"
FLASH_ATTN_REINSTALL="${FLASH_ATTN_REINSTALL:-fresh}"
VERIFY_INSTALL="${VERIFY_INSTALL:-1}"
TRAIN_ARGS="${TRAIN_ARGS:-}"

mkdir -p "$PERSIST_ROOT" "$HF_HOME" "$OUTPUT_ROOT"

export PERSIST_ROOT
export HF_HOME
export OUTPUT_ROOT
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export APP_HOST="${APP_HOST:-0.0.0.0}"
export APP_PORT="${APP_PORT:-7860}"

VERIFY_FLAG="--verify"
if [[ "$VERIFY_INSTALL" == "0" ]]; then
  VERIFY_FLAG="--no-verify"
fi

python "$ROOT_DIR/install_training_stack.py" \
  --install-scope "$INSTALL_SCOPE" \
  --install-profile "$INSTALL_PROFILE" \
  --persist-root "$PERSIST_ROOT" \
  --flash-attn "$FLASH_ATTN_MODE" \
  --flash-attn-reinstall "$FLASH_ATTN_REINSTALL" \
  "$VERIFY_FLAG"

echo
echo "Vast.ai environment is ready."
echo "PERSIST_ROOT=$PERSIST_ROOT"
echo "HF_HOME=$HF_HOME"
echo "OUTPUT_ROOT=$OUTPUT_ROOT"
echo "BOOTSTRAP_MODE=$BOOTSTRAP_MODE"
echo

case "$BOOTSTRAP_MODE" in
  ui)
    echo "Starting web UI on ${APP_HOST}:${APP_PORT}"
    exec python "$ROOT_DIR/app.py"
    ;;
  train)
    echo "Starting training run"
    if [[ -z "$TRAIN_ARGS" ]]; then
      echo "TRAIN_ARGS is empty. Example:"
      echo 'TRAIN_ARGS="--model-name Qwen/Qwen3.5-4B --chat-template-mode auto" BOOTSTRAP_MODE=train bash vast_bootstrap.sh'
      exit 1
    fi
    # shellcheck disable=SC2206
    TRAIN_ARGS_ARRAY=($TRAIN_ARGS)
    exec python "$ROOT_DIR/train_qwen35_cli.py" "${TRAIN_ARGS_ARRAY[@]}"
    ;;
  install-only)
    cat <<EOF

Install finished. Start modes:
- UI: BOOTSTRAP_MODE=ui bash $ROOT_DIR/vast_bootstrap.sh
- Train: BOOTSTRAP_MODE=train TRAIN_ARGS="--model-name Qwen/Qwen3.5-4B --chat-template-mode auto" bash $ROOT_DIR/vast_bootstrap.sh

Example:
python $ROOT_DIR/train_qwen35_cli.py \\
  --model-name Qwen/Qwen3.5-4B \\
  --output-root "$OUTPUT_ROOT" \\
  --chat-template-mode auto

Web UI:
python $ROOT_DIR/app.py
EOF
    ;;
  *)
    echo "Unknown BOOTSTRAP_MODE: $BOOTSTRAP_MODE" >&2
    echo "Supported values: ui, train, install-only" >&2
    exit 1
    ;;
esac
