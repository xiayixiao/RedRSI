#!/usr/bin/env bash
# Standalone launcher for RSI-Adapted vLLM-Ascend (Huawei Ascend NPU) Base Engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${SCRIPT_DIR}/engine_hotswap}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
if [ ! -d "${TARGET_ENGINE_DIR}" ]; then
  TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR}" bash "${SCRIPT_DIR}/install_hotswap_engine.sh"
fi

unset OPEN_RSI_V12_CMD_DIR OPEN_RSI_CONTROL_TOKEN OPEN_RSI_ENGINE_GENERATION
export OPEN_RSI_V12_HOT_HOOK=0
export PYTHONPATH="${TARGET_ENGINE_DIR}/python:${TARGET_ENGINE_DIR}:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
exec "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server --model "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" "$@"
