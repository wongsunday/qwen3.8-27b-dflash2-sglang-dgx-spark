#!/usr/bin/env bash

RECIPE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck source=../config/default.env
source "${RECIPE_DIR}/config/default.env"
if [[ -r "${RECIPE_DIR}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${RECIPE_DIR}/.env"
fi

HF_CACHE="${HF_CACHE:-${RECIPE_DIR}/.cache/huggingface}"
TRITON_CACHE="${TRITON_CACHE:-${RECIPE_DIR}/.cache/triton}"
SGLANG_CACHE="${SGLANG_CACHE:-${RECIPE_DIR}/.cache/sglang}"
LOG_FILE="${LOG_FILE:-${RECIPE_DIR}/.sglang.log}"
PID_FILE="${PID_FILE:-${RECIPE_DIR}/.sglang.container-id}"
READY_URL="http://127.0.0.1:${PORT}/v1/models"

# Map "org/name" to its cache path so MODEL_ID can be overridden without
# editing the scripts that consume it.
snapshot_dir() {
  local model="$1"
  local revision="$2"
  printf '%s/hub/models--%s/snapshots/%s' \
    "${HF_CACHE}" "${model//\//--}" "${revision}"
}

case "${MODE}" in
  dflash|baseline) ;;
  *)
    echo "MODE must be dflash or baseline; got: ${MODE}" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac
