#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

env_args=(
  -e HF_HOME=/root/.cache/huggingface
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e SGLANG_CACHE_DIR=/root/.cache/sglang
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e CUTE_DSL_ARCH=sm_121a
)
if [[ -n "${HF_TOKEN:-}" ]]; then
  # Pass only the variable name. The secret value never enters process args.
  env_args+=(-e HF_TOKEN)
fi

server_args=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_ID}"
  --revision "${MODEL_REVISION}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${API_HOST}"
  --port "${PORT}"
  --tp-size 1
  --dtype "${DTYPE}"
  --context-length "${CONTEXT_LENGTH}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --page-size "${PAGE_SIZE}"
  --attention-backend "${ATTENTION_BACKEND}"
  --mamba-ssm-dtype "${MAMBA_SSM_DTYPE}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS}"
  --disable-prefill-cuda-graph
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --enable-metrics
)

# Without this, SGLang sizes the KV pool to fill MEM_FRACTION_STATIC, which on a
# 128 GB unified-memory box means ~61 GB of KV for four concurrent full-context
# requests. Cap it to what the workload actually needs.
if [[ -n "${MAX_TOTAL_TOKENS:-}" ]]; then
  server_args+=(--max-total-tokens "${MAX_TOTAL_TOKENS}")
fi

# Qwen3.8 defaults enable_thinking=true. Reasoning tokens accept far worse than
# code under speculative decoding, so the default is a throughput decision.
if [[ -n "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}" ]]; then
  server_args+=(--default-chat-template-kwargs "${DEFAULT_CHAT_TEMPLATE_KWARGS}")
fi

if [[ "${MODE}" == "dflash" ]]; then
  server_args+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DRAFT_MODEL_ID}"
    --speculative-draft-model-revision "${DRAFT_MODEL_REVISION}"
    --speculative-num-draft-tokens "${DFLASH_BLOCK_SIZE}"
    --speculative-draft-attention-backend "${DRAFT_ATTENTION_BACKEND}"
  )
fi

docker_cmd=(
  docker run -d
  --name "${CONTAINER_NAME}"
  --network host
  --ipc host
  --privileged
  --gpus all
  "${env_args[@]}"
  -v "${HF_CACHE}:/root/.cache/huggingface"
  -v "${TRITON_CACHE}:/root/.cache/triton"
  -v "${SGLANG_CACHE}:/root/.cache/sglang"
  "${LOCAL_IMAGE}"
  "${server_args[@]}"
)

if [[ "${PRINT_ONLY:-0}" == "1" ]]; then
  printf '%q ' "${docker_cmd[@]}"
  printf '\n'
  exit 0
fi

command -v docker >/dev/null || { echo "docker is not on PATH"; exit 1; }
command -v curl >/dev/null || { echo "curl is not on PATH"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is not on PATH"; exit 1; }

docker image inspect "${LOCAL_IMAGE}" >/dev/null 2>&1 || {
  echo "Missing ${LOCAL_IMAGE}; run ./prepare.sh first."
  exit 1
}

target_snapshot="$(snapshot_dir "${MODEL_ID}" "${MODEL_REVISION}")"
draft_snapshot="$(snapshot_dir "${DRAFT_MODEL_ID}" "${DRAFT_MODEL_REVISION}")"
if [[ ! -d "${target_snapshot}" || ( "${MODE}" == "dflash" && ! -d "${draft_snapshot}" ) ]]; then
  echo "Pinned model files are not prepared in ${HF_CACHE}."
  echo "Run ./download.sh first; it is resumable and may take a long time."
  exit 1
fi

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "${CONTAINER_NAME} is already running"
  exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker logs "${CONTAINER_NAME}" > "${RECIPE_DIR}/.last-container.log" 2>&1 || true
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

mkdir -p "${HF_CACHE}" "${TRITON_CACHE}" "${SGLANG_CACHE}"

echo "Starting ${MODEL_ID}@${MODEL_REVISION}"
echo "Precision: ${DTYPE}; mode: ${MODE}; DFlash block: ${DFLASH_BLOCK_SIZE}"
echo "SGLang image: ${LOCAL_IMAGE} (${SGLANG_REF})"
echo "Listening on http://${API_HOST}:${PORT}"

container_id="$("${docker_cmd[@]}")"
printf '%s\n' "${container_id}" > "${PID_FILE}"
: > "${LOG_FILE}"

log_follow_pid=""
cleanup() {
  if [[ -n "${log_follow_pid}" ]] && kill -0 "${log_follow_pid}" 2>/dev/null; then
    kill "${log_follow_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

docker logs -f "${CONTAINER_NAME}" 2>&1 | tee -a "${LOG_FILE}" &
log_follow_pid=$!

echo "Waiting for API readiness at ${READY_URL}"
heartbeat=0
until curl -fsS "${READY_URL}" >/dev/null 2>&1; do
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "SGLang container exited before becoming ready"
    tail -n 250 "${LOG_FILE}" || true
    exit 1
  fi
  if (( heartbeat % 6 == 0 )); then
    echo "  still starting..."
  fi
  heartbeat=$((heartbeat + 1))
  sleep 5
done

echo "SGLang is ready"
echo "OpenAI base URL: http://127.0.0.1:${PORT}/v1"
echo "Served model: ${SERVED_MODEL_NAME}"
