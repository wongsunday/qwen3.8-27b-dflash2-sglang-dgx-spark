#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

command -v docker >/dev/null || { echo "docker is not on PATH"; exit 1; }

echo "Preparing pinned SGLang runtime"
echo "Base image: ${BASE_IMAGE}"
echo "SGLang commit: ${SGLANG_REF}"
echo "Local image: ${LOCAL_IMAGE}"

docker pull "${BASE_IMAGE}"

current_ref="$(docker image inspect "${LOCAL_IMAGE}" --format '{{index .Config.Labels "ai.sglang.build.commit"}}' 2>/dev/null || true)"
if [[ "${current_ref}" == "${SGLANG_REF}" ]]; then
  echo "${LOCAL_IMAGE} already contains ${SGLANG_REF}"
  exit 0
fi

docker build \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "SGLANG_REF=${SGLANG_REF}" \
  --tag "${LOCAL_IMAGE}" \
  "${RECIPE_DIR}"

built_ref="$(docker image inspect "${LOCAL_IMAGE}" --format '{{index .Config.Labels "ai.sglang.build.commit"}}')"
if [[ "${built_ref}" != "${SGLANG_REF}" ]]; then
  echo "Built image commit mismatch: ${built_ref}" >&2
  exit 1
fi

echo "PREPARE-OK ${LOCAL_IMAGE} ${built_ref}"
