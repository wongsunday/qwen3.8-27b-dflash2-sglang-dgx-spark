#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

mkdir -p "${HF_CACHE}"

# The checkpoints are public, but an optional token avoids anonymous rate
# limits. Read a simple assignment without sourcing arbitrary shell startup
# code, and never print the value.
if [[ -z "${HF_TOKEN:-}" && -r "${HOME}/.bashrc" ]]; then
  HF_TOKEN="$(sed -n 's/^HF_TOKEN=//p' "${HOME}/.bashrc" | head -1 | tr -d '"' | tr -d "'")"
  export HF_TOKEN
fi

export HF_HOME="${HF_CACHE}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

hf_download() {
  local model="$1"
  local revision="$2"
  if command -v hf >/dev/null; then
    hf download "${model}" --revision "${revision}"
    return
  fi

  command -v docker >/dev/null || {
    echo "Neither the hf CLI nor Docker is available for model download." >&2
    return 127
  }
  # Prefer the pinned base, but the local derivative is built FROM it and
  # carries the same hf CLI, so fall back rather than forcing a base re-pull.
  local image="${BASE_IMAGE}"
  if ! docker image inspect "${image}" >/dev/null 2>&1; then
    image="${LOCAL_IMAGE}"
  fi
  docker image inspect "${image}" >/dev/null 2>&1 || {
    echo "Missing pinned download image; run ./prepare.sh first." >&2
    return 1
  }

  local -a token_args=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    # Pass the variable name only; never interpolate the token into argv.
    token_args=(-e HF_TOKEN)
  fi
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    --entrypoint hf \
    -e HOME=/tmp \
    -e HF_HOME=/hf \
    -e HF_HUB_DISABLE_XET \
    "${token_args[@]}" \
    -v "${HF_CACHE}:/hf" \
    "${image}" \
    download "${model}" --revision "${revision}"
}

download_with_retries() {
  local model="$1"
  local revision="$2"
  local attempt
  for attempt in $(seq 1 10); do
    echo "${model}@${revision}: attempt ${attempt} $(date -Is)"
    if hf_download "${model}" "${revision}"; then
      echo "${model}: DOWNLOAD-OK"
      return 0
    fi
    echo "${model}: retry in 10s"
    sleep 10
  done
  echo "${model}: DOWNLOAD-FAILED" >&2
  return 1
}

download_with_retries "${MODEL_ID}" "${MODEL_REVISION}"
download_with_retries "${DRAFT_MODEL_ID}" "${DRAFT_MODEL_REVISION}"

target_snapshot="$(snapshot_dir "${MODEL_ID}" "${MODEL_REVISION}")"
draft_snapshot="$(snapshot_dir "${DRAFT_MODEL_ID}" "${DRAFT_MODEL_REVISION}")"
[[ -d "${target_snapshot}" ]] || { echo "Missing target snapshot: ${target_snapshot}"; exit 1; }
[[ -d "${draft_snapshot}" ]] || { echo "Missing draft snapshot: ${draft_snapshot}"; exit 1; }

echo "All pinned model downloads completed."
