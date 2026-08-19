#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

command -v curl >/dev/null || { echo "curl is not on PATH"; exit 1; }

base_url="http://127.0.0.1:${PORT}"
curl -fsS "${base_url}/v1/models"
printf '\n'

curl -fsS "${base_url}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$(printf '{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain speculative decoding in exactly two concise sentences.\"}],\"temperature\":0,\"max_tokens\":160}' "${SERVED_MODEL_NAME}")"
printf '\n'

echo "Speculative metrics (if exported by this SGLang build):"
curl -fsS "${base_url}/metrics" | grep -Ei 'spec.*(accept|draft)|accept.*length' | head -30 || true
