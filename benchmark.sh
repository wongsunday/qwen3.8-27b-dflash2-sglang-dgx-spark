#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

if [[ -z "${BENCHMARK_SCRIPT:-}" ]]; then
  for candidate in \
    "${RECIPE_DIR}/../local-llm-benchmark/bench_vllm_quick.py" \
    "${RECIPE_DIR}/../../local-llm-benchmark/bench_vllm_quick.py"; do
    if [[ -f "${candidate}" ]]; then
      BENCHMARK_SCRIPT="${candidate}"
      break
    fi
  done
fi

if [[ -z "${BENCHMARK_SCRIPT:-}" || ! -f "${BENCHMARK_SCRIPT}" ]]; then
  echo "Set BENCHMARK_SCRIPT to local-llm-benchmark/bench_vllm_quick.py" >&2
  exit 1
fi

echo "Benchmark execution location: serving host (127.0.0.1)"
python3 "${BENCHMARK_SCRIPT}" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "${SERVED_MODEL_NAME}" \
  --max-tokens "${MAX_TOKENS:-512}" \
  --concurrency ${CONCURRENCY:-1 2 4} \
  --repeats "${REPEATS:-3}" \
  --require-usage
