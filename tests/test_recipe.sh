#!/usr/bin/env bash
set -euo pipefail

recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

for script in "${recipe_dir}"/*.sh "${recipe_dir}"/lib/*.sh; do
  bash -n "${script}"
done
python3 -m py_compile "${recipe_dir}/equivalence.py"

printed="$(cd "${recipe_dir}" && HF_TOKEN='must-not-appear' PRINT_ONLY=1 ./start.sh)"
[[ "${printed}" == *"--speculative-algorithm DFLASH"* ]]
[[ "${printed}" == *"--dtype bfloat16"* ]]
[[ "${printed}" == *"-e HF_TOKEN"* ]]
[[ "${printed}" != *"must-not-appear"* ]]

baseline="$(cd "${recipe_dir}" && MODE=baseline PRINT_ONLY=1 ./start.sh)"
[[ "${baseline}" != *"--speculative-algorithm"* ]]

invalid_status=0
(cd "${recipe_dir}" && MODE=invalid PRINT_ONLY=1 ./start.sh >/dev/null 2>&1) || invalid_status=$?
[[ "${invalid_status}" -ne 0 ]]

echo "RECIPE-TESTS-OK"
