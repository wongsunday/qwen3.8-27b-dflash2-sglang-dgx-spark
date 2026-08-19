#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/config.sh"

command -v docker >/dev/null || { echo "docker is not on PATH"; exit 1; }

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker stop "${CONTAINER_NAME}"
  echo "Stopped ${CONTAINER_NAME}; the container remains available for docker logs."
else
  echo "${CONTAINER_NAME} is not running"
fi

rm -f "${PID_FILE}"
