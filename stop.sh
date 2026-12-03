#!/usr/bin/env bash
# Stop GLM-5.3-Flash TensorFold Zig containers cleanly on both Sparks.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=scripts/config.sh
source "$ROOT_DIR/scripts/config.sh"

echo "[stop] Stopping $CONTAINER_NAME on rank 0 and ${WORKER:-<no worker>}..."
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  docker rm -f "$CONTAINER_NAME" >/dev/null
  echo "[stop] Stopped on rank 0"
fi
if [[ -n "$WORKER" ]]; then
  ssh -o ConnectTimeout=5 "$WORKER" "if docker ps -a --format '{{.Names}}' | grep -qx '$CONTAINER_NAME'; then docker rm -f '$CONTAINER_NAME' >/dev/null && echo '[stop] Stopped on rank 1'; fi" \
    || echo "[stop] Warning: could not reach $WORKER"
fi
