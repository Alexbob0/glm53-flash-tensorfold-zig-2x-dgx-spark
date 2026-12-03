#!/usr/bin/env bash
# Build the TensorFold Zig sm_121 image from upstream + patches/engine/*.patch and sync to WORKER.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$DIR/config.sh"

PHASH="$(patches_hash)"
echo "[build] Image=$IMAGE TF_REF=${TF_REF:0:12} SM=$SM ZIG_JOBS=$ZIG_JOBS PATCHES_HASH=$PHASH"

DOCKER_BUILDKIT=1 docker build \
  -f "$ROOT_DIR/docker/Dockerfile" \
  --build-arg BASE_DEVEL="$BASE_IMAGE" \
  --build-arg BASE_RUNTIME="$BASE_IMAGE" \
  --build-arg TF_REPO="$TF_REPO" \
  --build-arg TF_REF="$TF_REF" \
  --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg SM="$SM" \
  --build-arg ZIG_CPU="$ZIG_CPU" \
  --build-arg ZIG_JOBS="$ZIG_JOBS" \
  --build-arg PATCHES_HASH="$PHASH" \
  -t "$IMAGE" \
  "$ROOT_DIR"

if [[ "$SKIP_SYNC" != 1 && -n "$WORKER" ]]; then
  "$DIR/sync-worker.sh"
fi
