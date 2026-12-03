#!/usr/bin/env bash
# Sync the built /opt/tensorfold payload (~163 MB) from rank 0 to WORKER over ConnectX-7,
# assemble an identical runtime image on WORKER, and verify bit-identical binary SHA-256.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$DIR/config.sh"

if [[ -z "$WORKER" ]]; then
  echo "[sync-worker] ERROR: WORKER is not set. Configure scripts/local.sh or export WORKER=user@10.0.0.2" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d /tmp/tf-zig-sync.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[sync-worker] Extracting /opt/tensorfold from $IMAGE on rank 0..."
CID="$(docker create "$IMAGE")"
docker cp "$CID:/opt/tensorfold" "$TMP_DIR/tensorfold"
docker rm "$CID" >/dev/null

tar -C "$TMP_DIR" -cf "$TMP_DIR/opt-tensorfold.tar" tensorfold
ls -lh "$TMP_DIR/opt-tensorfold.tar"

cat > "$TMP_DIR/Dockerfile.worker" <<EOF
FROM ${BASE_IMAGE}
COPY opt-tensorfold.tar /tmp/opt-tensorfold.tar
RUN mkdir -p /opt && tar -C /opt -xf /tmp/opt-tensorfold.tar && rm -f /tmp/opt-tensorfold.tar \
 && ln -sf /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native \
 && ln -sf /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold \
 && tensorfold-native --version
WORKDIR /workspace
CMD ["tensorfold-native", "--help"]
EOF

echo "[sync-worker] Copying payload to $WORKER..."
REMOTE_TMP="/tmp/tf-zig-sync-$$"
ssh "$WORKER" "mkdir -p '$REMOTE_TMP'"
scp -q "$TMP_DIR/opt-tensorfold.tar" "$TMP_DIR/Dockerfile.worker" "$WORKER:$REMOTE_TMP/"

echo "[sync-worker] Assembling $IMAGE on $WORKER..."
ssh "$WORKER" "DOCKER_BUILDKIT=1 docker build -q -f '$REMOTE_TMP/Dockerfile.worker' -t '$IMAGE' '$REMOTE_TMP' && rm -rf '$REMOTE_TMP'"

echo "[sync-worker] Verifying identical binary SHA-256 on rank 0 and $WORKER..."
SHA_LOCAL="$(docker run --rm --entrypoint sha256sum "$IMAGE" /opt/tensorfold/native/bin/tensorfold-native | awk '{print $1}')"
SHA_REMOTE="$(ssh "$WORKER" "docker run --rm --entrypoint sha256sum '$IMAGE' /opt/tensorfold/native/bin/tensorfold-native" | awk '{print $1}')"
echo "  rank 0: $SHA_LOCAL"
echo "  rank 1: $SHA_REMOTE"
if [[ "$SHA_LOCAL" != "$SHA_REMOTE" ]]; then
  echo "[sync-worker] ERROR: binary SHA-256 mismatch between ranks!" >&2
  exit 1
fi
echo "[sync-worker] OK: $IMAGE is bit-for-bit identical on both Sparks."
