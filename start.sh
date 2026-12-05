#!/usr/bin/env bash
# Launch GLM-5.3-Flash EXL3 on 2x DGX Spark (TensorFold Zig v1.3.8+, TP=2 over ConnectX-7).
#
# Usage:
#   ./start.sh                    # default: 512K context + FP8 paged KV pool + 10 GiB prompt cache
#   ./start.sh restart            # stop both ranks first, then start
#   CONTEXT=1m ./start.sh restart # 1-flag switch to 1M context (1,048,576 tokens)
#   CONTEXT=512k ./start.sh restart
#   DENSE_MODE=exl3-k6 ./start.sh restart   # calibrated K5/K6 EXL3 dense pack (requires EXL3_DENSE_PACK)
#   DENSE_MODE=q6 ./start.sh restart        # built-in 6-bit dense + lm_head (glm_mm6)
#   DENSE_MODE=q8 ./start.sh restart        # built-in 8-bit dense + lm_head (glm_mm8)
#   DRY_RUN=1 ./start.sh                    # print the launch plan without starting containers
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=scripts/config.sh
source "$ROOT_DIR/scripts/config.sh"

if [[ -z "$WORKER" ]]; then
  echo "[start] ERROR: WORKER is not set. Copy scripts/local.sh.example to scripts/local.sh and set WORKER=user@10.0.0.2" >&2
  exit 1
fi

if [[ "${1:-}" == "restart" && "$DRY_RUN" != 1 ]]; then
  "$ROOT_DIR/stop.sh"
fi

# Resolve model & drafter paths inside /root/.cache/huggingface
if [[ -z "$MODEL_PATH" ]]; then
  if ! MODEL_PATH="$(resolve_hf_snapshot "$MODEL_REPO")"; then
    echo "[start] ERROR: Could not find cached snapshot for $MODEL_REPO in $HF_CACHE." >&2
    echo "[start] Download it first (e.g. hf download $MODEL_REPO) or set MODEL_PATH in scripts/local.sh." >&2
    exit 1
  fi
fi

if [[ "$DRAFTER" == "dflash2" && -z "$DRAFTER_PATH" ]]; then
  if ! DRAFTER_PATH="$(resolve_hf_snapshot "$DRAFTER_REPO")"; then
    echo "[start] ERROR: Could not find cached snapshot for $DRAFTER_REPO in $HF_CACHE." >&2
    echo "[start] Download it first (e.g. hf download $DRAFTER_REPO), or set DRAFTER=mtp or DRAFTER=none." >&2
    exit 1
  fi
fi

# Auto-resolve calibrated EXL3 K8/K6 dense pack from HF cache when EXL3_DENSE_PACK is unset
if [[ -z "$EXL3_DENSE_PACK" && ( "$DENSE_MODE" == "auto" || "$DENSE_MODE" == "exl3-k6" ) ]]; then
  if _dp="$(resolve_hf_snapshot "$DENSE_PACK_REPO")"; then
    _dp_host="${HF_CACHE}${_dp#/root/.cache/huggingface}"
    if [[ -f "$_dp_host/dense-exl3-eaq-v3.safetensors" && -f "$_dp_host/dense-exl3-lmhead-eaq-v3.safetensors" ]]; then
      EXL3_DENSE_PACK="${_dp}/dense-exl3-eaq-v3.safetensors:${_dp}/dense-exl3-lmhead-eaq-v3.safetensors"
    elif [[ -f "$_dp_host/dense-exl3-eaq-k6k8.safetensors" && -f "$_dp_host/dense-exl3-lmhead-eaq-k6.safetensors" ]]; then
      EXL3_DENSE_PACK="${_dp}/dense-exl3-eaq-k6k8.safetensors:${_dp}/dense-exl3-lmhead-eaq-k6.safetensors"
    elif [[ -f "$_dp_host/dense-exl3-4.05bpw.safetensors" && -f "$_dp_host/dense-exl3-lmhead.safetensors" ]]; then
      EXL3_DENSE_PACK="${_dp}/dense-exl3-4.05bpw.safetensors:${_dp}/dense-exl3-lmhead.safetensors"
    fi
  fi
fi

# Resolve DENSE_MODE=auto
if [[ "$DENSE_MODE" == "auto" ]]; then
  if [[ -n "$EXL3_DENSE_PACK" ]]; then
    DENSE_MODE="exl3-k6"
  else
    DENSE_MODE="q6"
  fi
fi

# Build & sync image if missing or REBUILD=1
if [[ "$DRY_RUN" != 1 ]]; then
  if [[ "$REBUILD" == 1 ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    "$ROOT_DIR/scripts/build.sh"
  elif [[ "$SKIP_SYNC" != 1 ]]; then
    SHA_LOCAL="$(docker run --rm --entrypoint sha256sum "$IMAGE" /opt/tensorfold/native/bin/tensorfold-native | awk '{print $1}')"
    SHA_REMOTE="$(ssh "$WORKER" "docker run --rm --entrypoint sha256sum '$IMAGE' /opt/tensorfold/native/bin/tensorfold-native 2>/dev/null" | awk '{print $1}' || true)"
    if [[ "$SHA_LOCAL" != "$SHA_REMOTE" ]]; then
      echo "[start] Worker image missing or differs; syncing..."
      "$ROOT_DIR/scripts/sync-worker.sh"
    fi
  fi
fi

# Generate & sync 0600 rank secret key (mandatory for multi-host TP in TensorFold >= 1.3.7)
TEMPLATE_SRC="$ROOT_DIR/templates/glm-5.3-flash-vision.jinja"
TEMPLATE_OUT="$STATE_DIR/chat_template.jinja"
KEY_FILE="$STATE_DIR/rank.key"

if [[ "$DRY_RUN" != 1 ]]; then
  mkdir -p "$STATE_DIR/cache"
  if [[ ! -f "$KEY_FILE" ]]; then
    head -c 64 /dev/urandom | base64 -w 0 > "$KEY_FILE"
  fi
  chmod 600 "$KEY_FILE"

  # Render chat template: EFFORT_LINE=thinking omits "Reasoning Effort: Max" when enable_thinking=False
  python3 - "$TEMPLATE_SRC" "$TEMPLATE_OUT" "$EFFORT_LINE" <<'PY'
import sys
src_path, out_path, mode = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path, encoding="utf-8").read()
if mode == "thinking":
    base = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}"
    line = "{%- set effective_reasoning_effort = (reasoning_effort if reasoning_effort in ['low', 'high'] else 'max') if (reasoning_effort is defined and reasoning_effort is not none) else none -%}"
    assert src.count(base) == 1, f"expected 1 effort line in {src_path}, found {src.count(base)}"
    src = src.replace(base, line)
elif mode != "always":
    raise SystemExit(f"Unknown EFFORT_LINE={mode!r} (expected thinking|always)")
open(out_path, "w", encoding="utf-8").write(src)
PY

  ssh "$WORKER" "mkdir -p '$STATE_DIR/cache'"
  scp -q "$KEY_FILE" "$TEMPLATE_OUT" "$WORKER:$STATE_DIR/"
  ssh "$WORKER" "chmod 600 '$KEY_FILE'"
fi

# Environment flags passed identically to both ranks
ENV_ARGS=(
  -e HF_HOME=/root/.cache/huggingface
  -e XDG_CACHE_HOME=/state/cache
  -e HF_HUB_OFFLINE=1
  -e TENSORFOLD_NO_UPDATE_CHECK=1
  -e TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB"
  -e TF_GLM_HOST_CACHE_GIB=0
  -e NCCL_COMM_ID="${MASTER_IP}:${NCCL_PORT}"
  -e NCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"
  -e NCCL_IB_HCA="$NCCL_IB_HCA"
  -e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"
  -e NCCL_MIN_NCHANNELS=4
  -e NCCL_MAX_NCHANNELS=4
  -e TF_ROCE_HCA="$TF_ROCE_HCA"
  -e TF_ROCE_MAX_KB="$ROCE_MAX_KB"
  -e TF_RANK_SECRET_FILE=/state/rank.key
  -e TF_GLM_CHUNK_SOLO="$CHUNK_SOLO"
  -e TF_GLM_L2PF="$L2PF"
  -e TF_GLM_DRAFT_CONFIDENCE="$DRAFT_CONFIDENCE"
  -e TF_GLM_COPIES=1
  -e TF_GLM_PROMPT_TAIL=1
)

if [[ "$REQUEST_STARTS" == 1 ]]; then
  ENV_ARGS+=(-e TF_GLM_REQUEST_STARTS=1)
fi

case "${KV_PAGES,,}" in
  1|on|all) ENV_ARGS+=(-e TF_KV_PAGES=on) ;;
  0|off)    ENV_ARGS+=(-e TF_KV_PAGES=off) ;;
  auto)     ENV_ARGS+=(-e TF_KV_PAGES=auto) ;;
  *)
    echo "[start] ERROR: Unknown KV_PAGES=$KV_PAGES (expected 1|on|0|off|auto)" >&2
    exit 2
    ;;
esac

case "$DENSE_MODE" in
  exl3-k6)
    if [[ -z "$EXL3_DENSE_PACK" ]]; then
      echo "[start] ERROR: DENSE_MODE=exl3-k6 requires $DENSE_PACK_REPO in $HF_CACHE (hf download $DENSE_PACK_REPO) or EXL3_DENSE_PACK to be set." >&2
      exit 2
    fi
    ENV_ARGS+=(-e TF_GLM_DENSE_EXL3="$EXL3_DENSE_PACK" -e TF_GLM_DENSE_BITS=16 -e TF_GLM_HEAD_BITS=16)
    ;;
  q6)
    ENV_ARGS+=(-e TF_GLM_DENSE_BITS=6 -e TF_GLM_HEAD_BITS=6)
    ;;
  q8)
    ENV_ARGS+=(-e TF_GLM_DENSE_BITS=8 -e TF_GLM_HEAD_BITS=8)
    ;;
  bf16)
    ENV_ARGS+=(-e TF_GLM_DENSE_BITS=16 -e TF_GLM_HEAD_BITS=16)
    ;;
  *)
    echo "[start] ERROR: Unknown DENSE_MODE=$DENSE_MODE (expected auto|exl3-k6|q6|q8|bf16)" >&2
    exit 2
    ;;
esac

if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  ENV_ARGS+=(-e TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY")
fi

if [[ -n "$EXTRA_ENV" ]]; then
  for kv in $EXTRA_ENV; do
    ENV_ARGS+=(-e "$kv")
  done
fi

CPUSET_ARGS=()
if [[ "$PIN_ECORES" == 1 ]]; then
  CPUSET_ARGS=(--cpuset-cpus="$ECORE_CPUS")
fi

SERVE_CMD=(
  tensorfold-native serve "$MODEL_PATH"
  --name "$SERVE_NAME"
  --alias "$SERVE_ALIAS"
  --host 0.0.0.0
  --port "$PORT"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --kv-cache "$KV"
  --chat-template /state/chat_template.jinja
  --prompt-cache-gib "$PROMPT_CACHE_GIB"
  --no-update-check
)

if [[ "$THINKING" == 0 ]]; then
  SERVE_CMD+=(--no-thinking)
fi

if [[ "$VISION" == 1 ]]; then
  SERVE_CMD+=(--vision --vision-max-images "$VISION_MAX_IMAGES" --vision-video-tokens "$VISION_VIDEO_TOKENS")
fi

case "$DRAFTER" in
  dflash2) SERVE_CMD+=(--drafter "$DRAFTER_PATH" --drafter-bits 4) ;;
  mtp)     ;;
  none)    SERVE_CMD+=(--no-drafts) ;;
  *)
    echo "[start] ERROR: Unknown DRAFTER=$DRAFTER (expected dflash2|mtp|none)" >&2
    exit 2
    ;;
esac

if [[ -n "$SERVE_EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  SERVE_CMD+=($SERVE_EXTRA_ARGS)
fi

DOCKER_COMMON=(
  docker run -d --name "$CONTAINER_NAME"
  --gpus all
  --network host
  --ipc host
  --shm-size 16g
  --ulimit memlock=-1:-1
  --cap-add IPC_LOCK
  --device /dev/infiniband
  --security-opt label=disable
  -v "$HF_CACHE:/root/.cache/huggingface"
  -v "$STATE_DIR:/state"
  -v "$STATE_DIR/cache:/root/.cache/tensorfold"
  "${CPUSET_ARGS[@]}"
  "${ENV_ARGS[@]}"
)

echo "[start] Image=$IMAGE Mode=$DENSE_MODE Context=$CONTEXT Parallel=$PARALLEL KvPages=$KV_PAGES PromptCache=${PROMPT_CACHE_GIB}GiB Drafter=$DRAFTER"

if [[ "$DRY_RUN" == 1 ]]; then
  echo "--- Rank 1 ($WORKER) ---"
  printf '%q ' "${DOCKER_COMMON[@]}" "$IMAGE" "${SERVE_CMD[@]}" --tp 2 --rank 1
  echo ""
  echo "--- Rank 0 (local) ---"
  printf '%q ' "${DOCKER_COMMON[@]}" "$IMAGE" "${SERVE_CMD[@]}" --tp 2 --rank 0
  echo ""
  exit 0
fi

echo "[start] Starting rank 1 on $WORKER..."
REMOTE_CMD="$(printf '%q ' "${DOCKER_COMMON[@]}" "$IMAGE" "${SERVE_CMD[@]}" --tp 2 --rank 1)"
ssh "$WORKER" "$REMOTE_CMD" >/dev/null

echo "[start] Starting rank 0 locally (port $PORT)..."
"${DOCKER_COMMON[@]}" "$IMAGE" "${SERVE_CMD[@]}" --tp 2 --rank 0 >/dev/null

echo "[start] Waiting for http://127.0.0.1:${PORT}/health ..."
for i in $(seq 1 150); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "[start] ERROR: Rank 0 exited! Tail of logs:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  if curl -sf --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[start] READY after $((i * 2))s!"
    curl -s "http://127.0.0.1:${PORT}/health" | head -c 400
    echo ""
    if [[ "$SMOKE_TEST" == 1 ]]; then
      echo "[start] Running greedy smoke test..."
      curl -sf --max-time 30 "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${SERVE_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word OK.\"}],\"max_tokens\":8,\"temperature\":0}" \
        | python3 -c 'import sys,json; r=json.load(sys.stdin); print("[start] Smoke OK:", repr(r["choices"][0]["message"]["content"]))'
    fi
    exit 0
  fi
  sleep 2
done

echo "[start] ERROR: Timed out waiting for /health. Tail of rank 0 logs:" >&2
docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
exit 1
