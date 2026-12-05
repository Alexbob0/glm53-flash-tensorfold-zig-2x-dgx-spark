#!/usr/bin/env bash
# Shared configuration & defaults for GLM-5.3-Flash EXL3 on 2x DGX Spark (TensorFold Zig v1.3.8+).
# Copy scripts/local.sh.example -> scripts/local.sh for host-specific overrides.
# Any variable exported in the environment takes precedence over scripts/local.sh.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Snapshot exported env vars before sourcing scripts/local.sh so CLI overrides always win.
_ENV_OVERRIDE_VARS=(
  WORKER MASTER_IP PORT NCCL_PORT NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX TF_ROCE_HCA
  BASE_IMAGE IMAGE CONTAINER_NAME HF_CACHE STATE_DIR MODEL_PATH DRAFTER_PATH DRAFTER
  MODEL_REPO DRAFTER_REPO DENSE_PACK_REPO
  CONTEXT PARALLEL MAX_TOKENS KV KV_PAGES PROMPT_CACHE_GIB MEMORY_RESERVE_GIB
  DENSE_MODE EXL3_DENSE_PACK REQUEST_STARTS CHUNK_SOLO L2PF DRAFT_CONFIDENCE
  ROCE_MAX_KB PIN_ECORES ECORE_CPUS EFFORT_LINE THINKING VISION VISION_MAX_IMAGES
  VISION_VIDEO_TOKENS SERVE_NAME SERVE_ALIAS EXTRA_ENV SERVE_EXTRA_ARGS
  ZIG_JOBS SM ZIG_CPU DRY_RUN REBUILD SKIP_SYNC SMOKE_TEST
)
declare -A _SAVED_ENV=()
for _v in "${_ENV_OVERRIDE_VARS[@]}"; do
  if [[ -v "$_v" ]]; then
    _SAVED_ENV["$_v"]="${!_v}"
  fi
done

if [[ -f "$ROOT_DIR/scripts/local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/scripts/local.sh"
fi

for _v in "${!_SAVED_ENV[@]}"; do
  printf -v "$_v" '%s' "${_SAVED_ENV[$_v]}"
done
unset _ENV_OVERRIDE_VARS _SAVED_ENV _v

# --- Pinned upstream engine & toolchain ------------------------------------------------------------------------------
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-0ca16774654ed7ca0635055cbad0f5f2466a40d8}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
SM="${SM:-121}"
ZIG_CPU="${ZIG_CPU:-native}"
ZIG_JOBS="${ZIG_JOBS:-8}"

# --- Cluster & network -----------------------------------------------------------------------------------------------
WORKER="${WORKER:-}"                             # e.g. user@10.0.0.2 (set in scripts/local.sh or env)
MASTER_IP="${MASTER_IP:-10.0.0.1}"               # rank 0 ConnectX-7 IPv4 address
PORT="${PORT:-8888}"
NCCL_PORT="${NCCL_PORT:-29583}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,roceP2p1s0f0}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
TF_ROCE_HCA="${TF_ROCE_HCA:-$NCCL_IB_HCA}"
ROCE_MAX_KB="${ROCE_MAX_KB:-4096}"

# --- Docker & storage ------------------------------------------------------------------------------------------------
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
IMAGE="${IMAGE:-tensorfold-glm53-spark:v1.3.8-exl3}"
CONTAINER_NAME="${CONTAINER_NAME:-glm53-flash-tf-zig}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
STATE_DIR="${STATE_DIR:-$HOME/.cache/tensorfold-glm53-zig}"

# --- Model & drafter weights -----------------------------------------------------------------------------------------
# Hugging Face repo IDs (resolved inside /root/.cache/huggingface) or container-visible paths under /root/.cache/huggingface
MODEL_REPO="${MODEL_REPO:-Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold}"
MODEL_PATH="${MODEL_PATH:-}"                     # optional explicit path inside container (auto-resolved from HF_CACHE if empty)
DRAFTER="${DRAFTER:-dflash2}"                    # dflash2 | mtp | none
DRAFTER_REPO="${DRAFTER_REPO:-incoai/GLM-5.3-Flash-DFlash2}"
DRAFTER_PATH="${DRAFTER_PATH:-}"                 # optional explicit path inside container (auto-resolved from HF_CACHE if empty)

# --- Serving defaults (512K paged FP8 KV; 1-flag switch: CONTEXT=1m) -------------------------------------------------
SERVE_NAME="${SERVE_NAME:-GLM-5.3-Flash-EXL3}"
SERVE_ALIAS="${SERVE_ALIAS:-dgx-spark}"
CONTEXT="${CONTEXT:-524288}"                     # 512K default; pass CONTEXT=1m (or 1048576) for 1M context
case "${CONTEXT,,}" in
  256k) CONTEXT=262144 ;;
  384k) CONTEXT=393216 ;;
  512k) CONTEXT=524288 ;;
  1m|1024k) CONTEXT=1048576 ;;
esac
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
KV="${KV:-fp8}"                                  # fp8 | bf16
KV_PAGES="${KV_PAGES:-1}"                        # 1|on (shared FP8 paged KV pool) | 0|off | auto
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-10}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-6.5}"

# Dense projections:
#   auto    -> uses exl3-k6 if EXL3_DENSE_PACK is set or DENSE_PACK_REPO is cached, otherwise q6 (built-in glm_mm6)
#   exl3-k6 -> calibrated EXL3 K5/K6 dense pack via TF_GLM_DENSE_EXL3 (auto-resolved from DENSE_PACK_REPO or EXL3_DENSE_PACK)
#   q6      -> built-in 6-bit dense + lm_head (TF_GLM_DENSE_BITS=6 TF_GLM_HEAD_BITS=6)
#   q8      -> built-in 8-bit dense + lm_head (TF_GLM_DENSE_BITS=8 TF_GLM_HEAD_BITS=8)
#   bf16    -> unquantized BF16 dense layers
DENSE_MODE="${DENSE_MODE:-auto}"
DENSE_PACK_REPO="${DENSE_PACK_REPO:-BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold}"
EXL3_DENSE_PACK="${EXL3_DENSE_PACK:-}"           # optional explicit colon-separated container paths to EXL3 dense safetensors

# Engine tuning
REQUEST_STARTS="${REQUEST_STARTS:-1}"
CHUNK_SOLO="${CHUNK_SOLO:-4096}"
L2PF="${L2PF:-1}"
DRAFT_CONFIDENCE="${DRAFT_CONFIDENCE:-0.7}"
PIN_ECORES="${PIN_ECORES:-1}"                    # pin host process to GB10 Cortex-A725 E-cores (lower decode jitter)
ECORE_CPUS="${ECORE_CPUS:-0-4,10-14}"
EFFORT_LINE="${EFFORT_LINE:-thinking}"           # thinking (omit "Reasoning Effort: Max" when thinking=off) | always
THINKING="${THINKING:-0}"                        # 0 (--no-thinking default) | 1
VISION="${VISION:-1}"                            # 1 (--vision) | 0
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
VISION_VIDEO_TOKENS="${VISION_VIDEO_TOKENS:-64}"
EXTRA_ENV="${EXTRA_ENV:-}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"

DRY_RUN="${DRY_RUN:-0}"
REBUILD="${REBUILD:-0}"
SKIP_SYNC="${SKIP_SYNC:-0}"
SMOKE_TEST="${SMOKE_TEST:-1}"

patches_hash() {
  local files=()
  shopt -s nullglob
  files=("$ROOT_DIR"/patches/engine/*.patch)
  shopt -u nullglob
  if [[ ${#files[@]} -eq 0 ]]; then
    echo "none"
  else
    sha256sum "${files[@]}" | sha256sum | awk '{print substr($1,1,12)}'
  fi
}

resolve_hf_snapshot() {
  local repo="$1"
  local hub_dir="$HF_CACHE/hub/models--${repo//\//--}"
  if [[ -f "$hub_dir/refs/main" ]]; then
    local rev
    rev="$(tr -d '[:space:]' < "$hub_dir/refs/main")"
    if [[ -d "$hub_dir/snapshots/$rev" ]]; then
      echo "/root/.cache/huggingface/hub/models--${repo//\//--}/snapshots/$rev"
      return 0
    fi
  fi
  local first
  first="$(find "$hub_dir/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1 || true)"
  if [[ -n "$first" ]]; then
    echo "/root/.cache/huggingface/hub/models--${repo//\//--}/snapshots/$(basename "$first")"
    return 0
  fi
  return 1
}
