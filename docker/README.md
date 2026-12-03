# Docker Build

Build from the **repository root** (so `patches/engine/*.patch` is in the build context):

```sh
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
  --build-arg ZIG_JOBS=8 \
  -t tensorfold-glm53-spark:v1.3.8-exl3 .
```

Or use the helper script, which also computes `PATCHES_HASH` and syncs the built `/opt/tensorfold` delta (~163 MB) to your worker Spark over ConnectX-7:

```sh
./scripts/build.sh
```

## Build Arguments

| Arg | Default | Description |
| --- | --- | --- |
| `BASE_DEVEL` | `nvcr.io/nvidia/pytorch:26.07-py3` | Build stage base image (CUDA 13.3, cuBLASLt 13.6, NCCL 2.30.7, RDMA/ibverbs on aarch64). |
| `BASE_RUNTIME` | `nvcr.io/nvidia/pytorch:26.07-py3` | Runtime stage base image. Keeping the same base yields a ~165 MB delta layer for fast worker sync. |
| `TF_REPO` | `https://github.com/ashhart/TensorFold.git` | Upstream TensorFold repository. |
| `TF_REF` | `0ca16774654ed7ca0635055cbad0f5f2466a40d8` | Pinned TensorFold v1.3.8+ commit. |
| `ZIG_VERSION` | `0.17.0` | Pinned Zig toolchain version. |
| `SM` | `121` | Target CUDA architecture (`121` = NVIDIA GB10 / DGX Spark). |
| `ZIG_CPU` | `native` | CPU target (`native` on a DGX Spark; `baseline` for cross-host portability). |
| `ZIG_JOBS` | `8` | Parallel compile jobs (use `2` if building while an LLM is still loaded in unified memory). |
| `PATCHES_HASH` | `dev` | Short SHA-256 fingerprint of `patches/engine/*.patch` stored as Docker label `tf.patches`. |

## Smaller Runtime Image Variant

If you prefer a minimal CUDA runtime image instead of `nvcr.io/nvidia/pytorch:26.07-py3`:

```sh
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
  --build-arg BASE_DEVEL=nvidia/cuda:13.3.1-devel-ubuntu24.04 \
  --build-arg BASE_RUNTIME=nvidia/cuda:13.3.1-runtime-ubuntu24.04 \
  --build-arg ZIG_JOBS=8 \
  -t tensorfold-glm53-spark:v1.3.8-exl3 .
```

Make sure the runtime base carries `libnccl.so.2 >= 2.30.0` (TensorFold requires NCCL 2.30+).
