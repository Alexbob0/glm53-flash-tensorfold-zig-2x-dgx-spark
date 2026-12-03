# TensorFold native (Zig) CUDA server for GLM-5.3-Flash EXL3 on 2x NVIDIA DGX Spark (GB10, sm_121, aarch64).
#
# Fetches upstream ashhart/TensorFold at a pinned commit, applies patches/engine/*.patch in filename order,
# and builds tensorfold-native + xgrammar + pinned image codecs (libjpeg-turbo 3.1.4.1, libwebp 1.6.0).
#
# Build context: repository root (this file is docker/Dockerfile).
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
#     --build-arg TF_REF=0ca16774654ed7ca0635055cbad0f5f2466a40d8 \
#     --build-arg SM=121 --build-arg ZIG_JOBS=8 \
#     -t tensorfold-glm53-spark:v1.3.8-exl3 .
#
# Default base is nvcr.io/nvidia/pytorch:26.07-py3 (includes CUDA 13.3, NCCL 2.30.7, cuBLASLt 13.6, RDMA/ibverbs
# on aarch64). You may also override BASE_DEVEL / BASE_RUNTIME to nvidia/cuda:13.3.1-{devel,runtime}-ubuntu24.04
# (pass NCCL_WHEEL if the CUDA runtime image carries NCCL < 2.30.0).

ARG BASE_DEVEL=nvcr.io/nvidia/pytorch:26.07-py3
ARG BASE_RUNTIME=nvcr.io/nvidia/pytorch:26.07-py3

# ---------------------------------------------------------------------------------------------------------------------
# Toolchain: CUDA devel + Zig 0.17.0 (pinned SHA-256)
FROM ${BASE_DEVEL} AS toolchain
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_ARCH=aarch64
ARG ZIG_URL=https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN if ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then \
      apt-get update \
      && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils cmake nasm libibverbs-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz "${ZIG_URL}" \
 && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -sf /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = "${ZIG_VERSION}"

# ---------------------------------------------------------------------------------------------------------------------
# Pinned image codecs for --vision (TensorFold checks exact versions: libjpeg-turbo 3.1.4.1, libwebp 1.6.0).
FROM toolchain AS codecs
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
WORKDIR /build
RUN curl -fsSL --retry 3 -o jpeg.tar.gz \
      "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" \
 && echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c - \
 && mkdir jpeg && tar -xzf jpeg.tar.gz -C jpeg --strip-components=1 \
 && cmake -S jpeg -B jpeg/out -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/codecs -DCMAKE_INSTALL_LIBDIR=lib \
      -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DWITH_JAVA=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF \
 && cmake --build jpeg/out -j"$(nproc)" --target turbojpeg \
 && install -D -m 0755 "$(readlink -f jpeg/out/libturbojpeg.so.0)" /codecs/lib/libturbojpeg.so.0 \
 && install -D -m 0644 jpeg/LICENSE.md /codecs/LICENSES/libjpeg-turbo-LICENSE.md
RUN curl -fsSL --retry 3 -o webp.tar.gz \
      "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" \
 && echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c - \
 && mkdir webp && tar -xzf webp.tar.gz -C webp --strip-components=1 \
 && cmake -S webp -B webp/out -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
      -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF \
 && cmake --build webp/out -j"$(nproc)" --target webpdecoder \
 && install -D -m 0755 "$(readlink -f webp/out/libwebpdecoder.so.3)" /codecs/lib/libwebpdecoder.so.3 \
 && install -D -m 0644 webp/COPYING /codecs/LICENSES/libwebp-COPYING

# ---------------------------------------------------------------------------------------------------------------------
# Pinned xgrammar for structured outputs / tool-call grammars
FROM toolchain AS xgrammar
ARG XGRAMMAR_REPO=https://github.com/mlc-ai/xgrammar.git
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules "${XGRAMMAR_REPO}" /src/xgrammar \
 && test "$(git -C /src/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}"

# ---------------------------------------------------------------------------------------------------------------------
# Engine build: fetch upstream TensorFold at TF_REF, apply patches/engine/*.patch, compile for SM
FROM xgrammar AS build
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=0ca16774654ed7ca0635055cbad0f5f2466a40d8
WORKDIR /src/tensorfold
RUN git init -q . \
 && git remote add origin "${TF_REPO}" \
 && git fetch -q --depth 1 origin "${TF_REF}" \
 && git checkout -q --detach FETCH_HEAD \
 && commit="$(git rev-parse HEAD)" \
 && if [[ "${TF_REF}" =~ ^[0-9a-f]{40}$ ]] && [[ "${commit}" != "${TF_REF}" ]]; then \
      echo "fetched ${commit}, expected ${TF_REF}" >&2; exit 1; fi \
 && echo "TensorFold ${TF_REPO} -> ${commit}"

COPY patches/engine/ /opt/tf-patches/engine/
RUN shopt -s nullglob \
 && patches=(/opt/tf-patches/engine/*.patch) \
 && for p in "${patches[@]}"; do \
      echo "apply ${p##*/}"; git apply --check "${p}" && git apply "${p}" || exit 1; \
    done \
 && echo "${#patches[@]} engine patch(es) applied" \
 && git status --short

ARG ZIG_VERSION=0.17.0
ARG SM=121
ARG ZIG_CPU=native
ARG ZIG_JOBS=8
ARG STRIP=false
ARG PREFIX=/opt/tensorfold
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    test "$(cat .zig-version)" = "${ZIG_VERSION}" \
      || { echo "TensorFold needs Zig $(cat .zig-version), ZIG_VERSION=${ZIG_VERSION}" >&2; exit 1; } \
 && start=${SECONDS} \
 && zig build grammar --prefix "${PREFIX}" --summary failures \
      -j"${ZIG_JOBS}" -Doptimize=fast -Dcpu="${ZIG_CPU}" -Dstrip="${STRIP}" \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dxgrammar=/src/xgrammar \
 && echo "zig build grammar: $((SECONDS - start)) s" \
 && start2=${SECONDS} \
 && zig build native --prefix "${PREFIX}" --summary failures \
      -j"${ZIG_JOBS}" -Doptimize=fast -Dcpu="${ZIG_CPU}" -Dstrip="${STRIP}" \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dxgrammar=/src/xgrammar \
 && echo "zig build native: $((SECONDS - start2)) s" \
 && "${PREFIX}/native/bin/tensorfold-native" --version

COPY --from=codecs /codecs/lib/ ${PREFIX}/native/lib/
COPY --from=codecs /codecs/LICENSES/ ${PREFIX}/LICENSES/
RUN shopt -s nullglob \
 && mkdir -p "${PREFIX}/LICENSES/tensorfold" \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES "${PREFIX}/LICENSES/tensorfold/" 2>/dev/null || true \
 && cp /src/xgrammar/LICENSE "${PREFIX}/LICENSES/xgrammar-Apache-2.0.txt" \
 && cp /src/xgrammar/NOTICE "${PREFIX}/LICENSES/xgrammar-NOTICE.txt" \
 && patches=(/opt/tf-patches/engine/*.patch) \
 && { echo "tf_repo=${TF_REPO}"; echo "tf_ref=${TF_REF}"; echo "tf_commit=$(git rev-parse HEAD)"; \
      echo "tf_version=$("${PREFIX}/native/bin/tensorfold-native" --version)"; \
      echo "zig=${ZIG_VERSION} cpu=${ZIG_CPU} sm=${SM} optimize=fast strip=${STRIP}"; \
      echo "arch=$(uname -m)"; \
      echo "nvcc=$(nvcc --version | grep -o 'V[0-9][0-9.]*' | head -1)"; \
      echo "xgrammar=${XGRAMMAR_TAG} ${XGRAMMAR_COMMIT}"; \
      echo "patches=${#patches[@]}"; for p in "${patches[@]}"; do sha256sum "${p}"; done; \
    } > "${PREFIX}/BUILD-INFO" \
 && cat "${PREFIX}/BUILD-INFO"

# ---------------------------------------------------------------------------------------------------------------------
# Runtime image (~165 MB delta layer on top of BASE_RUNTIME)
FROM ${BASE_RUNTIME} AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
ARG PREFIX=/opt/tensorfold
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=0ca16774654ed7ca0635055cbad0f5f2466a40d8
ARG SM=121
ARG ZIG_VERSION=0.17.0
ARG PATCHES_HASH=dev
RUN if ! ldconfig -p | grep -q libibverbs.so.1; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core \
      && rm -rf /var/lib/apt/lists/*; \
    fi
COPY --from=build ${PREFIX}/ ${PREFIX}/
RUN ln -sf "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native \
 && ln -sf "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold \
 && tensorfold-native --version
LABEL tf.patches="${PATCHES_HASH}" \
      tf.engine="zig" \
      tf.ref="${TF_REF}" \
      tf.repo="${TF_REPO}" \
      tf.sm="${SM}" \
      tf.zig="${ZIG_VERSION}"
WORKDIR /workspace
CMD ["tensorfold-native", "--help"]
