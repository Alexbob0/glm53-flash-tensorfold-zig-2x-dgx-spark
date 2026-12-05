# NOTICE

GLM-5.3-Flash EXL3 on 2x DGX Spark with TensorFold (Zig v1.3.8+)
Copyright 2026 Alexbob0. Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).

This recipe builds on third-party work that keeps its own license. If you redistribute it or a modified version, keep this
notice and the notices below, and state what you changed (Apache-2.0, section 4). People and projects are credited in
[CREDITS.md](CREDITS.md).

## What is in this repository, and what is not

This repository holds a recipe: scripts, a Dockerfile, a chat template, documentation, and engine patches. It does not
contain TensorFold source, model weights, or compiled binaries. The LICENSE above does not cover third-party work fetched
at build or start time, nor does it alter their terms.

## TensorFold

https://github.com/ashhart/TensorFold, by Ash Hart and the TensorFold contributors.

`patches/engine/*.patch` modify TensorFold's source at commit `0ca16774654ed7ca0635055cbad0f5f2466a40d8` and contain context
from it. The Docker build fetches that commit, applies the patches, and copies TensorFold's `LICENSE`, `NOTICE`,
`THIRD_PARTY_NOTICES.md`, and `LICENSES/` into the image.

TensorFold's NOTICE reads:

    TensorFold
    Copyright 2026 TensorFold contributors
    https://github.com/ashhart/TensorFold

    TensorFold is licensed under the Apache License, Version 2.0 (LICENSE) from 0.6.0.
    Releases up to 0.5.0 were MIT-licensed, and code written before 0.6.0 keeps its
    MIT notice in LICENSES/MIT.txt. Third-party code and its licenses are listed in
    THIRD_PARTY_NOTICES.md.

## MiaAI-Lab — GLM-5.3-Flash-DGX-Sparks-1104

https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104, Copyright 2026 Mia's AI Lab (MiaAI-Lab), Apache License 2.0.

**Changes:** Patches `0004`, `0005`, `0007`, and `0008` port and adapt ideas and implementations from MiaAI-Lab's recipe
(`0004`/`0005`/`0006`/`0008`/`0015` and PRs `#78`, `#80`, `#81`, `#83`) onto TensorFold v1.3.8+ (`0ca16774`), extending
the FP8 paged KV cache to support fused sparse prompt-chunk attention (`chunks_{16,32}_fp8_paged_fused`) alongside vectorized
`fetch8` loads. `docker/Dockerfile` and the recipe layout follow the conventions of that repository.

## GLM-5.3-Flash chat template

`templates/glm-5.3-flash-vision.jinja` is adapted from Z.ai's GLM-5.3-Flash `chat_template.jinja` (MIT License) via
MiaAI-Lab's vision media branch adaptation.

    MIT License

    Copyright (c) 2026 Z.AI Co., Ltd

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## ExLlamaV3

The EXL3 dense loader reads the EXL3 quantization format of ExLlamaV3 (https://github.com/turboderp-org/exllamav3), MIT License,
Copyright (c) 2025 Turboderp. No ExLlamaV3 source code is included here.

## Downloaded at build or first start, under their own terms

| Component | License | Note |
| --- | --- | --- |
| GLM-5.3-Flash EXL3 checkpoint (`Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`) | Apache-2.0 (quant) / MIT (Z.ai base) | Not in this repository |
| Optional EXL3 dense add-on (`BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold`, EAQ Dense v3 — 6.26 GiB, 6.87 bpw avg, quantized directly from `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` BF16 dense tensors on 100% real text — zero third-party dense quant weights) | MIT | Not in this repository; reproducible via `tools/quantize_dense_eaq_v3.py` |
| **DFlash2 drafter weights (`incoai/GLM-5.3-Flash-DFlash2`)** | **CC BY-NC-ND 4.0** | **Research/evaluation only; commercial use requires a license from Inco AI. Not redistributed here** |
| xgrammar v0.2.8 | Apache-2.0 | Built into image |
| libjpeg-turbo 3.1.4.1 | BSD-style / zlib | Built into image |
| libwebp 1.6.0 | BSD-3-Clause | Built into image |
| Zig 0.17.0 | MIT | Build toolchain |
| NVIDIA NGC PyTorch / CUDA images | NVIDIA Deep Learning Container License | Base image |
