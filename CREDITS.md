# Credits

This recipe by [Alexbob0](https://github.com/Alexbob0) builds directly on the work of the TensorFold, Mia's AI Lab, Z.ai, ExLlamaV3, and Inco AI communities. Required notices are in [NOTICE.md](NOTICE.md).

## Core Engine

- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors: native Zig/CUDA inference server, SM121 EXL3 kernels, RoCE all-gather (`zig/src/cuda/roce.zig`), unified-memory budgeting, and speculative decoding. This recipe pins commit [`0ca16774`](https://github.com/ashhart/TensorFold/commit/0ca16774654ed7ca0635055cbad0f5f2466a40d8).

## Upstream PRs & Community Patches

| Patch | Source | Description |
| --- | --- | --- |
| `0001`, `0006` | [Alexbob0](https://github.com/Alexbob0) | `TF_GLM_DENSE_EXL3` calibrated K5/K6 dense loader (`strips` layout, fused `pfdense` Tensor Core prefill, grouped `tf_exl3_group5` decode) |
| `0002` | TensorFold PR [#4701](https://github.com/ashhart/TensorFold/pull/4701) | SM121 pipelined 4-bit EXL3 prompt expert tiles (`exl3_prompt_gb10.cuh`) |
| `0003` | TensorFold PR [#4695](https://github.com/ashhart/TensorFold/pull/4695) | Skip unused native MTP prompt history when DFlash2 is active |
| `0004` | MiaAI `1104` PR [#80](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/80) | Vectorized 8-byte E4M3 latent key loads + 2-tile prefetch |
| `0005` | MiaAI `1104` PR [#83](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/83) | `TF_GLM_ABSORB_MMA` head-batched Tensor Core GEMMs for prompt `absorbQ`/`expandV` |
| `0007` | MiaAI `1104` PR [#81](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/81) | Fused sparse prompt-chunk attention (`chunks_fused`) without partial buffers |
| `0008` | MiaAI `1104` (`0004`/`0005`/`0006`/`0008`/`0015`, PR `#78`) + Alexbob0 | FP8 E4M3 shared paged KV pool ported to TF 1.3.8+ with `chunks_{16,32}_fp8_paged_fused` |

## Recipe Lineage & Models

- **[Mia's AI Lab — GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104)**: recipe structure, vision chat template (`templates/glm-5.3-flash-vision.jinja`), ConnectX-7 dual-RDMA-device + GID-index-3 findings, E-core pinning (`#75`), and the FP8 paged KV design.
- **[Z.ai](https://huggingface.co/zai-org/GLM-5.3-Flash)**: GLM-5.3-Flash base model and chat template (MIT).
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp: EXL3 quantization format (MIT).
- **[Inco AI](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)**: DFlash2 speculative drafter weights (CC BY-NC-ND 4.0).
