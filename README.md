<h1 align="center">GLM-5.3-Flash EXL3 on 2x DGX Spark with TensorFold (Zig v1.3.8+)</h1>

<p align="center">
  Native Zig/CUDA TensorFold 1.3.8+ recipe for 2x NVIDIA DGX Spark (GB10, <code>sm_121</code>, TP=2 over ConnectX-7 RoCE),<br/>
  with <strong>calibrated EXL3 dense layers</strong>, <strong>FP8 shared paged KV pool (512K default / 1-flag 1M switch)</strong>, and <strong>fused sparse DSA attention</strong>.
</p>

**Engine: TensorFold 1.3.8** (`tensorfold-native --version`), upstream commit [`0ca16774`](https://github.com/ashhart/TensorFold/commit/0ca16774654ed7ca0635055cbad0f5f2466a40d8) plus 8 engine patches (`patches/engine/`).

This recipe serves **GLM-5.3-Flash** from its 4 bpw EXL3 checkpoint on **two NVIDIA DGX Sparks** (GB10, 128 GB / 121 GiB usable unified memory each) at tensor parallel 2 over ConnectX-7 RoCEv2. It combines:

- **TensorFold v1.3.8+ native Zig/CUDA** (`sm_121`) with RoCE all-gather, `TF_GLM_REQUEST_STARTS=1` exact message-boundary prompt cache, `TF_GLM_L2PF=1`, and persistent checkpoint digest caching (~91 s restarts).
- **Calibrated EXL3 dense projections (`TF_GLM_DENSE_EXL3`, EAQ Dense v3)**: loads 316 sequentially calibrated **119× K8 / 197× K6** EXL3 dense weights (`strips` layout, grouped 4/5/6-bit `tf_exl3_group5` decode, and fused Tensor Core `pfdense` prefill) from [`BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold`](https://huggingface.co/BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold) (6.26 GiB, 6.87 bpw avg pure add-on quantized directly from Mia's `4bpw-TensorFold` BF16 dense tensors on 100% real text — zero third-party dense quant weights) — or falls back cleanly to built-in `q6`/`q8`/`bf16` when not cached. TensorFold's **byte-exact** runtime execution and speculative verification remain intact.
- **FP8 E4M3 shared paged KV pool (`TF_KV_PAGES=on`)** with **fused sparse prompt-chunk attention (`chunks_{16,32}_fp8_paged_fused`)**, vectorized 8-byte `uint2` loads + 2-tile prefetch, and zero padding (`6.80 KiB/token`, `3.40 MiB` per 512-token page).
- **1-flag 512K ↔ 1M context switch**: defaults to **512K** (`~1.73M` shared KV tokens + `10 GiB` prompt cache), switches to **1M** (`~1.59M` shared KV tokens + `10 GiB` prompt cache) with `CONTEXT=1m ./start.sh restart`.

```sh
cp scripts/local.sh.example scripts/local.sh   # set WORKER=user@10.0.0.2 and network/paths
./start.sh                                     # build once, sync worker (~163 MB delta), launch both ranks @ 512K
CONTEXT=1m ./start.sh restart                  # 1-flag switch to 1M context (1,048,576 tokens)
CONTEXT=512k ./start.sh restart                # switch back to 512K default
./stop.sh                                      # stop both ranks
DRY_RUN=1 ./start.sh                           # print both ranks' exact docker run commands
```

---

## Performance (2x DGX Spark GB10, TP=2 over ConnectX-7)

Measured on 2x ASUS Ascent GX10 (DGX Spark, GB10 `sm_121`, 121 GiB usable unified memory each, ConnectX-7 200 GbE RoCEv2, CUDA 13.3 / NCCL 2.30.7), `PARALLEL=4`, `KV=fp8`, `KV_PAGES=1`, `PROMPT_CACHE_GIB=10`, `MEMORY_RESERVE_GIB=6.5`, `DENSE_MODE=exl3-k6`, DFlash2 4-bit drafter (`DRAFT_CONFIDENCE=0.7`), `PIN_ECORES=1` (`0-4,10-14`), thinking off (`EFFORT_LINE=thinking`):

### Headline Comparison

| Metric | **EAQ Dense v3 — 512K FP8 Paged (`119× K8 / 197× K6`)** | EAQ Dense v2 (`9× K8 / 307× K6`) | Built-in `q6` (pre-#81) | MiaAI `1104` late-Nov TF 1.3.0 (`q8`, [#72](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/issues/72)) | Legacy Python v0.6.0 (`v19s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode — structured (median of 3)** | **101.0 tok/s** | 104.5 tok/s | 103.5 tok/s | ~89.7 tok/s | 105.6 tok/s |
| **Decode — prose EN (median of 3)** | **50.1 tok/s** | 52.4 tok/s | 53.5 tok/s | ~34.5–39.5 tok/s | 54.8 tok/s |
| **Decode — code FR (median of 3)** | **65.1 tok/s** | 66.4 tok/s | 71.0 tok/s | ~62.0 tok/s | 73.6 tok/s |
| **Sustained c=4 decode (860 HumanEval samples, TTFT incl.)** | **96.6 tok/s agg** | 100.2 tok/s agg | — | 101.9–102.3 tok/s (256-tok probe) | — |
| **Cold solo prefill 64K** | **1,592 tok/s** (40.7 s) | 1,670 tok/s (38.8 s) | 1,545 tok/s | 1,333–1,396 tok/s *(76K)* | 1,707 tok/s (38.0 s) |
| **Cold solo prefill 458.7K (469,674 tok)** | **1,576 tok/s** *(K6 baseline)* | 1,576 tok/s | — | ~1,341 tok/s *(304K)* | — |
| **Multi-turn 40K cache reuse** | **21.0 s cold / 1.2–1.6 s warm** (99% hit) | 21.0 s / 1.2–1.6 s | — | 0.72–0.81 s *(2,048-tok grid)* | 1.4–2.0 s warm |
| **Concurrent 100K prefill + live decode max gap** | **1.52 s** *(4.4x smoother)* | 1.52 s | — | — | 6.75 s (1,231 tok/s) |
| **Vision (image + follow-up + tool)** | **5.8 / 0.2 / 5.0 / 1.5 s** (5/5 PASS) | 5.8 / 0.2 / 5.0 / 1.5 s | — | — | 7.4 / 0.4 / 5.1 / 1.4 s |
| **Tool probe & French `end_of_turn`** | **PASS**, 2/48 (**mean 0.86**) | PASS, 1/48 (0.87 / 0.72) | PASS, 0/48 (0.89 / 0.62) | *(BF16: 1/48, 0.76; FP8: 1/48, 0.82)* | PASS, 0/48 (0.90 / 0.60) |
| **Random seed (`T=1.0`, no seed)** | **3/3 distinct** | 3/3 distinct | — | — | 3/3 distinct |
| **Warm restart time (cached digest)** | **90.8–124 s** | 90.8–122 s | — | — | — |

> [!NOTE]
> Decode uses the official TTFT-excluded median-of-3 protocol (`structured` count, `prose` hashmap EN, `code` FR). Cold prefill uses fresh non-cached prompts (`cached_tokens = 0`). Zero KV page leaks verified after every request (`kv pool idle: promised 0, free == total`).

### Quality Verification (EAQ Dense v3 `119× K8 / 197× K6` + FP8 Paged KV Pool)

All quality gates were measured directly against the live **512K FP8 paged (`EAQ Dense v3`)** server (100% Mia `4bpw-TensorFold` base, 100% real-text calibration, zero third-party dense quant weights; raw JSONs archived in `docs/`):

#### 1. Paired Per-Token NLL, MAE & RMSE vs MiaAI BF16 / Q8 / Q6 Baselines

Scored with MiaAI's [`nllpaired.py`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/main/docs/nllpaired.py) over the exact same **1,051 tokens across 12 domains** (raw measurements in [docs/nll-zig-eaq-v3.json](docs/nll-zig-eaq-v3.json) and [docs/nll-zig-eaq-v2.json](docs/nll-zig-eaq-v2.json)):

| Configuration vs MiaAI `baser7` (BF16/Q8) | Mean NLL | Paired ΔNLL ± SE | **Token MAE** | **Token RMSE** | **Max \|ΔNLL\|** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MiaAI BF16 / Q8** (`nll-baser7.json` / `nll-q8base.json`) | `1.50609` | `0.00000` | `0.00000` | `0.00000` | `0.0000` |
| **MiaAI Q6 RTN** (`nll-denseq6.json`) | `1.50565` | `-0.00043 ± 0.00550` | `0.08749` | `0.17812` | `1.8320` |
| **EAQ Dense v2 (`9× K8 / 307× K6`)** | `1.50926` | `+0.00317 ± 0.00553` | `0.07856` | `0.17935` | `2.0582` |
| **EAQ Dense v3 (`119× K8 / 197× K6`)** | **`1.50665`** | **`+0.00056 ± 0.00470`** *(0.12 σ)* | **`0.07150`** *(-18.3% vs Q6)* | **`0.15229`** *(-15.1% vs v2)* | **`1.3939`** *(-32.3% vs v2)* |

On MiaAI's 4-passage + 10-question greedy gate (`quality.py`, raw JSON in [docs/q-zig-eaq-v3.json](docs/q-zig-eaq-v3.json)):
- **MiaAI Q8 reference**: `NLL = 0.75353`, 10/10 greedy correct.
- **MiaAI Q4 RTN** *(rejected on quality)*: `NLL = 0.80052` (`+0.04699`), 9/10 *(failed Q7: `yrasssecen`)*.
- **EAQ Dense v3 (`119× K8 / 197× K6` + FP8 paged)**: **`NLL = 0.74507`** *(beats Q8)*, **10/10 greedy exact** *(clean stop on all 10)*.

#### 2. Execution-Verified Code Benchmarks (HumanEval 164 + 8 French Tasks)

Unit tests executed in an isolated `--network none` container, thinking off, `c=4` (raw per-sample scores in [docs/humaneval-zig-eaq-v3.score.json](docs/humaneval-zig-eaq-v3.score.json) and [docs/humaneval-zig-eaq-v3-greedy.score.json](docs/humaneval-zig-eaq-v3-greedy.score.json)):

| Suite | Samples | **EAQ Dense v3 (`119× K8 / 197× K6`)** | Reference (same Mia 4bpw experts) | Δ (95% bootstrap CI) |
| --- | ---: | ---: | ---: | --- |
| **HumanEval (`N=5`, `T=0.7`)** | **820** | **96.0%** | `95.9%` *(TensorFold BF16 dense `TF-tfbf16`)* | **`+0.1 pts`** `[-1.2, +1.5]` (**BF16 parity**) |
| **French coding (`N=5`, `T=0.7`)** | **40** | **100.0%** | `100.0%` *(TensorFold BF16 dense)* | **`+0.0 pts`** `[+0.0, +0.0]` |
| **Combined 172 tasks (`N=5`)** | **860** | **96.2%** *(857/860 `stop`, `96.6 tok/s` agg)* | `96.0%` *(TensorFold BF16 dense)* | **`+0.1 pts`** `[-1.2, +1.4]` |
| **HumanEval Greedy (`T=0`)** | 164 | **95.1%** *(100% FR, 95.3% all, 172/172 `stop`)* | `95.7%` *(MiaAI HF card)* | *(single-sample variance)* |

#### 3. Long-Context, Concurrency & Structured Output Stress Tests

- **458.7K-token 5-needle multi-depth recall (10% / 30% / 50% / 70% / 90%)**: `469,674` prompt tokens across **918 FP8 KV pages** at **`1,576 tok/s`** cold prefill (`298.1 s`) → **5/5 exact codes in order**, clean `finish=stop` (53 tokens), `kv pool idle: promised 0, free 3388 == total 3388`.
- **4-stream concurrent shared-prefix isolation & anti-loop (`#68/#69` stress)**: 4 parallel sessions colliding on a warmed `37,138`-token prefix with distinct per-session secrets across 2 turns → **4/4 PASS**, **0 cross-session leaks**, **0 repetition loops**, turn 2 in `0.9–1.1 s` (`99.9%` cache hit).
- **Strict `xgrammar` JSON Schema**: **PASS** (`0.75 s`, `finish=stop`).

### 512K vs 1M Context Capacity (FP8 Paged KV Pool)

Every 512-token page is **3.40 MiB** (`6.80 KiB/token`, **0.0% padding**), dynamically leased per request and returned to the shared pool as soon as a stream finishes:

| Preset | Switch | Max context per request | Shared FP8 KV pool | Prompt cache | Boot time |
| --- | --- | ---: | --- | ---: | ---: |
| **512K (default)** | `CONTEXT=512k` | `524,288` tokens | **3,388 pages = ~1.73M tokens** (`11.24 GiB` — holds 3 full 512K streams concurrently) | **10.0 GiB** | **90.8 s** |
| **1M** | `CONTEXT=1m` | `1,048,576` tokens | **3,101 pages = ~1.59M tokens** (`10.29 GiB` — 1M stream + concurrent agent sessions) | **10.0 GiB** | **115.6 s** |

1M smoke test verified: dense + 14.5K sparse cold (8.88 s) + warm reuse (**0.60 s**, `14,336` cached = 98.4% hit), exact needle recall, `kv pool idle: promised 0, free 3101 == total 3101`.

---

## Patch Stack (`patches/engine/`) & Upstream PRs

All 8 patches apply cleanly in order to `ashhart/TensorFold` @ `0ca16774654ed7ca0635055cbad0f5f2466a40d8`. The new capabilities have been submitted upstream to `ashhart/TensorFold` as three independent PRs:

- **PR [#6249](https://github.com/ashhart/TensorFold/pull/6249)** — opt-in calibrated EXL3 dense projections (`TF_GLM_DENSE_EXL3`, `pfdense` prefill + `group5` decode) (`0001`, `0006`)
- **PR [#6250](https://github.com/ashhart/TensorFold/pull/6250)** — FP8 E4M3 KV cache on shared KV pages (`TF_KV_PAGES=on`) (`0008`)
- **PR [#6251](https://github.com/ashhart/TensorFold/pull/6251)** — vectorized E4M3 key loads, opt-in Tensor Core `absorb-MMA`, and fused sparse prompt chunks (`0004`, `0005`, `0007`)

| Patch | What it does | Origin / Reference |
| --- | --- | --- |
| `0001` | `TF_GLM_DENSE_EXL3`: calibrated EXL3 K5/K6 dense projections (`strips` `[N/128, K/16, 8, W]` layout + fused Tensor Core `pfdense` prefill via `dsv41_pfdense_k{8,10,12,16}`) | Original (Alexbob0) |
| `0002` | SM121 pipelined 4-bit EXL3 prompt expert tiles (`exl3_prompt_gb10.cuh`) | Upstream TensorFold PR [#4701](https://github.com/ashhart/TensorFold/pull/4701) |
| `0003` | Skip unused native MTP prompt history when DFlash2 drafter is active | Upstream TensorFold PR [#4695](https://github.com/ashhart/TensorFold/pull/4695) |
| `0004` | Vectorize E4M3 latent key loads to 8-byte `uint2` with 2-tile prefetch (`common/mla.cuh`) | Adapted from MiaAI `1104` PR [#80](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/80) |
| `0005` | `TF_GLM_ABSORB_MMA`: head-batched 128x128 BF16 Tensor Core GEMMs for prompt `absorbQ`/`expandV` | Adapted from MiaAI `1104` PR [#83](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/83) |
| `0006` | Grouped 4/5/6-bit EXL3 decode (`gate+up`, `q+k+v`) via `tf_exl3_group5` | Original (Alexbob0) |
| `0007` | Fused sparse prompt-chunk attention (`chunks_fused`) without partial buffers (-900 MiB VRAM, +106 tok/s @ 64K) | Adapted from MiaAI `1104` PR [#81](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/pull/81) |
| `0008` | **FP8 E4M3 shared paged KV pool (`TF_KV_PAGES=on`)** integrated with `fetch8`, `chunks_{16,32}_fp8_paged_fused`, PDL enter (`#78`), `replyFor` capping, and logical sparse token lists (`0015` fix for `#68/#69`) | Adapted from MiaAI `1104` (`0004`/`0005`/`0006`/`0008`/`0015`) + fused sparse extension |

---

## Requirements

- **Two NVIDIA DGX Sparks (GB10, 128 GB unified memory)** directly connected via ConnectX-7 (IPv4 on a shared `/30` or `/24` subnet, e.g. `10.0.0.1` ↔ `10.0.0.2`).
- Passwordless key-based SSH from rank 0 to `WORKER`; Docker with NVIDIA Container Toolkit + BuildKit on both Sparks; `rdma-core` / `/dev/infiniband`.
- Base image `nvcr.io/nvidia/pytorch:26.07-py3` (or `nvidia/cuda:13.3.1-{devel,runtime}-ubuntu24.04` — see [docker/README.md](docker/README.md)).
- Cached weights on **both** Sparks (identical paths under `HF_CACHE`):
  - **Model**: [`Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold) (~164 GiB)
  - **Drafter**: [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) *(CC BY-NC-ND 4.0 — research/evaluation; for commercial use set `DRAFTER=mtp` or `DRAFTER=none`)*
  - **Optional calibrated EXL3 dense add-on (`DENSE_MODE=exl3-k6`, EAQ Dense v3, 6.26 GiB, 6.87 bpw avg)**: [`BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold`](https://huggingface.co/BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold) (`hf download BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold` on both Sparks — auto-detected by `DENSE_MODE=auto`), or reproduce it directly from `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` with [`tools/quantize_dense_eaq_v3.py`](tools/quantize_dense_eaq_v3.py). If not cached and `EXL3_DENSE_PACK` is unset, `DENSE_MODE=auto` automatically falls back to TensorFold's built-in `q6` (`TF_GLM_DENSE_BITS=6`, `TF_GLM_HEAD_BITS=6`).

---

## Key Settings (`scripts/config.sh` / `scripts/local.sh`)

| Variable | Default | Description |
| --- | --- | --- |
| `WORKER` | *(required)* | SSH target for rank 1 (e.g. `user@10.0.0.2`). |
| `MASTER_IP` | `10.0.0.1` | Rank 0 ConnectX-7 IPv4 address (`NCCL_COMM_ID`). |
| `CONTEXT` | `524288` (`512k`) | Context window per request. Accepts `256k`, `384k`, `512k`, `1m`, `1024k`, or any token count up to `1048576`. |
| `KV` / `KV_PAGES` | `fp8` / `1` | Shared FP8 E4M3 paged KV pool (`TF_KV_PAGES=on`). Set `KV_PAGES=0` for fixed windows per stream. |
| `PARALLEL` | `4` | Max concurrent streams sharing the KV pool. |
| `PROMPT_CACHE_GIB` | `10` | Device memory reserved for kept prompt states (with `TF_GLM_REQUEST_STARTS=1`). |
| `MEMORY_RESERVE_GIB` | `6.5` | Unified-memory headroom left for the OS on each Spark. |
| `DENSE_MODE` | `auto` | `auto` (`exl3-k6` if `DENSE_PACK_REPO` is cached or `EXL3_DENSE_PACK` is set, else `q6`), `exl3-k6`, `q6`, `q8`, or `bf16`. |
| `DRAFTER` | `dflash2` | `dflash2` (4-bit block drafter), `mtp` (checkpoint native MTP head), or `none`. |
| `DRAFT_CONFIDENCE` | `0.7` | Cumulative DFlash2 draft cutoff (`TF_GLM_DRAFT_CONFIDENCE`). |
| `PIN_ECORES` | `1` | Pins host process to GB10 Cortex-A725 E-cores (`0-4,10-14`), reducing decode jitter. |
| `EFFORT_LINE` | `thinking` | Omits `Reasoning Effort: Max` from the system prompt when `enable_thinking=False` (fixes early/late turn cuts). |
| `THINKING` / `VISION` | `0` / `1` | Serves with `--no-thinking` and `--vision` (max 50 images) by default. |

---

## Operational Notes

- **Multi-host rank secret (`TF_RANK_SECRET_FILE`)**: Mandatory in TensorFold >= 1.3.7. `start.sh` generates a `0600` key in `$STATE_DIR/rank.key` and syncs it to `WORKER` automatically.
- **Fast restarts (~91 s)**: Mounting `$STATE_DIR/cache:/root/.cache/tensorfold` preserves TensorFold's checkpoint digest cache (`0.0 GiB read in 0.1 s` on restart).
- **Do not enable `KV_SHARD=1`**: Intentionally excluded from this stack (known concurrency stability issues upstream).
- **License & Notices**: Apache-2.0 for this recipe ([LICENSE](LICENSE)); third-party licenses and attributions are documented in [NOTICE.md](NOTICE.md) and [CREDITS.md](CREDITS.md).
