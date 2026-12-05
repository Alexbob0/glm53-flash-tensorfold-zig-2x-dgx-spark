# Changelog

## 2026-12-05 — EAQ Dense v3 (Surgical 119× K8 / 197× K6, True BF16 Parity, `v1.3.8-eaq-v3`)

- **EAQ Dense v3 (6.26 GiB, 6.87 bpw avg, MIT, zero third-party dense quant weights)**: upgrades all **119 ungrouped residual-write, bottleneck, and output projections** (L0–2 dense MLPs, all 45 `o_proj`, all 42 `shared_experts.down_proj`, all 11 `q_a_proj` + 11 `kv_a_proj_with_mqa`, and `lm_head`) to **8 bpw (`K=8`, mean `proxy_err = 0.000008`, `lm_head = 0.000009` — 9.3× lower than v2)** while keeping all 197 `group5`-eligible projections at **6 bpw (`K=6`)** to preserve 100% of grouped decode. Calibrated sequentially on **100% real text** (327,680 tokens across code, wiki, C4, technical, and multilingual; zero synthetic random-token noise) through Mia's 4 bpw EXL3 routed experts. Reproducible script in `tools/quantize_dense_eaq_v3.py`.
- **Verified BF16 quality parity across every benchmark (same Mia 4bpw experts, 512K FP8 paged KV pool — 3,411 pages = 3× 524K streams + 10 GiB cache)**:
  - **HumanEval 860 samples (`N=5`, `T=0.7`, `c=4`)**: **`96.0%` HE / `100.0%` FR / `96.2%` all** vs TensorFold BF16 dense `TF-tfbf16` (`95.9% / 100.0% / 96.0%`) → **`+0.1 pts`** (95% CI `[-1.2, +1.5]`), sustained `96.6 tok/s` agg.
  - **MiaAI `nllpaired.py` (1,051 tokens / 12 domains)**: **`1.50665` vs `1.50609`** (`Δ = +0.00056 ± 0.00470`, 0.12 σ — statistically indistinguishable from BF16/Q8), **MAE `0.07150`** (-18.3% vs RTN Q6 `0.08749`, -9.0% vs v2 `0.07856`), **RMSE `0.15229`** (-15.1% vs v2), **max |Δ| `1.3939`** (-32.3% vs v2).
  - **MiaAI `quality.py`**: **`0.74507`** (beats MiaAI Q8 `0.75353`), **10/10** clean exact greedy answers.
  - **Speed**: decode **`101.0 / 50.1 / 65.1 tok/s`** (struct / prose EN / code FR), cold solo 64K prefill **`1,592 tok/s`** (`40.7 s`), `tool_probe.py` **PASS**.
- **Auto-detection & archived proofs**: `start.sh` auto-detects `dense-exl3-eaq-v3.safetensors` + `dense-exl3-lmhead-eaq-v3.safetensors` first (falling back cleanly to v2 / legacy / built-in `q6`); all raw EAQ Dense v3 JSONs archived under `docs/`.

## 2026-12-05 — EAQ Dense v2 (100% Mia-Base Sequential K8/K6 Calibration, `v1.3.8-eaq-v2`)

- **EAQ Dense v2 (5.57 GiB, MIT, zero third-party dense quant weights)**: all 316 dense projections + `lm_head` quantized directly from the BF16 tensors inside `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`, calibrated sequentially through Mia's 4 bpw EXL3 routed experts (327,680 tokens, layers 0–2 dense MLPs at **8 bpw**, KDA `q`/`k`/`v` quantized individually + `o_proj` + DSA + shared experts + `lm_head` at **6 bpw**, `mul1` + joint `su`/`sv` `refit_scales`). Reproducible script added in `tools/quantize_dense_eaq.py`.
- **Verified quality parity with BF16 dense (same Mia 4bpw checkpoint)**:
  - HumanEval greedy (`T=0`): **96.3%** (beats MiaAI HF card `95.7%`), 100% FR, 172/172 clean `stop`.
  - HumanEval 860 samples (`N=5`, `T=0.7`): **95.7% HE / 100.0% FR / 95.9% all** vs TensorFold BF16 dense `96.0%` (`Δ = -0.1 pts`, 95% CI `[-1.6, +1.4]`, sustained `100.2 tok/s` agg).
  - MiaAI `quality.py`: **`0.74214`** (beats MiaAI Q8 `0.75353`), **10/10** greedy exact.
  - MiaAI `nllpaired.py` (1,051 tokens): lowest token-level MAE vs BF16 (`0.07856`, beats RTN `denseq6` `0.08749`).
  - French `end_of_turn.py`: `1/48`, `P(end of turn) mean 0.87 / min 0.72` (beats BF16 `0.76` and FP8 `0.82`).
- **Auto-detection & archived proofs**: `start.sh` auto-detects `dense-exl3-eaq-k6k8.safetensors` + `dense-exl3-lmhead-eaq-k6.safetensors` from `HF_CACHE`; all raw EAQ Dense v2 JSONs archived under `docs/`.

## 2026-12-05 — Hugging Face Dense Pack Auto-Detection & Upstream PR Links (`v1.3.8-exl3-paged.1`)

- **Plug-and-play EXL3 K6 dense add-on**: published [`BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold`](https://huggingface.co/BobAIDigger/GLM-5.3-Flash-Dense-EXL3-K6-TensorFold) (5.45 GiB, 316 modules, MIT) on Hugging Face; `start.sh` now auto-detects it from `HF_CACHE` when `DENSE_MODE=auto` or `exl3-k6` (falling back to built-in `q6` if absent).
- **Zero-trust rebuild tool**: added [`tools/dense_exl3_pack.py`](tools/dense_exl3_pack.py) to rebuild the dense pack directly from `turboderp/GLM-5.3-Flash-exl3` via HTTP byte-range reads.
- **Archived HumanEval raw proofs**: added `docs/humaneval-zig-k6-paged512k.score.json` and `docs/humaneval-zig-k6-paged512k.meta.json` (860 samples) alongside `docs/nll-zig-k6-paged512k.json`.
- **Upstream PRs**: linked `ashhart/TensorFold` PRs `#6249`, `#6250`, and `#6251` in `README.md`.

## 2026-12-03 — Initial Public Release (`v1.3.8-exl3-paged`)

- **Engine base**: `ashhart/TensorFold` `v1.3.8` @ `0ca16774654ed7ca0635055cbad0f5f2466a40d8` compiled with Zig `0.17.0` for `sm_121` (GB10).
- **Calibrated EXL3 dense layers (`0001`, `0006`)**: `TF_GLM_DENSE_EXL3` loads 316 K5/K6 calibrated EXL3 dense projections in `strips` layout with fused Tensor Core `pfdense` prefill and grouped `tf_exl3_group5` decode (`gate+up`, `q+k+v`). Automatic fallback to built-in `q6` (`DENSE_MODE=auto`) when `EXL3_DENSE_PACK` is unset.
- **Prefill & attention pipeline (`0002`, `0003`, `0004`, `0005`, `0007`)**: SM121 pipelined 4-bit EXL3 prompt experts (`#4701`), skip native MTP prompt history under DFlash2 (`#4695`), 8-byte vectorized E4M3 latent loads + 2-tile prefetch (`#80`), head-batched Tensor Core `absorbQ`/`expandV` (`#83`), and fused sparse prompt-chunk attention without partials (`#81`, +106 tok/s @ 64K, -900 MiB VRAM).
- **FP8 E4M3 shared paged KV pool (`0008`)**: Ported to TensorFold `v1.3.8+` with fused sparse paged kernels (`chunks_{16,32}_fp8_paged_fused`), PDL enter (`#78`), `replyFor` capping, and logical token list fix (`0015` / `#68/#69`).
- **512K default + 1-flag 1M switch**:
  - `512K` (`CONTEXT=524288`, default): `3,388` pages (~1.73M tokens, `11.24 GiB`) + `10.0 GiB` prompt cache, boot `90.8 s`.
  - `1M` (`CONTEXT=1m`): `3,101` pages (~1.59M tokens, `10.29 GiB`) + `10.0 GiB` prompt cache, boot `115.6 s`.
- **Verified metrics @ 512K paged (`exl3-k6`)**: decode `104.6 / 54.7 / 67.1 tok/s`, solo 64K prefill `1,683 tok/s` (38.6 s), 458.7K cold prefill `1,576 tok/s` (298.1 s, 5/5 multi-depth needles PASS), 40K warm reuse `1.2–1.6 s` (99% hit), concurrent 100K max gap `1.52 s`, vision `5/5 PASS`, tool probe `PASS`, strict JSON schema `PASS`, French `end_of_turn` `1/48 (mean 0.85, min 0.65)`, zero KV page leaks.
- **Quality proofs**: paired 12-domain NLL (`1,051` tokens) `1.50505` vs MiaAI BF16/Q8 `1.50609` (`ΔNLL = -0.00104 ± 0.00563`, `ΔPPL = -0.10%`); MiaAI `quality.py` `0.75513` + `10/10` greedy; HumanEval 164 + 8 FR (`860` samples @ `T=0.7`, `c=4`) `95.7%` vs BF16 dense `96.5%` (`IC95 [-1.9, +0.1]`, `100.0%` FR, `859/860` clean `stop`, `101.5 tok/s` agg); 4-stream shared-prefix `37K` isolation `4/4 PASS` (0 leaks, 0 loops).
