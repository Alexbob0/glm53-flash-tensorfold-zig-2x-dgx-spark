#!/usr/bin/env python3
"""
EAQ Dense v2 — Sequential EXL3 dense-only quantizer for GLM-5.3-Flash on top of
Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold.

- Zero external weights from turboderp: all 316 BF16 dense projections + lm_head
  are read directly from Mia's checkpoint (which keeps them verbatim in BF16 from
  zai-org/GLM-5.3-Flash-BF16).
- Sequential layer-by-layer Hessian calibration runs through Mia's actual 4bpw EXL3
  routed experts (normal top-8 routing) so each dense layer's Hessian reflects real
  serving activations and propagates quantized dense outputs to layer i+1.
- KDA q_proj / k_proj / v_proj are quantized individually under their shared input
  Hessian (each gets its own optimal g_scale, suh, svh, and joint su/sv refit).
- Bit allocation (100% compatible with TensorFold PR #6249 pfdense + group5):
    * Layers 0-2 dense MLPs (gate/up/down, 9 modules):   8 bpw (mul1, refit_scales)
    * Layers 0-44 attention (KDA q/k/v/o, DSA q_a/q_b/kv_a/o, 180 modules): 6 bpw (mul1, refit_scales)
    * Layers 3-44 shared_experts (gate/up/down, 126 modules): 6 bpw (mul1, refit_scales)
    * lm_head (1 module):                                 6 bpw (mul1, refit_scales)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import OrderedDict

import torch
from safetensors.torch import load_file, save_file

from exllamav3 import Config, Model, Tokenizer
from exllamav3.conversion.calibration_data import get_default_calibration
from exllamav3.modules import Linear
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
from exllamav3.modules.quant import LinearFP16, LinearEXL3


TARGET_SUFFIXES = (
    ".self_attn.qkv_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".self_attn.q_a_proj",
    ".self_attn.q_b_proj",
    ".self_attn.kv_a_proj_with_mqa",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".mlp.shared_experts.gate_proj",
    ".mlp.shared_experts.up_proj",
    ".mlp.shared_experts.down_proj",
)

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def is_target_linear(key: str) -> bool:
    if key == "lm_head":
        return True
    if ".experts." in key:
        return False
    return key.endswith(TARGET_SUFFIXES)


def target_bits(key: str, dense_mlp_bits: int, attn_bits: int, shared_bits: int, head_bits: int) -> int:
    if key == "lm_head":
        return head_bits
    m = LAYER_RE.search(key)
    layer_idx = int(m.group(1)) if m else -1
    if layer_idx in (0, 1, 2) and ".mlp." in key and ".shared_experts." not in key:
        return dense_mlp_bits
    if ".shared_experts." in key:
        return shared_bits
    return attn_bits


def preserve_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: preserve_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(preserve_to_cpu(v) for v in obj)
    return obj


def build_calibration_rows(tokenizer: Tokenizer, num_rows: int, seq_len: int) -> list[torch.Tensor]:
    args = {"cal_rows": num_rows, "cal_cols": seq_len}
    rows = get_default_calibration(args, tokenizer)
    print(f"[cal] built {len(rows)} rows x {rows[0].shape[-1]} tokens = {len(rows) * rows[0].shape[-1]:,} tokens", flush=True)
    return rows


def iter_linears(module):
    if isinstance(module, Linear):
        yield module
    for sub in getattr(module, "modules", []):
        yield from iter_linears(sub)


def prepare_module_qmaps(module):
    """Enable Hessian capture ONLY on our target dense linears, disabling routed experts & non-target linears."""
    targets = []
    for lin in iter_linears(module):
        if is_target_linear(lin.key):
            # Give shared_experts its own qmap namespace so it never collides with routed experts
            if ".shared_experts." in lin.key:
                lin.qmap = "dense.shared.down" if lin.key.endswith(".down_proj") else "dense.shared.in"
            elif lin.key == "lm_head":
                lin.qmap = "dense.lm_head"
            else:
                # Keep distinct qmaps per input space (attn input, attn output, q_b, dense mlp input/down)
                if lin.key.endswith((".qkv_proj", ".q_proj", ".k_proj", ".v_proj", ".q_a_proj", ".kv_a_proj_with_mqa")):
                    lin.qmap = "dense.attn.in"
                elif lin.key.endswith(".q_b_proj"):
                    lin.qmap = "dense.attn.qb"
                elif lin.key.endswith(".o_proj"):
                    lin.qmap = "dense.attn.out"
                elif lin.key.endswith((".mlp.gate_proj", ".mlp.up_proj")):
                    lin.qmap = "dense.mlp.in"
                elif lin.key.endswith(".mlp.down_proj"):
                    lin.qmap = "dense.mlp.down"
            targets.append(lin)
        else:
            lin.qmap = None
    return targets


def quantize_split_qkv(
    lin: Linear,
    H_data: dict,
    K: int,
    seed_base: int,
    device: str,
    verbose: bool,
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """
    Quantize GatedDeltaNet's fused qkv_proj as 3 independent EXL3 projections
    (q_proj, k_proj, v_proj) sharing the exact same captured input Hessian H_data.
    Each gets its own optimal g_scale, suh, svh, and joint su/sv refit.
    Replaces lin.inner with a LinearFP16 holding the exact concatenated dequantized
    weight_q so layer i's state-advancement forward pass propagates the exact quantized error.
    """
    assert isinstance(lin.inner, LinearFP16), f"Expected LinearFP16 for {lin.key}, got {type(lin.inner)}"
    full_w = lin.inner.get_weight_tensor().float()  # shape [in_features, 3 * part_out]
    in_f, out_f = full_w.shape
    assert out_f % 3 == 0, f"{lin.key}: out_features {out_f} not divisible by 3"
    part = out_f // 3
    prefix = lin.key[:-len("qkv_proj")]

    saved = {}
    metrics = []
    wq_parts = []
    for j, suffix in enumerate(("q_proj", "k_proj", "v_proj")):
        sub_key = prefix + suffix
        w_part = full_w[:, j * part:(j + 1) * part].contiguous()
        qa = {
            "seed": seed_base + j,
            "K": K,
            "devices": [device],
            "device_ratios": None,
            "apply_out_scales": None,
            "mul1": True,
            "key": sub_key,
        }
        t0 = time.time()
        wq, perr, out_tensors = quantize_exl3(
            w_part,
            H_data,
            qa,
            return_weight_q=True,
            verbose=verbose,
        )
        dt = time.time() - t0
        wq_parts.append(wq.to(dtype=torch.half, device=device))
        for tname, tval in out_tensors.items():
            saved[f"{sub_key}.{tname}"] = tval.cpu().contiguous()
        metrics.append({
            "key": sub_key,
            "K": K,
            "proxy_err": float(perr),
            "g_scale": float(qa.get("g_scale", 0.0)),
            "seconds": round(dt, 2),
        })
        print(f"    quant {sub_key:58s} K={K} proxy_err={perr:.6f} g={qa.get('g_scale', 0):.5f} [{dt:.1f}s]", flush=True)
        del w_part, wq, out_tensors

    # Replace lin.inner with exact concatenated dequantized weights for forward propagation
    wq_cat = torch.cat(wq_parts, dim=1).contiguous()
    del wq_parts, full_w
    orig_bias = lin.inner.bias
    lin.inner.unload()
    lin.inner = LinearFP16(
        lin.in_features,
        lin.out_features,
        wq_cat,
        orig_bias,
        full_in_features=lin.in_features,
        full_out_features=lin.out_features,
        first_in_feature=0,
        first_out_feature=0,
        out_dtype=lin.out_dtype,
        key=lin.key,
    )
    return saved, metrics


def quantize_single_linear(
    lin: Linear,
    H_data: dict,
    K: int,
    seed: int,
    device: str,
    verbose: bool,
) -> tuple[dict[str, torch.Tensor], dict]:
    qa = {
        "seed": seed,
        "K": K,
        "devices": [device],
        "device_ratios": None,
        "apply_out_scales": None,
        "mul1": True,
        "key": lin.key,
    }
    t0 = time.time()
    perr = lin.convert_exl3(
        H_data,
        quant_args=qa,
        return_weight_q=False,
        verbose=verbose,
    )
    dt = time.time() - t0
    assert isinstance(lin.inner, LinearEXL3)
    raw = lin.get_tensors()
    saved = {k: v.cpu().contiguous() for k, v in raw.items()}
    metric = {
        "key": lin.key,
        "K": K,
        "proxy_err": float(perr),
        "g_scale": float(qa.get("g_scale", 0.0)),
        "seconds": round(dt, 2),
    }
    print(f"    quant {lin.key:58s} K={K} proxy_err={perr:.6f} g={qa.get('g_scale', 0):.5f} [{dt:.1f}s]", flush=True)
    return saved, metric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold snapshot")
    ap.add_argument("--work", required=True, help="Working directory for per-step checkpoints")
    ap.add_argument("--out-dense", required=True, help="Output safetensors path for 315 dense projections")
    ap.add_argument("--out-head", required=True, help="Output safetensors path for lm_head")
    ap.add_argument("--cal-rows", type=int, default=160)
    ap.add_argument("--cal-cols", type=int, default=2048)
    ap.add_argument("--dense-mlp-bits", type=int, default=8, help="Layers 0-2 dense MLP bits (default: 8)")
    ap.add_argument("--attn-bits", type=int, default=6, help="Layers 0-44 attention bits (default: 6)")
    ap.add_argument("--shared-bits", type=int, default=6, help="Layers 3-44 shared expert bits (default: 6)")
    ap.add_argument("--head-bits", type=int, default=6, help="lm_head bits (default: 6)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    os.makedirs(os.path.join(args.work, "steps"), exist_ok=True)

    t_start = time.time()
    print(f"[init] loading config from {args.model}", flush=True)
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)

    # IMPORTANT: run normal top-8 routing on Mia's already-EXL3 routed experts!
    model.calibration_all_experts = False

    state_file = os.path.join(args.work, "state.pt")
    if os.path.exists(state_file):
        print(f"[resume] loading saved state from {state_file}", flush=True)
        ckpt = torch.load(state_file, map_location="cpu", weights_only=False)
        next_step = ckpt["next_step"]
        state = ckpt["state"]
        original_input_ids = ckpt["original_input_ids"]
        quant_preserves = ckpt["quant_preserves"]
        all_metrics = ckpt["metrics"]
        print(f"[resume] continuing from module {next_step}/{len(model.modules)}", flush=True)
    else:
        state = build_calibration_rows(tokenizer, args.cal_rows, args.cal_cols)
        original_input_ids = [r.clone() for r in state]
        quant_preserves = [{} for _ in range(len(state))]
        all_metrics = []
        next_step = 0

    for step in range(next_step, len(model.modules)):
        module = model.modules[step]
        step_t0 = time.time()
        print(f"\n[step {step:02d}/{len(model.modules)-1:02d}] {module.key} ({type(module).__name__})", flush=True)

        targets = prepare_module_qmaps(module)
        module.load(torch.device(args.device))

        def get_preserve(si, params_):
            preserve = quant_preserves[si].get(step - 1, {})
            params_.update(preserve)
            params_["quant_preserve"] = dict(preserve)

        def put_preserve(si, params_):
            quant_preserves[si] = {
                step - 1: quant_preserves[si].get(step - 1, {}),
                step: preserve_to_cpu(params_["quant_preserve"]),
            }

        if not targets:
            # Non-quantized structural module (Embedding, ExpandStreams, HyperHead, final RMSNorm)
            for i in range(len(state)):
                params = {"attn_mode": "flash_attn_nc", "input_ids": original_input_ids[i]}
                get_preserve(i, params)
                rs = module.prepare_for_device(state[i], params)
                rs = module.forward(rs, params)
                state[i] = rs.cpu()
                put_preserve(i, params)
                del rs
            module.unload()
            torch.cuda.empty_cache()
            print(f"  forwarded {len(state)} rows [{time.time() - step_t0:.1f}s]", flush=True)
        else:
            # 1. Capture exact input Hessians for target dense projections while running Mia's 4bpw experts
            capture_H = {}
            t_cap = time.time()
            for i in range(len(state)):
                params = {
                    "attn_mode": "flash_attn_nc",
                    "capture": capture_H,
                    "activate_all_experts": False,
                    "capture_only": False,
                    "input_ids": original_input_ids[i],
                }
                get_preserve(i, params)
                rs = module.prepare_for_device(state[i], params)
                rs = module.forward(rs, params)
                put_preserve(i, params)
                del rs
            torch.cuda.synchronize()
            print(f"  captured Hessians ({len(capture_H)} qmaps, {len(state)} rows) in {time.time() - t_cap:.1f}s", flush=True)

            # 2. Quantize ONLY our target dense linears in this module
            step_tensors = {}
            step_metrics = []
            for ti, lin in enumerate(targets):
                K = target_bits(lin.key, args.dense_mlp_bits, args.attn_bits, args.shared_bits, args.head_bits)
                H_data = capture_H[lin.qmap]
                seed = step * 100 + ti * 10 + 1
                if lin.key.endswith(".qkv_proj"):
                    st, ms = quantize_split_qkv(lin, H_data, K, seed, args.device, args.verbose)
                    step_tensors.update(st)
                    step_metrics.extend(ms)
                else:
                    st, m = quantize_single_linear(lin, H_data, K, seed, args.device, args.verbose)
                    step_tensors.update(st)
                    step_metrics.append(m)

            capture_H.clear()
            torch.cuda.empty_cache()

            # Save step tensors immediately (resumable)
            step_file = os.path.join(args.work, "steps", f"step_{step:02d}.safetensors")
            save_file(step_tensors, step_file)
            all_metrics.extend(step_metrics)
            del step_tensors

            # 3. Advance hidden states through the newly quantized dense layers + Mia's 4bpw experts
            if step < len(model.modules) - 1:
                t_adv = time.time()
                for i in range(len(state)):
                    params = {"attn_mode": "flash_attn_nc", "input_ids": original_input_ids[i]}
                    get_preserve(i, params)
                    rs = module.prepare_for_device(state[i], params)
                    rs = module.forward(rs, params)
                    assert torch.isfinite(rs).all(), f"Non-finite state at step {step} row {i}"
                    state[i] = rs.cpu()
                    put_preserve(i, params)
                    del rs
                torch.cuda.synchronize()
                print(f"  advanced {len(state)} states in {time.time() - t_adv:.1f}s", flush=True)

            module.unload()
            config.stc.close()
            gc.collect()
            torch.cuda.empty_cache()

        # Persist resume checkpoint periodically (every 8 modules + final) to avoid 45x multi-GB disk writes
        if (step + 1) % 8 == 0 or step == len(model.modules) - 1:
            t_sv = time.time()
            tmp_state = state_file + ".tmp"
            torch.save({
                "next_step": step + 1,
                "state": state,
                "original_input_ids": original_input_ids,
                "quant_preserves": quant_preserves,
                "metrics": all_metrics,
            }, tmp_state)
            os.replace(tmp_state, state_file)
            print(f"  saved resume state.pt (next_step={step+1}) in {time.time() - t_sv:.1f}s", flush=True)

    # Assemble final safetensors packs
    print("\n[pack] assembling final safetensors files...", flush=True)
    dense_tensors = OrderedDict()
    head_tensors = OrderedDict()
    step_files = sorted(f for f in os.listdir(os.path.join(args.work, "steps")) if f.endswith(".safetensors"))
    for sf in step_files:
        d = load_file(os.path.join(args.work, "steps", sf))
        for k, v in d.items():
            if k.startswith("lm_head."):
                head_tensors[k] = v
            else:
                dense_tensors[k] = v

    n_dense_mods = sum(1 for k in dense_tensors if k.endswith(".trellis"))
    n_head_mods = sum(1 for k in head_tensors if k.endswith(".trellis"))
    print(f"[pack] dense modules={n_dense_mods} ({len(dense_tensors)} tensors), head modules={n_head_mods} ({len(head_tensors)} tensors)", flush=True)
    assert n_dense_mods == 315, f"Expected 315 dense modules, got {n_dense_mods}"
    assert n_head_mods == 1, f"Expected 1 lm_head module, got {n_head_mods}"

    meta = {
        "format": "pt",
        "source": "Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold@078455ff (BF16 dense/head from zai-org/GLM-5.3-Flash)",
        "method": f"eaq-dense-v2 sequential on Mia 4bpw experts (L0-2={args.dense_mlp_bits}bpw, attn={args.attn_bits}bpw, shared={args.shared_bits}bpw, head={args.head_bits}bpw, mul1+refit)",
        "cal_tokens": str(args.cal_rows * args.cal_cols),
    }
    save_file(dense_tensors, args.out_dense, metadata=meta)
    save_file(head_tensors, args.out_head, metadata=meta)

    metrics_path = os.path.join(args.work, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "config": vars(args),
            "total_seconds": round(time.time() - t_start, 1),
            "modules": all_metrics,
        }, f, indent=2)

    print(f"\n[DONE] total time: {(time.time() - t_start)/60:.1f} min", flush=True)
    print(f"  dense:   {args.out_dense} ({os.path.getsize(args.out_dense)/2**30:.2f} GiB)", flush=True)
    print(f"  lm_head: {args.out_head} ({os.path.getsize(args.out_head)/2**20:.1f} MiB)", flush=True)
    print(f"  metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
