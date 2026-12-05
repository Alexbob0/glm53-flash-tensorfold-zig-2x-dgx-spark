#!/usr/bin/env python3
"""
EAQ Dense v3 — Surgical K8/K6 sequential EXL3 dense-only quantizer for GLM-5.3-Flash
on top of Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold.

Improvements over EAQ Dense v2:
1. Clean 100%-real calibration corpus (zero synthetic random_data noise on layers 0-44):
   30% code, 25% wiki, 20% c4, 15% technical, 10% multilingual (160 x 2048 = 327,680 tokens).
2. Surgical K=8 (8 bpw, ~1e-6-5e-6 proxy_err, virtually BF16) on ALL 119 ungrouped /
   highest-error projections (zero impact on group5 grouped decode, native pfdense_k16 prefill):
   - Layers 0-2 dense MLPs (gate/up/down, 9 modules):   8 bpw
   - DSA q_a_proj (11) & kv_a_proj_with_mqa (11):       8 bpw
   - Layers 3-44 shared_experts.down_proj (42):         8 bpw
   - Layers 0-44 attention o_proj (45):                 8 bpw
   - lm_head (1):                                       8 bpw
3. K=6 (6 bpw, full group5 + pfdense_k12 speed) on the 197 grouped/low-error projections:
   - KDA q_proj / k_proj / v_proj (102, quantized individually with per-proj optimal scales)
   - DSA q_b_proj (11)
   - Layers 3-44 shared_experts.gate_proj & up_proj (84)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import OrderedDict

import torch
from safetensors.torch import load_file, save_file

from exllamav3 import Config, Model, Tokenizer
from exllamav3.conversion.calibration_data import (
    shuffle_lines,
    split_raw,
    split_wiki,
)
from exllamav3.modules import Linear
from exllamav3.modules.quant import LinearEXL3, LinearFP16
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3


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

K8_SUFFIXES = (
    ".self_attn.q_a_proj",
    ".self_attn.kv_a_proj_with_mqa",
    ".self_attn.o_proj",
    ".mlp.shared_experts.down_proj",
)

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def is_target_linear(key: str) -> bool:
    if key == "lm_head":
        return True
    if ".experts." in key:
        return False
    return key.endswith(TARGET_SUFFIXES)


def target_bits(key: str) -> int:
    if key == "lm_head":
        return 8
    m = LAYER_RE.search(key)
    layer_idx = int(m.group(1)) if m else -1
    if layer_idx in (0, 1, 2) and ".mlp." in key and ".shared_experts." not in key:
        return 8
    if key.endswith(K8_SUFFIXES):
        return 8
    return 6


def preserve_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: preserve_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(preserve_to_cpu(v) for v in obj)
    return obj


def build_clean_calibration_rows(tokenizer: Tokenizer, num_rows: int, seq_len: int) -> list[torch.Tensor]:
    """100% real text/code calibration corpus (no synthetic random token noise)."""
    import exllamav3.conversion.calibration_data as cal_mod

    data_dir = os.path.join(os.path.dirname(os.path.abspath(cal_mod.__file__)), "standard_cal_data")
    sources = [
        ("code.utf8", 30, split_raw),
        ("wiki.utf8", 25, split_wiki),
        ("c4.utf8", 20, shuffle_lines),
        ("technical.utf8", 15, split_raw),
        ("multilingual.utf8", 10, shuffle_lines),
    ]
    total_w = sum(w for _, w, _ in sources)
    rows = []
    for idx, (fname, weight, proc) in enumerate(sources):
        n = round(num_rows * weight / total_w) if idx < len(sources) - 1 else (num_rows - len(rows))
        with open(os.path.join(data_dir, fname), encoding="utf-8") as f:
            text = f.read()
        part = proc(text, n, seq_len, tokenizer)
        print(f"[cal] {fname:18s}: {len(part):3d} rows x {seq_len} tok", flush=True)
        rows.extend(part)
    print(f"[cal] total: {len(rows)} rows x {seq_len} tokens = {len(rows) * seq_len:,} real tokens", flush=True)
    return rows


def iter_linears(module):
    if isinstance(module, Linear):
        yield module
    for sub in getattr(module, "modules", []):
        yield from iter_linears(sub)


def prepare_module_qmaps(module):
    targets = []
    for lin in iter_linears(module):
        if is_target_linear(lin.key):
            if ".shared_experts." in lin.key:
                lin.qmap = "dense.shared.down" if lin.key.endswith(".down_proj") else "dense.shared.in"
            elif lin.key == "lm_head":
                lin.qmap = "dense.lm_head"
            elif lin.key.endswith((".qkv_proj", ".q_proj", ".k_proj", ".v_proj", ".q_a_proj", ".kv_a_proj_with_mqa")):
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
    assert isinstance(lin.inner, LinearFP16), f"Expected LinearFP16 for {lin.key}, got {type(lin.inner)}"
    full_w = lin.inner.get_weight_tensor().float()
    in_f, out_f = full_w.shape
    assert out_f % 3 == 0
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dense", required=True)
    ap.add_argument("--out-head", required=True)
    ap.add_argument("--cal-rows", type=int, default=160)
    ap.add_argument("--cal-cols", type=int, default=2048)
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
        state = build_clean_calibration_rows(tokenizer, args.cal_rows, args.cal_cols)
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
            for i in range(len(state)):
                params = {"attn_mode": "flash_attn_nc", "input_ids": original_input_ids[i]}
                get_preserve(i, params)
                rs = module.prepare_for_device(state[i], params)
                rs = module.forward(rs, params)
                state[i] = rs.cpu()
                put_preserve(i, params)
                del rs
            module.unload()
            config.stc.close()
            torch.cuda.empty_cache()
            print(f"  forwarded {len(state)} rows [{time.time() - step_t0:.1f}s]", flush=True)
        else:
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

            step_tensors = {}
            step_metrics = []
            for ti, lin in enumerate(targets):
                K = target_bits(lin.key)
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

            step_file = os.path.join(args.work, "steps", f"step_{step:02d}.safetensors")
            save_file(step_tensors, step_file)
            all_metrics.extend(step_metrics)
            del step_tensors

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
        "method": "eaq-dense-v3 sequential on Mia 4bpw experts (119 surgical 8bpw: L0-2 MLP, q_a, kv_a, o_proj, shared.down, lm_head; 197 6bpw: q/k/v, q_b, shared.gate/up; mul1+refit, 100% real cal corpus)",
        "cal_tokens": str(args.cal_rows * args.cal_cols),
    }
    save_file(dense_tensors, args.out_dense, metadata=meta)
    save_file(head_tensors, args.out_head, metadata=meta)

    metrics_path = os.path.join(args.work, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "config": vars(args),
            "total_seconds": round(time.time() - t_start, 1),
            "mean_proxy_err": sum(x["proxy_err"] for x in all_metrics) / len(all_metrics),
            "modules": all_metrics,
        }, f, indent=2)

    print(f"\n[DONE] total time: {(time.time() - t_start)/60:.1f} min | mean proxy_err: {sum(x['proxy_err'] for x in all_metrics)/len(all_metrics):.6f}", flush=True)
    print(f"  dense:   {args.out_dense} ({os.path.getsize(args.out_dense)/2**30:.2f} GiB)", flush=True)
    print(f"  lm_head: {args.out_head} ({os.path.getsize(args.out_head)/2**20:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
