"""Phase 1 Round 29: Visual-Merger + Top-ViT LoRA A/B & Exact ΔW Same-Basin Model Soup."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R19_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r19 import infer_suite_r19  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R28_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw")
R29_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round29-20261129\phase1_round29_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round29-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def compute_component_fro(w_file: pathlib.Path) -> Dict[str, float]:
    sd = load_file(str(w_file))
    sq = {"llm": 0.0, "merger": 0.0, "vit": 0.0}
    for k in sd:
        if k.endswith(".lora_A.weight"):
            kb = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[kb].float() @ sd[k].float()) * 2.0
            v = float(dw.pow(2).sum().item())
            if "language_model" in k:
                sq["llm"] += v
            elif "merger" in k:
                sq["merger"] += v
            elif "visual.blocks" in k:
                sq["vit"] += v
            else:
                raise AssertionError(f"Unclassified LoRA key: {k}")
    total_sq = sq["llm"] + sq["merger"] + sq["vit"]
    return {
        "total": round(math.sqrt(total_sq), 5),
        "llm": round(math.sqrt(sq["llm"]), 5),
        "merger": round(math.sqrt(sq["merger"]), 5),
        "vit": round(math.sqrt(sq["vit"]), 5),
    }


def apply_exact_dw_soup(
    model: torch.nn.Module,
    weighted_ckpts: List[Tuple[float, str, str]],
    target: str,
) -> float:
    param_map = dict(model.named_parameters())
    deltas: Dict[str, torch.Tensor] = {}
    sources = []
    for coeff, w_file, exp_sha in weighted_ckpts:
        wp = pathlib.Path(w_file)
        assert sha256_file(wp) == exp_sha, f"Soup adapter SHA mismatch: {wp}"
        sources.append({"coeff": coeff, "weights_file": str(wp), "weights_sha256": exp_sha})
        sd = load_file(str(wp))
        for k in sd:
            if k.endswith(".lora_A.weight"):
                pref = k[:-len(".lora_A.weight")]
                kb = pref + ".lora_B.weight"
                target_k = (pref[len("base_model.model."):] if pref.startswith("base_model.model.") else pref) + ".weight"
                assert target_k in param_map, f"Missing target param {target_k}"
                dw = (sd[kb].float() @ sd[k].float()) * 2.0 * float(coeff)
                assert tuple(dw.shape) == tuple(param_map[target_k].shape), f"Shape mismatch {target_k}: {dw.shape} vs {param_map[target_k].shape}"
                if target_k in deltas:
                    deltas[target_k] = deltas[target_k] + dw
                else:
                    deltas[target_k] = dw
    assert len(deltas) == 196, f"Expected 196 soup deltas, got {len(deltas)}"
    sq = 0.0
    with torch.no_grad():
        for target_k, delta in deltas.items():
            sq += float(delta.pow(2).sum().item())
            p = param_map[target_k]
            p.data = (p.data.float() + delta.to(device=p.device)).to(dtype=p.dtype)
    fro = round(math.sqrt(sq), 5)
    receipt = {
        "target": target,
        "merged_tensor_count": len(deltas),
        "soup_deltaW_fro": fro,
        "sources": sources,
    }
    (RAW_DIR / f"stage1_qwen3_r29_{target}_soup_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[QWEN3_R29_SOUP] target={target} merged={len(deltas)} fro={fro}", flush=True)
    return fro


def do_train(arm: str) -> None:
    assert arm in ("armA_r29_llm_merger", "armB_r29_llm_merger_vit2")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    proto_full = json.loads(R29_PROTO.read_text(encoding="utf-8"))
    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    if arm == "armA_r29_llm_merger":
        target_regex = (
            r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
            r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2))$"
        )
    else:
        target_regex = (
            r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
            r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
            r"|visual\.blocks\.(22|23)\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
        )

    drop, wd = 0.05, 0.0
    peak_lr, min_lr, warmup = 1.5e-5, 3.0e-6, 8

    check_dual_vram_gate()
    random.seed(20261122); np.random.seed(20261122); torch.manual_seed(20261122); torch.cuda.manual_seed_all(20261122)
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=drop, bias="none", task_type="CAUSAL_LM",
        target_modules=target_regex,
    ))
    model.enable_input_require_grads()
    model.train()

    llm_cnt = sum(1 for n, p in model.named_parameters() if p.requires_grad and ".lora_A." in n and "language_model" in n)
    merger_cnt = sum(1 for n, p in model.named_parameters() if p.requires_grad and ".lora_A." in n and "merger" in n)
    vit_cnt = sum(1 for n, p in model.named_parameters() if p.requires_grad and ".lora_A." in n and "visual.blocks" in n)
    exp_arm = proto_full["arms"][arm]
    assert llm_cnt == exp_arm["llm_lora_count"], f"llm_cnt={llm_cnt}"
    assert merger_cnt == exp_arm["merger_lora_count"], f"merger_cnt={merger_cnt}"
    assert vit_cnt == exp_arm["vit_lora_count"], f"vit_cnt={vit_cnt}"

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    llm_params = [p for n, p in model.named_parameters() if p.requires_grad and "language_model" in n]
    merger_params = [p for n, p in model.named_parameters() if p.requires_grad and "merger" in n]
    vit_params = [p for n, p in model.named_parameters() if p.requires_grad and "visual.blocks" in n]

    total_updates = len(steps)
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=wd)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    saved_ckpts: Dict[str, Any] = {}
    step_logs = []
    step1_grads: Dict[str, float] = {}

    for st in steps:
        u = int(st["update_step"])
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        n_ms = float(len(st["micro_steps"]))
        for ms in st["micro_steps"]:
            enc = encode_qwen3_sft_sample(processor, ms["tile_png_path"], ms["prompt_text"], ms["target_text"])
            assert enc["merged_visual_tokens"] == 576 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            if "pixel_values" in dev and isinstance(dev["pixel_values"], torch.Tensor) and dev["pixel_values"].is_floating_point():
                dev["pixel_values"] = dev["pixel_values"].detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev, labels=enc["labels"].to("cuda:0"))
            lv = float(out.loss.detach().item())
            assert math.isfinite(lv)
            (out.loss / n_ms).backward()
            mlosses.append(lv)

        if u == 1:
            def _gn(ps: List[torch.nn.Parameter]) -> float:
                return round(math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in ps if p.grad is not None)), 6)
            step1_grads = {
                "step1_llm_grad_norm": _gn(llm_params),
                "step1_merger_grad_norm": _gn(merger_params),
                "step1_vit_grad_norm": _gn(vit_params),
            }
            assert step1_grads["step1_merger_grad_norm"] > 0.0, f"Zero merger grad: {step1_grads}"
            if arm == "armB_r29_llm_merger_vit2":
                assert step1_grads["step1_vit_grad_norm"] > 0.0, f"Zero vit grad: {step1_grads}"
            print(f"[QWEN3_R29_{arm.upper()}] step=1 grads={step1_grads}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r29_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fros = compute_component_fro(w_p)
            assert fros["merger"] > 0.0, f"Zero merger fro at step {u}: {fros}"
            if arm == "armB_r29_llm_merger_vit2":
                assert fros["vit"] > 0.0, f"Zero vit fro at step {u}: {fros}"
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fros["total"],
                "deltaW_fro_by_component": fros,
            }
            print(f"[QWEN3_R29_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f} fros={fros}", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "llm_lora_count": llm_cnt, "merger_lora_count": merger_cnt, "vit_lora_count": vit_cnt,
        **step1_grads,
        "lora_dropout": drop, "weight_decay": wd, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup,
        "total_updates": total_updates, "init_adapter_sha256": init_adapter_sha256,
        "base_quantized_weights_unchanged": base_unchanged, "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib,
        "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r29_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R29_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib}", flush=True)


def do_infer(target: str) -> None:
    valid_targets = ("armA_step128_ng24", "armB_step128_ng24", "soup_r22_r27_5050_ng24", "soup_r22_r27_r28_eq3_ng24", "r28_armA_step128_ng24_ext")
    assert target in valid_targets
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()

    proto_full = json.loads(R29_PROTO.read_text(encoding="utf-8"))
    fa = proto_full["frozen_adapters"]

    if target == "armA_step128_ng24":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r29_armA_r29_llm_merger_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    elif target == "armB_step128_ng24":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r29_armB_r29_llm_merger_vit2_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    elif target == "soup_r22_r27_5050_ng24":
        apply_exact_dw_soup(model, [
            (0.5, fa["r22_armA_step128"]["weights_file"], fa["r22_armA_step128"]["weights_sha256"]),
            (0.5, fa["r27_armA_step128"]["weights_file"], fa["r27_armA_step128"]["weights_sha256"]),
        ], target)
    elif target == "soup_r22_r27_r28_eq3_ng24":
        apply_exact_dw_soup(model, [
            (1.0 / 3.0, fa["r22_armA_step128"]["weights_file"], fa["r22_armA_step128"]["weights_sha256"]),
            (1.0 / 3.0, fa["r28_armA_step128"]["weights_file"], fa["r28_armA_step128"]["weights_sha256"]),
            (1.0 / 3.0, fa["r27_armA_step128"]["weights_file"], fa["r27_armA_step128"]["weights_sha256"]),
        ], target)
    else:  # r28_armA_step128_ng24_ext
        rec = json.loads((R28_RAW / "stage1_qwen3_r28_armA_r28_ew125_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=512, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=24,
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    if target == "r28_armA_step128_ng24_ext":
        extra6 = json.loads((R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        phone2 = json.loads((R18_CACHE / "qwen3_r18_phone2_inputs_only.json").read_text(encoding="utf-8"))["cases"]
        infer_suite_r19(model, processor, extra6, target, "fpic_extra6", RAW_DIR / f"stage1_qwen3_r29_{target}_fpic_extra6.jsonl", eos_set, gen_cfg)
        infer_suite_r19(model, processor, phone2, target, "phone2", RAW_DIR / f"stage1_qwen3_r29_{target}_phone2.jsonl", eos_set, gen_cfg)
    else:
        fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        infer_suite_r19(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_r29_{target}_fics_dev6.jsonl", eos_set, gen_cfg)
        infer_suite_r19(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_r29_{target}_nat6.jsonl", eos_set, gen_cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "infer"))
    ap.add_argument("arg")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    else:
        do_infer(args.arg)


if __name__ == "__main__":
    main()
