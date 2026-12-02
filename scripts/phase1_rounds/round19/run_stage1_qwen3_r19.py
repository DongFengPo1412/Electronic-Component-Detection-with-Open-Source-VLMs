"""Phase 1 Round 19: Qwen3 Sorted 384-Sample LoRA + 1024-Token Decoding Budget A/B."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R28_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    count_duplicates,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
    sha256_text,
)
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R17_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def infer_suite_r19(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    target: str,
    suite_name: str,
    out_path: pathlib.Path,
    eos_set: set,
    gen_cfg: GenerationConfig,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_tok = int(gen_cfg.max_new_tokens)
    torch.cuda.reset_peak_memory_stats(0)
    with out_path.open("w", encoding="utf-8") as f:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            assert sha256_text(c["prompt"]) == c["prompt_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": c["prompt"]}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            vis_tok = int(inputs["pixel_values"].shape[0] // 4)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            wall_s = round(time.perf_counter() - t0, 3)
            toks = out_ids[0, inputs["input_ids"].shape[1]:].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= max_tok)
            raw = processor.decode(toks, skip_special_tokens=True)
            boxes, pstatus, degen = parse_boxes_from_text(raw, rgb.width, rgb.height, mode="json")
            if trunc and boxes:
                pstatus = "truncated_with_boxes"
            elif trunc and not boxes:
                pstatus = "truncated_empty"
            row = {
                "target": target, "suite": suite_name, "case_id": c["case_id"], "family": c["family"],
                "window_id": c["window_id"], "task": c["task"], "query_kind": c["query_kind"],
                "max_new_tokens": max_tok, "merged_visual_tokens": vis_tok,
                "image_sha256": c["image_sha256"], "prompt_sha256": c["prompt_sha256"],
                "raw": raw, "raw_sha256": sha256_text(raw),
                "predictions_in_scope": [b for b in boxes if c["task"] == "six_class" or b["label"] == c["task"]],
                "unauthorized_boxes": [] if c["task"] == "six_class" else [b for b in boxes if b["label"] != c["task"]],
                "parse_status": pstatus, "degenerate_fullframe": degen, "duplicate_count": count_duplicates(boxes),
                "tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc, "explicit_empty": bool(raw.strip() == "[]"),
                "wall_s": wall_s, "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
            }
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(f"QWEN3_R19_INFER_{target}_{suite_name} {c['case_id']} boxes={len(boxes)} tok={len(toks)} trunc={trunc} {wall_s}s", flush=True)


def do_train(arm: str) -> None:
    assert arm == "r19_mix384_sorted_lr15e5"
    peak_lr, min_lr = 1.5e-5, 2.0e-6
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    sched_p = CACHE_DIR / "train_schedule_qwen3_r19_mix384_sorted.json"
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 192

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
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    ))
    model.enable_input_require_grads()
    model.train()

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]

    warmup, total_updates = 10, len(steps)
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=0.0)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    saved_ckpts: Dict[str, Any] = {}
    step_logs = []

    for st in steps:
        u = int(st["update_step"])
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        for ms in st["micro_steps"]:
            enc = encode_qwen3_sft_sample(processor, ms["tile_png_path"], ms["prompt_text"], ms["target_text"])
            assert enc["merged_visual_tokens"] == 576 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev, labels=enc["labels"].to("cuda:0"))
            lv = float(out.loss.detach().item())
            assert math.isfinite(lv)
            (out.loss / float(len(st["micro_steps"]))).backward()
            mlosses.append(lv)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (128, 160, 192):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
            }
            print(f"[QWEN3_R19] step={u}/192 loss={mean_l} gn={gn:.3f}", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup, "total_updates": total_updates,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib,
        "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R19_TRAIN_OK wall_s={wall_s} peak_mib={peak_mib}", flush=True)


def do_infer(target: str) -> None:
    assert target in ("r19_step160", "r19_step192", "bf16_base_1024", "r17_armB_step128_1024")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()

    if target != "bf16_base_1024":
        if target == "r17_armB_step128_1024":
            receipt = json.loads((R17_RAW / "stage1_qwen3_r17_armB_native_fmt_lr15e5_train_receipt.json").read_text(encoding="utf-8"))
            ckpt = receipt["saved_checkpoints"]["step_128"]
        else:
            step_num = target.replace("r19_step", "")
            receipt = json.loads((RAW_DIR / "stage1_qwen3_r19_mix384_sorted_lr15e5_train_receipt.json").read_text(encoding="utf-8"))
            ckpt = receipt["saved_checkpoints"][f"step_{step_num}"]
        w_file = pathlib.Path(ckpt["weights_file"])
        assert sha256_file(w_file) == ckpt["weights_sha256"]
        model = PeftModel.from_pretrained(model, ckpt["dir"]).eval()
        actual = get_peft_model_state_dict(model)
        wanted = load_file(str(w_file))
        assert actual.keys() == wanted.keys() and all(torch.equal(wanted[k], actual[k].detach().cpu()) for k in wanted)

    max_new_tokens = 1024 if target.endswith("_1024") else 512
    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0, eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id)

    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]

    if target.endswith("_1024"):
        fics_six = [c for c in fics_cases if c["query_kind"] == "six_class"]
        nat6_six = [c for c in nat6_cases if c["query_kind"] == "six_class"]
        assert len(fics_six) == 6 and len(nat6_six) == 6
        infer_suite_r19(model, processor, fics_six, target, "fics_dev6_six", RAW_DIR / f"stage1_qwen3_{target}_fics_dev6_six.jsonl", eos_set, gen_cfg)
        infer_suite_r19(model, processor, nat6_six, target, "nat6_six", RAW_DIR / f"stage1_qwen3_{target}_nat6_six.jsonl", eos_set, gen_cfg)
    else:
        infer_suite_r19(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_{target}_fics_dev6.jsonl", eos_set, gen_cfg)
        infer_suite_r19(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_{target}_nat6.jsonl", eos_set, gen_cfg)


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
