"""Phase 1 Round 35: Targeted Transistor-Empty Weighting, Coordinate-Digit Loss Weighting, and ng=18 Controls."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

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
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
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
from run_stage1_qwen3_r20 import compute_adapter_fro, load_verified_peft  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R35_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round35-20261129\phase1_round35_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def do_train(arm: str) -> None:
    assert arm in ("armA_r35_ew10_trans25", "armB_r35_coord15_trans25")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    proto_full = json.loads(R35_PROTO.read_text(encoding="utf-8"))
    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    arm_cfg = proto_full["arms"][arm]
    empty_trans_w = float(arm_cfg["empty_transistor_weight"])
    empty_other_w = float(arm_cfg["empty_other_weight"])
    pos_w = float(arm_cfg["pos_weight"])
    coord_digit_w = float(arm_cfg["coord_digit_weight"])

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
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    ))
    model.enable_input_require_grads()
    model.train()

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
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
    trans_emp_count = 0
    other_emp_count = 0
    pos_count = 0
    coord_tokens_weighted = 0
    total_pos_tokens = 0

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
            labels = enc["labels"].to("cuda:0")

            if ms["category"] == "empty" and ms["task"] == "transistor":
                sample_w = empty_trans_w
                trans_emp_count += 1
            elif ms["category"] == "empty":
                sample_w = empty_other_w
                other_emp_count += 1
            else:
                sample_w = pos_w
                pos_count += 1

            if coord_digit_w != 1.0 and ms["category"] != "empty":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev)
                    shift_logits = out.logits[:, :-1, :]
                    del out
                    shift_labels = labels[:, 1:]
                    valid = shift_labels.ne(-100)
                    sel_logits = shift_logits[valid].float()
                    del shift_logits
                    sel_labels = shift_labels[valid]
                    sel_ids = sel_labels.tolist()
                    w_list = [1.0] * len(sel_ids)
                    in_box = False
                    c_cnt = 0
                    for idx, tid in enumerate(sel_ids):
                        if tid == 508:       # ' ['
                            in_box = True
                        elif tid == 1125:    # '],'
                            in_box = False
                        elif in_box and 15 <= tid <= 24:  # '0'..'9'
                            w_list[idx] = coord_digit_w
                            c_cnt += 1
                    assert c_cnt > 0, f"No coord digits masked on {ms['sample_id']}"
                    coord_tokens_weighted += c_cnt
                    total_pos_tokens += len(sel_ids)
                    sel_w = torch.tensor(w_list, dtype=torch.float32, device=sel_logits.device)
                    per_tok = F.cross_entropy(sel_logits, sel_labels, reduction="none")
                    del sel_logits
                    raw_loss = (per_tok * sel_w).sum() / sel_w.sum()
                    del per_tok, sel_w, sel_labels, shift_labels, valid
                lv = float(raw_loss.detach().item())
                assert math.isfinite(lv)
                loss = (raw_loss * sample_w) / n_ms
                del raw_loss
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev, labels=labels)
                lv = float(out.loss.detach().item())
                assert math.isfinite(lv)
                loss = (out.loss * sample_w) / n_ms
                del out

            loss.backward()
            mlosses.append(lv)
            del loss, dev, labels, enc
            torch.cuda.empty_cache()

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (32, 64):
            print(f"[QWEN3_R35_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f}", flush=True)
        if u in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r35_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro,
            }
            print(f"[QWEN3_R35_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f} fro={fro}", flush=True)

    assert trans_emp_count == 11 and other_emp_count == 53 and pos_count == 192
    if coord_digit_w != 1.0:
        assert coord_tokens_weighted > 10000, f"coord_tokens_weighted too low: {coord_tokens_weighted}"
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm,
        "merged_visual_tokens": 576,
        "empty_transistor_weight": empty_trans_w,
        "empty_other_weight": empty_other_w,
        "pos_weight": pos_w,
        "coord_digit_weight": coord_digit_w,
        "trans_emp_count": trans_emp_count,
        "other_emp_count": other_emp_count,
        "pos_count": pos_count,
        "coord_tokens_weighted": coord_tokens_weighted,
        "total_pos_tokens": total_pos_tokens,
        "lora_dropout": drop,
        "weight_decay": wd,
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "warmup": warmup,
        "total_updates": total_updates,
        "init_adapter_sha256": init_adapter_sha256,
        "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s,
        "peak_cuda_allocated_mib": peak_mib,
        "saved_checkpoints": saved_ckpts,
        "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r35_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R35_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} coord_tok={coord_tokens_weighted}", flush=True)


def do_infer(target: str) -> None:
    target_map = {
        "armA_step128_ng24": ("r35_armA", 24),
        "armB_step128_ng24": ("r35_armB", 24),
        "r27_armA_step128_ng18": ("frozen_r27", 18),
        "r22_armA_step128_ng18": ("frozen_r22", 18),
    }
    assert target in target_map, f"Unknown target: {target}"
    src_kind, ng_size = target_map[target]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()

    proto_full = json.loads(R35_PROTO.read_text(encoding="utf-8"))
    if src_kind == "r35_armA":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r35_armA_r35_ew10_trans25_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
    elif src_kind == "r35_armB":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r35_armB_r35_coord15_trans25_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
    elif src_kind == "frozen_r27":
        info = proto_full["frozen_control_receipts"]["r27"]
        ckpt_dir, w_file, w_sha = info["step_128_dir"], info["step_128_weights_file"], info["step_128_weights_sha256"]
    else:
        info = proto_full["frozen_control_receipts"]["r22"]
        ckpt_dir, w_file, w_sha = info["step_128_dir"], info["step_128_weights_file"], info["step_128_weights_sha256"]

    model = load_verified_peft(model, ckpt_dir, w_file, w_sha)
    model = model.merge_and_unload()
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=512, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=ng_size,
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    infer_suite_r19(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_r35_{target}_fics_dev6.jsonl", eos_set, gen_cfg)
    infer_suite_r19(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_r35_{target}_nat6.jsonl", eos_set, gen_cfg)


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
