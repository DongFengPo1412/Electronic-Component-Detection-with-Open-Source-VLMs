"""Phase 1 Round 40: Clean coord15 Training + Exact Unmerged Inference (2-Suite & 4-Suite Ext)."""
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
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R39_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS, R37_SCRIPTS, R39_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r20 import compute_adapter_fro, load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _make_row, fuse_distinct_views  # noqa: E402
from run_stage1_qwen3_r39 import dedup_same_label  # noqa: E402
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R40_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round40-20261129\phase1_round40_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def do_train(arm: str) -> None:
    assert arm in ("armA_r40_coord15_ew10", "armB_r40_coord15_ew15")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    proto_full = json.loads(R40_PROTO.read_text(encoding="utf-8"))
    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    arm_cfg = proto_full["arms"][arm]
    empty_loss_weight = float(arm_cfg["empty_loss_weight"])
    coord_digit_w = float(arm_cfg["coord_digit_weight"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])
    drop, wd = 0.05, 0.0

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
    empty_weighted_count = 0
    pos_weighted_count = 0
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

            if ms["category"] == "empty":
                sample_w = empty_loss_weight
                empty_weighted_count += 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev)
                    shift_logits = out.logits[:, :-1, :]
                    del out
                    shift_labels = labels[:, 1:]
                    valid = shift_labels.ne(-100)
                    sel_logits = shift_logits[valid].float()
                    del shift_logits
                    sel_labels = shift_labels[valid]
                    raw_loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
                    del sel_logits, sel_labels, shift_labels, valid
            else:
                sample_w = 1.0
                pos_weighted_count += 1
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
                        if tid == 508:
                            in_box = True
                        elif tid == 1125:
                            in_box = False
                        elif in_box and 15 <= tid <= 24:
                            w_list[idx] = coord_digit_w
                            c_cnt += 1
                    assert c_cnt > 0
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
            print(f"[QWEN3_R40_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f}", flush=True)
        if u in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r40_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro,
            }
            print(f"[QWEN3_R40_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f} fro={fro}", flush=True)

    assert empty_weighted_count == 64 and pos_weighted_count == 192 and coord_tokens_weighted == 19799
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "merged_visual_tokens": 576, "empty_loss_weight": empty_loss_weight, "coord_digit_weight": coord_digit_w,
        "empty_weighted_count": empty_weighted_count, "pos_weighted_count": pos_weighted_count,
        "coord_tokens_weighted": coord_tokens_weighted, "total_pos_tokens": total_pos_tokens,
        "lora_dropout": drop, "weight_decay": wd, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup,
        "total_updates": total_updates, "init_adapter_sha256": init_adapter_sha256,
        "base_quantized_weights_unchanged": base_unchanged, "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib,
        "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r40_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R40_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} coord_tok={coord_tokens_weighted}", flush=True)


def run_vlm_pass_any_res(
    model: Any,
    processor: Any,
    rgb: Image.Image,
    prompt: str,
    eos_set: set,
    gen_cfg: GenerationConfig,
    require_576: bool = True,
) -> Tuple[List[Dict[str, Any]], str, int, bool, bool, int, float, str, bool]:
    msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
    vis_tok = int(inputs["pixel_values"].shape[0] // 4)
    if require_576:
        assert vis_tok == 576, f"Expected 576 visual tokens, got {vis_tok}"
    t0 = time.perf_counter()
    with torch.inference_mode():
        out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
    wall_s = round(time.perf_counter() - t0, 3)
    toks = out_ids[0, inputs["input_ids"].shape[1]:].tolist()
    eos_hit = bool(toks and toks[-1] in eos_set)
    max_tok = int(gen_cfg.max_new_tokens)
    trunc = bool((not eos_hit) and len(toks) >= max_tok)
    raw = processor.decode(toks, skip_special_tokens=True)
    boxes, pstatus, degen = parse_boxes_from_text(raw, rgb.width, rgb.height, mode="json")
    if trunc and boxes:
        pstatus = "truncated_with_boxes"
    elif trunc and not boxes:
        pstatus = "truncated_empty"
    return boxes, raw, len(toks), eos_hit, trunc, vis_tok, wall_s, pstatus, degen


def _valid_box_wh(bb: List[float], w_img: float, h_img: float) -> bool:
    bw = bb[2] - bb[0]
    bh = bb[3] - bb[1]
    return bw >= 4.0 and bh >= 4.0 and max(bw, bh) <= max(w_img, h_img) * 0.90


def run_suite_unmerged(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    prefix: str,
    write_ng24: bool,
    suite_name: str,
    eos_set: set,
    gen_cfg: GenerationConfig,
    fparams: Dict[str, Any],
    require_576: bool = True,
) -> None:
    ng24_name = f"{prefix}_ng24"
    fast_name = f"{prefix}_fastcons85"
    ng_f = (RAW_DIR / f"stage1_qwen3_r40_{ng24_name}_{suite_name}.jsonl").open("w", encoding="utf-8") if write_ng24 else None
    fc_f = (RAW_DIR / f"stage1_qwen3_r40_{fast_name}_{suite_name}.jsonl").open("w", encoding="utf-8")

    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])
    max_tok = int(gen_cfg.max_new_tokens)

    torch.cuda.reset_peak_memory_stats(0)
    try:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            w_img, h_img = float(rgb.width), float(rgb.height)

            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_vlm_pass_any_res(
                model, processor, rgb, c["prompt"], eos_set, gen_cfg, require_576=require_576
            )
            g0_in = [b for b in g0_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
            unauth0 = [] if c["task"] == "six_class" else [b for b in g0_boxes if b["label"] != c["task"]]

            if write_ng24 and ng_f is not None:
                ng_row = _make_row(ng24_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, g0_in, unauth0, g0_toks, g0_trunc, g0_wall)
                ng_f.write(json.dumps(ng_row, ensure_ascii=False, allow_nan=False) + "\n")
                ng_f.flush()

            if c["task"] == "six_class":
                fast_final = dedup_same_label(g0_in, dedup_iou)
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            elif len(g0_in) == 0:
                fast_final = []
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            else:
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_vlm_pass_any_res(
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gen_cfg, require_576=require_576
                )
                g1_in = [b for b in g1_boxes if b["label"] == c["task"]]
                unauth_fast = unauth0 + [b for b in g1_boxes if b["label"] != c["task"]]
                views = [
                    {"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]}
                    for b in g0_in if _valid_box_wh([float(v) for v in b["bbox_xyxy"]], w_img, h_img)
                ]
                for b in g1_in:
                    x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
                    bb = [max(0.0, min(w_img, w_img - x2)), max(0.0, min(h_img, h_img - y2)),
                          max(0.0, min(w_img, w_img - x1)), max(0.0, min(h_img, h_img - y1))]
                    if _valid_box_wh(bb, w_img, h_img):
                        views.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})
                fast_final = fuse_distinct_views(views, cons_iou, min_votes=min_votes, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                fast_toks, fast_trunc, fast_wall = g0_toks + g1_toks, g0_trunc or g1_trunc, g0_wall + g1_wall

            fc_row = _make_row(fast_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            fc_f.write(json.dumps(fc_row, ensure_ascii=False, allow_nan=False) + "\n")
            fc_f.flush()
            print(f"QWEN3_R40_{prefix}_{suite_name} {c['case_id']} g0={len(g0_in)} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)
    finally:
        if ng_f is not None:
            ng_f.close()
        fc_f.close()


def do_infer(bundle: str) -> None:
    proto = json.loads(R40_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    if bundle == "armA_unm":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r40_armA_r40_coord15_ew10_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "armA_unm", "track1"
    elif bundle == "armB_unm":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r40_armB_r40_coord15_ew15_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "armB_unm", "track1"
    elif bundle == "r22_ext_fastcons85":
        ckpt = proto["ext_champions"]["r22"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "r22_unm", "ext"
    elif bundle == "r27_ext_fastcons85":
        ckpt = proto["ext_champions"]["r27"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "r27_unm", "ext"
    else:
        raise ValueError(f"Unknown bundle: {bundle}")

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(model, ckpt_dir, w_file, w_sha)
    assert isinstance(model, PeftModel), "NEVER call merge_and_unload() in bfloat16!"
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(fparams["max_new_tokens"]),
        do_sample=False,
        repetition_penalty=1.0,
        no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
        eos_token_id=e,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    if mode == "track1":
        fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        run_suite_unmerged(model, processor, fics_cases, prefix, True, "fics_dev6", eos_set, gen_cfg, fparams, require_576=True)
        run_suite_unmerged(model, processor, nat6_cases, prefix, True, "nat6", eos_set, gen_cfg, fparams, require_576=True)
    else:
        extra6 = json.loads((R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        phone2 = json.loads((R18_CACHE / "qwen3_r18_phone2_inputs_only.json").read_text(encoding="utf-8"))["cases"]
        run_suite_unmerged(model, processor, extra6, prefix, False, "fpic_extra6", eos_set, gen_cfg, fparams, require_576=True)
        run_suite_unmerged(model, processor, phone2, prefix, False, "phone2", eos_set, gen_cfg, fparams, require_576=False)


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
