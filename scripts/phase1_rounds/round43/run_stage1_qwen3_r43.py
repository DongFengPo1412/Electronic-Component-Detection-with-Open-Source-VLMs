"""Phase 1 Round 43: Independent-Seed Diversity + Unmerged @768 Decode Headroom."""
from __future__ import annotations

import argparse
import copy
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
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R39_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R39_SCRIPTS, R40_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    count_duplicates,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r20 import compute_adapter_fro, load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _make_row, fuse_distinct_views  # noqa: E402
from run_stage1_qwen3_r39 import dedup_same_label  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R43_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round43-20261129\phase1_round43_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def do_train(arm: str) -> None:
    proto_full = json.loads(R43_PROTO.read_text(encoding="utf-8"))
    assert arm in proto_full["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    arm_cfg = proto_full["arms"][arm]
    seed = int(arm_cfg["seed"])
    empty_loss_weight = float(arm_cfg["empty_loss_weight"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])
    drop, wd = 0.05, 0.0

    if arm_cfg.get("shuffle_steps", False):
        rng = random.Random(seed)
        rng.shuffle(steps)

    check_dual_vram_gate()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
    empty_weighted_count = pos_weighted_count = 0

    for idx, st in enumerate(steps, start=1):
        lr_now = lr_for_step(idx)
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
                raw_loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
                del sel_logits, sel_labels, shift_labels, valid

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
        step_logs.append({"update_step": idx, "orig_step": int(st["update_step"]), "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if idx in (32, 64):
            print(f"[QWEN3_R43_{arm.upper()}] step={idx}/128 loss={mean_l} gn={gn:.3f}", flush=True)
        if idx in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r43_{arm}_step{idx}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            saved_ckpts[f"step_{idx}"] = {
                "step": idx, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro,
            }
            print(f"[QWEN3_R43_{arm.upper()}] step={idx}/128 loss={mean_l} gn={gn:.3f} fro={fro}", flush=True)

    assert empty_weighted_count == 64 and pos_weighted_count == 192
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "seed": seed, "merged_visual_tokens": 576, "empty_loss_weight": empty_loss_weight,
        "empty_weighted_count": empty_weighted_count, "pos_weighted_count": pos_weighted_count,
        "lora_dropout": drop, "weight_decay": wd, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup,
        "total_updates": total_updates, "init_adapter_sha256": init_adapter_sha256,
        "base_quantized_weights_unchanged": base_unchanged, "wall_seconds": wall_s,
        "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r43_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R43_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro128={saved_ckpts['step_128']['deltaW_fro']}", flush=True)


def _run_suite_tok768(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    target_name: str,
    suite_name: str,
    eos_set: set,
    gen_six: GenerationConfig,
    gen_single: GenerationConfig,
    fparams: Dict[str, Any],
) -> None:
    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])

    out_p = RAW_DIR / f"stage1_qwen3_r43_{target_name}_{suite_name}.jsonl"
    torch.cuda.reset_peak_memory_stats(0)
    with out_p.open("w", encoding="utf-8") as f:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            w_img, h_img = float(rgb.width), float(rgb.height)

            is_six = (c["task"] == "six_class")
            gcfg = gen_six if is_six else gen_single
            max_tok = int(gcfg.max_new_tokens)

            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_vlm_pass_any_res(
                model, processor, rgb, c["prompt"], eos_set, gcfg, require_576=True
            )
            g0_in = [b for b in g0_boxes if is_six or b["label"] == c["task"]]
            unauth0 = [] if is_six else [b for b in g0_boxes if b["label"] != c["task"]]

            if is_six:
                fast_final = dedup_same_label(g0_in, dedup_iou)
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            elif len(g0_in) == 0:
                fast_final = []
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            else:
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_vlm_pass_any_res(
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gcfg, require_576=True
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

            row = _make_row(target_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(f"QWEN3_R43_{target_name}_{suite_name} {c['case_id']} tok={fast_toks} trunc={fast_trunc} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)


def do_infer(targets_csv: str) -> None:
    proto = json.loads(R43_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_tok768_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    ckpt_map = {
        "r22_tok768_fc85": proto["reused_ckpts"]["r22"],
        "r27_tok768_fc85": proto["reused_ckpts"]["r27"],
    }
    for arm, tname in (("armA_r43_s2027_ew15", "armA_tok768_fc85"), ("armB_r43_s2028_ew10", "armB_tok768_fc85")):
        rp = RAW_DIR / f"stage1_qwen3_r43_{arm}_train_receipt.json"
        if rp.exists():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            ckpt_map[tname] = rec["saved_checkpoints"]["step_128"]

    targets = [t.strip() for t in targets_csv.split(",") if t.strip()]
    for t in targets:
        assert t in ckpt_map, f"Target {t} not ready or unknown"

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]

    for t in targets:
        ckpt = ckpt_map[t]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel), "NEVER call merge_and_unload() in bfloat16!"
        model.eval()
        torch.cuda.empty_cache()

        base_gen = model.generation_config
        e = base_gen.eos_token_id
        eos_set = set(e if isinstance(e, list) else [e])
        gen_six = GenerationConfig(
            max_new_tokens=int(fparams["six_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        gen_single = GenerationConfig(
            max_new_tokens=int(fparams["single_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )

        _run_suite_tok768(model, processor, fics_cases, t, "fics_dev6", eos_set, gen_six, gen_single, fparams)
        _run_suite_tok768(model, processor, nat6_cases, t, "nat6", eos_set, gen_six, gen_single, fparams)

        del model, base_model
        torch.cuda.empty_cache()
        print(f"QWEN3_R43_INFER_{t}_OK", flush=True)


def do_ensemble() -> None:
    proto = json.loads(R43_PROTO.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ename, ecfg in proto["ensembles"].items():
        for suite in ("fics_dev6", "nat6"):
            paths = [RAW_DIR / f"stage1_qwen3_r43_{m}_{suite}.jsonl" for m in ecfg["members"]]
            member_rows = [[json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] for p in paths]
            out_p = RAW_DIR / f"stage1_qwen3_r43_{ename}_{suite}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for row_idx in range(len(member_rows[0])):
                    base_r = copy.deepcopy(member_rows[0][row_idx])
                    views = []
                    for vid, m_list in enumerate(member_rows):
                        r = m_list[row_idx]
                        assert r["case_id"] == base_r["case_id"]
                        for b in r["predictions_in_scope"]:
                            views.append({"view_id": vid, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
                    fused = fuse_distinct_views(
                        views, float(ecfg["cluster_iou"]), min_votes=int(ecfg["min_votes"]),
                        prefer_tiles=False, nms_same_iou=float(ecfg["nms_same_iou"]), nms_cross_iou=float(ecfg["nms_cross_iou"])
                    )
                    base_r["target"] = ename
                    base_r["predictions_in_scope"] = fused
                    base_r["duplicate_count"] = count_duplicates(fused)
                    base_r["explicit_empty"] = bool(len(fused) == 0)
                    f.write(json.dumps(base_r, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"R43_ENSEMBLE_{ename}_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "infer", "ensemble"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "infer":
        do_infer(args.arg)
    else:
        do_ensemble()


if __name__ == "__main__":
    main()
