"""Phase 1 Round 57: 384x384 (144-Token) Stage-2 Verifier v4 + Multi-Res 8x4 Ensemble."""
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
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R57_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig  # noqa: E402
from build_phase1_round57_protocol import render_redbox_crop_384  # noqa: E402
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
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R57_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129\phase1_round57_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}


def _split_vis_fro(w_p: pathlib.Path, scale: float = 2.0) -> float:
    sd = safetensors_load_file(str(w_p))
    vis_sq = 0.0
    for k, t_a in sd.items():
        if k.endswith(".lora_A.weight") and "visual" in k:
            k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[k_b].float() @ t_a.float()) * scale
            vis_sq += float((dw * dw).sum().item())
    return round(math.sqrt(vis_sq), 5)


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def do_train(arm: str) -> None:
    proto = json.loads(R57_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    arm_cfg = proto["arms"][arm]
    seed = int(arm_cfg["seed"])
    exp_vis = int(arm_cfg["expected_vis_modules"])
    ga = int(arm_cfg["grad_accum"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])

    records = json.loads(pathlib.Path(arm_cfg["manifest"]).read_text(encoding="utf-8"))["records"]
    assert len(records) == 2000 and len(records) % ga == 0
    total_updates = len(records) // ga  # 500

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
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=arm_cfg["target_modules"],
    ))
    model.enable_input_require_grads()

    def _vis_req_grad(m, inp, out):
        if m.training and isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out
    model.base_model.model.model.visual.patch_embed.register_forward_hook(_vis_req_grad)

    model.train()
    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=0.0)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    vis_nonzero_grads_step1 = 0
    saved_ckpts: Dict[str, Any] = {}

    for u in range(1, total_updates + 1):
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        for rec in records[(u - 1) * ga: u * ga]:
            enc = encode_qwen3_sft_sample(processor, rec["crop_path"], CROP_PROMPT, rec["letter"])
            assert enc["merged_visual_tokens"] == 144 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            labels = enc["labels"].to("cuda:0")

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
            loss = raw_loss / float(ga)
            del raw_loss
            loss.backward()
            mlosses.append(lv)
            del loss, dev, labels, enc
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(
                1 for _, p in vis_lora_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
            )
            assert vis_nonzero_grads_step1 >= exp_vis

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        if u in (100, 200, 300, 400, 500):
            print(f"[QWEN3_R57_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r57_{arm}_step500"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts["step_500"] = {
        "step": 500, "dir": str(ckpt_dir), "weights_file": str(w_p),
        "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
        "deltaW_fro": fro, "visual_deltaW_fro": vis_fro,
    }

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "seed": seed, "merged_visual_tokens": 144, "train_crops": len(records),
        "expected_vis_modules": exp_vis, "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts,
    }
    (RAW_DIR / f"stage1_qwen3_r57_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R57_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro500={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_384_tta4() -> None:
    proto = json.loads(R57_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    eval_boxes = json.loads(pathlib.Path(proto["p2_eval_boxes_file"]).read_text(encoding="utf-8"))["boxes"]
    check_dual_vram_gate()

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    t0 = time.perf_counter()

    arm_names = ("armA_r57_ver384_vis_s58", "armB_r57_ver384_vis_s59")
    per_arm_r0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_arm_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm in arm_names:
        rec = json.loads((RAW_DIR / f"stage1_qwen3_r57_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_500"]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        ar0, at4 = {}, {}
        for i, item in enumerate(eval_boxes, start=1):
            rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                crop = render_redbox_crop_384(
                    im, bb, out_size=int(cp["out_size"]),
                    context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]),
                    rot_k=rot_k, apply_aug=False,
                )
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 144
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            ar0[rk] = probs_list[0]
            at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 250 == 0 or i == len(eval_boxes):
                print(f"[R57_384_{arm}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_arm_r0[arm] = ar0
        per_arm_t4[arm] = at4
        del model, base_model
        torch.cuda.empty_cache()

    a_n, b_n = arm_names
    scores_out: Dict[str, Any] = {}
    for item in eval_boxes:
        rk = item["key"]
        pm_r0 = {cn: round(0.5 * (per_arm_r0[a_n][rk][cn] + per_arm_r0[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        pm_t4 = {cn: round(0.5 * (per_arm_t4[a_n][rk][cn] + per_arm_t4[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        bc_r0 = max(CLASS_NAMES, key=lambda cn: pm_r0[cn])
        bc_t4 = max(CLASS_NAMES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {
            "rot0": {"probs": pm_r0, "best_cls": bc_r0, "best_p": pm_r0[bc_r0]},
            "tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]},
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r57_ver384_tta4.json"
    out_p.write_text(json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R57_RESCORE_384_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


def _greedy_nms_scored(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in ordered:
        bb = c["bbox_xyxy"]
        if any((_iou(bb, k["bbox_xyxy"]) >= (same_iou if c["label"] == k["label"] else cross_iou)) for k in kept):
            continue
        kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in bb]})
    return kept


def _wbf_scored(cands: List[Dict[str, Any]], wbf_iou: float, same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    clusters: List[Dict[str, Any]] = []
    for c in ordered:
        bb, lbl, sc = c["bbox_xyxy"], c["label"], float(c["score"])
        best_i, best_idx = 0.0, -1
        for idx, cl in enumerate(clusters):
            if cl["label"] != lbl:
                continue
            iv = _iou(bb, cl["mean_bb"])
            if iv >= wbf_iou and iv > best_i:
                best_i, best_idx = iv, idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["boxes"].append((bb, sc))
            tot_w = sum(w for _, w in cl["boxes"])
            cl["mean_bb"] = [sum(b[j] * w for b, w in cl["boxes"]) / tot_w for j in range(4)]
            cl["max_s"] = max(cl["max_s"], sc)
        else:
            clusters.append({"label": lbl, "boxes": [(bb, sc)], "mean_bb": list(bb), "max_s": sc})

    fused_cands = [
        {"label": cl["label"], "bbox_xyxy": cl["mean_bb"], "score": cl["max_s"] + 0.02 * min(3, len(cl["boxes"]) - 1)}
        for cl in clusters
    ]
    return _greedy_nms_scored(fused_cands, same_iou, cross_iou)


def _fuse_refiner_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_apply_stage2() -> None:
    proto = json.loads(R57_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    wbf_iou = float(proto["nms_params"]["wbf_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    u8 = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(proto["cached_files"]["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seen = set()
    for src, lst in (("u8", u8), ("z", zn)):
        for c in lst:
            if c["key"] in seen:
                continue
            seen.add(c["key"])
            cc = dict(c)
            cc["src"] = src
            by_sc.setdefault((c["suite"], c["case_id"]), []).append(cc)

    r50_u8_p1a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p1b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    r54_p1a = json.loads(pathlib.Path(proto["cached_files"]["r54_armA_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p1b = json.loads(pathlib.Path(proto["cached_files"]["r54_armB_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2a = json.loads(pathlib.Path(proto["cached_files"]["r54_armA_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2b = json.loads(pathlib.Path(proto["cached_files"]["r54_armB_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads((RAW_DIR / "stage1_qwen3_r57_ver384_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, ver_mode: str) -> Dict[str, Any]:
        p57 = r57_ver[rk]["tta4"]["probs"]
        if ver_mode == "v384":
            pm = p57
        else:
            p55 = r55_ver[rk]["tta4"]["probs"]
            if rk in r54_ver:
                p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
            elif rk in z_ver:
                p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
            else:
                p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
            if ver_mode == "ens8":
                pm = {cn: 0.25 * (p49[cn] + p52[cn] + p55[cn] + p57[cn]) for cn in CLASS_NAMES}
            elif ver_mode == "ens8hr":
                pm = {cn: 0.20 * p49[cn] + 0.25 * p52[cn] + 0.20 * p55[cn] + 0.35 * p57[cn] for cn in CLASS_NAMES}
            elif ver_mode == "ens6dom":
                pm = {cn: (p49[cn] + p52[cn] + p57[cn]) / 3.0 for cn in CLASS_NAMES}
            else:
                raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    def _get_p2_boxes(c: Dict[str, Any]) -> List[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        out: List[List[float]] = []
        if c["src"] == "u8":
            r50_1 = _fuse_refiner_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_refiner_pair(r50_u8_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_u8_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        else:
            r50_1 = _fuse_refiner_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_refiner_pair(r50_z_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_z_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        r54_1 = _fuse_refiner_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r54_2 = _fuse_refiner_pair(r54_p2a[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], r54_p2b[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], agree_iou) if (r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < p2_shift_iou) else None
        for b in (r50_2 if r50_2 is not None else r50_1, r54_2 if r54_2 is not None else r54_1):
            if b is not None and b not in out:
                out.append(b)
        return out

    # (tname, ver_mode, scope, fusion, u8_th, z_th)
    configs = [
        ("r57_v384_u8_p55", "v384", "u8", "nms", 0.55, 0.55),
        ("r57_v384_u10_a70", "v384", "u10", "nms", 0.55, 0.70),
        ("r57_v384_u10_p50_a65", "v384", "u10", "nms", 0.50, 0.65),
        ("r57_ens8_u8_p55", "ens8", "u8", "nms", 0.55, 0.55),
        ("r57_ens8_u8_p52", "ens8", "u8", "nms", 0.52, 0.52),
        ("r57_ens8_u10_a70", "ens8", "u10", "nms", 0.55, 0.70),
        ("r57_ens8_u10_p52_a68", "ens8", "u10", "nms", 0.52, 0.68),
        ("r57_ens8hr_u8_p55", "ens8hr", "u8", "nms", 0.55, 0.55),
        ("r57_ens8hr_u10_a70", "ens8hr", "u10", "nms", 0.55, 0.70),
        ("r57_ens8hr_u10_wbf_a70", "ens8hr", "u10", "wbf", 0.55, 0.70),
        ("r57_ens6dom_u8_p55", "ens6dom", "u8", "nms", 0.55, 0.55),
        ("r57_ens6dom_u10_a70", "ens6dom", "u10", "nms", 0.55, 0.70),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, ver_m, scope, fusion, u8_th, z_th in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r57_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for ln in tmpl_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = copy.deepcopy(json.loads(ln))
                    row["target"] = tname
                    if row["task"] == "six_class":
                        cid = row["case_id"]
                        scored_cands: List[Dict[str, Any]] = []
                        for c in by_sc.get((sname, cid), []):
                            if scope == "u8" and c["src"] != "u8":
                                continue
                            th = u8_th if c["src"] == "u8" else z_th
                            for bb in _get_p2_boxes(c):
                                sc = _score_box(_box_key(sname, cid, bb), ver_m)
                                if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})

                        fused = _wbf_scored(scored_cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R57_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "rescore_384_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "rescore_384_tta4":
        do_rescore_384_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
