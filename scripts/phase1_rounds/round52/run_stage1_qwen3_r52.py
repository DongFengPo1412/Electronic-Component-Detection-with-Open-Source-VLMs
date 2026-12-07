"""Phase 1 Round 52: Domain-Generalized Stage-2 Verifier v2 + 4-Verifier Grand Ensemble."""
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
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS):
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
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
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
R52_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round52-20261129\phase1_round52_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129")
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


def _parse_key(k: str) -> Tuple[str, str, List[float]]:
    sname, cid, coords = k.split("|", 2)
    return sname, cid, [float(v) for v in coords.split(",")]


def _fuse_refiner_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_train(arm: str) -> None:
    proto = json.loads(R52_PROTO.read_text(encoding="utf-8"))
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
            assert enc["merged_visual_tokens"] == 64 and enc["eos_supervised"] is True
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
            print(f"[QWEN3_R52_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r52_{arm}_step500"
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
        "arm": arm, "seed": seed, "merged_visual_tokens": 64, "train_crops": len(records),
        "expected_vis_modules": exp_vis, "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts,
    }
    (RAW_DIR / f"stage1_qwen3_r52_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R52_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro500={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_tta4() -> None:
    proto = json.loads(R52_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    check_dual_vram_gate()

    r49_tta_p = pathlib.Path(proto["r51_files"]["r51_r49ver_tta4"]["path"])
    assert sha256_file(r49_tta_p) == proto["r51_files"]["r51_r49ver_tta4"]["sha256"]
    box_keys = list(json.loads(r49_tta_p.read_text(encoding="utf-8"))["scores"].keys())

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    t0 = time.perf_counter()

    arm_names = ("armA_r52_ver2_vis_s52", "armB_r52_ver2_vis_s53")
    per_arm_rot0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_arm_tta4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm in arm_names:
        rec = json.loads((RAW_DIR / f"stage1_qwen3_r52_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_500"]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        a_r0: Dict[str, Dict[str, float]] = {}
        a_t4: Dict[str, Dict[str, float]] = {}

        for i, rk in enumerate(box_keys, start=1):
            sname, cid, bb = _parse_key(rk)
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]

            probs_list = []
            for rot_k in range(4):
                crop = render_r49_crop(
                    im, bb, out_size=int(cp["out_size"]),
                    context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k
                )
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 64
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})

            a_r0[rk] = probs_list[0]
            a_t4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 200 == 0 or i == len(box_keys):
                print(f"[R52_TTA4_{arm}] {i}/{len(box_keys)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        per_arm_rot0[arm] = a_r0
        per_arm_tta4[arm] = a_t4
        del model, base_model
        torch.cuda.empty_cache()

    a_n, b_n = arm_names
    scores_out: Dict[str, Any] = {}
    for rk in box_keys:
        pm_r0 = {cn: round(0.5 * (per_arm_rot0[a_n][rk][cn] + per_arm_rot0[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        pm_t4 = {cn: round(0.5 * (per_arm_tta4[a_n][rk][cn] + per_arm_tta4[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        bc_r0 = max(CLASS_NAMES, key=lambda cn: pm_r0[cn])
        bc_t4 = max(CLASS_NAMES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {
            "armA_rot0": {cn: round(per_arm_rot0[a_n][rk][cn], 5) for cn in CLASS_NAMES},
            "armB_rot0": {cn: round(per_arm_rot0[b_n][rk][cn], 5) for cn in CLASS_NAMES},
            "armA_tta4": {cn: round(per_arm_tta4[a_n][rk][cn], 5) for cn in CLASS_NAMES},
            "armB_tta4": {cn: round(per_arm_tta4[b_n][rk][cn], 5) for cn in CLASS_NAMES},
            "rot0": {"probs": pm_r0, "best_cls": bc_r0, "best_p": pm_r0[bc_r0]},
            "tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]},
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r52_ver2_tta4.json"
    out_p.write_text(json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R52_RESCORE_TTA4_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


def _greedy_nms_scored(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in ordered:
        bb = c["bbox_xyxy"]
        if any((_iou(bb, k["bbox_xyxy"]) >= (same_iou if c["label"] == k["label"] else cross_iou)) for k in kept):
            continue
        kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in bb]})
    return kept


def do_apply_stage2() -> None:
    proto = json.loads(R52_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    cands = json.loads(pathlib.Path(proto["r51_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads(pathlib.Path(proto["r51_files"]["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    p1b = json.loads(pathlib.Path(proto["r51_files"]["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    p2a = json.loads(pathlib.Path(proto["r51_files"]["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    p2b = json.loads(pathlib.Path(proto["r51_files"]["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r49_sc = json.loads(pathlib.Path(proto["r51_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r52_sc = json.loads((RAW_DIR / "stage1_qwen3_r52_ver2_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, mode: str) -> Dict[str, Any]:
        if mode == "r49_tta4":
            return r49_sc[rk]["tta4"]
        if mode == "r52_rot0":
            return r52_sc[rk]["rot0"]
        if mode == "r52_tta4":
            return r52_sc[rk]["tta4"]
        if mode == "ens4_5050_rot0":
            p49, p52 = r49_sc[rk]["rot0"]["probs"], r52_sc[rk]["rot0"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif mode == "ens4_5050_tta4":
            p49, p52 = r49_sc[rk]["tta4"]["probs"], r52_sc[rk]["tta4"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif mode == "ens4_3565_tta4":
            p49, p52 = r49_sc[rk]["tta4"]["probs"], r52_sc[rk]["tta4"]["probs"]
            pm = {cn: 0.35 * p49[cn] + 0.65 * p52[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in cands:
        by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)

    # (target_name, geom_mode, score_mode, use_fb60, min_p)
    configs = [
        ("r52_r49_p2_tta4_p55", "p2", "r49_tta4", False, 0.55),
        ("r52_v2_p1_rot0", "p1", "r52_rot0", False, 0.0),
        ("r52_v2_p1_tta4", "p1", "r52_tta4", False, 0.0),
        ("r52_v2_p2_tta4", "p2", "r52_tta4", False, 0.0),
        ("r52_v2_p2_fb60_tta4", "p2", "r52_tta4", True, 0.0),
        ("r52_v2_p2_tta4_p55", "p2", "r52_tta4", False, 0.55),
        ("r52_ens4_p1_rot0", "p1", "ens4_5050_rot0", False, 0.0),
        ("r52_ens4_p2_tta4", "p2", "ens4_5050_tta4", False, 0.0),
        ("r52_ens4_p2_fb60_tta4", "p2", "ens4_5050_tta4", True, 0.0),
        ("r52_ens4_p2_tta4_p55", "p2", "ens4_5050_tta4", False, 0.55),
        ("r52_ens4_p2_fb60_p55", "p2", "ens4_5050_tta4", True, 0.55),
        ("r52_ens4w_p2_tta4_p55", "p2", "ens4_3565_tta4", False, 0.55),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, gmode, smode, use_fb, min_p in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r52_{tname}_{sname}.jsonl"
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
                            k = c["key"]
                            ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
                            if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                                r1k = _box_key(sname, cid, ref1)
                                ref2 = _fuse_refiner_pair(p2a[r1k]["refined_bbox_xyxy"], p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                                chosen = ref2 if ref2 is not None else ref1
                            else:
                                chosen = ref1

                            if chosen is not None:
                                sc = _score_box(_box_key(sname, cid, chosen), smode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= min_p:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                            elif use_fb and c["votes"] >= 2 and k in r49_sc:
                                fb_mode = "ens4_5050_tta4" if smode.startswith("ens4") else ("r49_tta4" if smode == "r49_tta4" else "r52_tta4")
                                osc = _score_box(k, fb_mode)
                                if osc["best_cls"] != "none" and osc["best_p"] >= 0.60 and osc["best_p"] >= min_p:
                                    scored_cands.append({"label": osc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": osc["best_p"] * 0.90})

                        fused = _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R52_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "rescore_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "rescore_tta4":
        do_rescore_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
