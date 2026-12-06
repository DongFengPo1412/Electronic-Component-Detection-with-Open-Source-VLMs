"""Phase 1 Round 50: Pure-VLM Stage-2 Joint Coordinate Refiner + Reclassifier."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import re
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
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import render_refiner_crop  # noqa: E402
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
R50_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round50-20261129\phase1_round50_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

REFINER_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. If a real SMD component "
    "(capacitor, resistor, inductor, transistor, diode, or ic) is centered or partially inside the red box, "
    "output its exact tight bounding box in [0,1000] crop coordinates and true class as JSON: "
    '{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}. '
    'If the red box contains only background, via, trace, silkscreen, or no valid component, output: {"label": "none"}.'
)
VALID_CLASSES = {"capacitor", "resistor", "inductor", "transistor", "diode", "ic"}

R49_CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
R49_CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
R49_CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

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


def do_train(arm: str) -> None:
    proto = json.loads(R50_PROTO.read_text(encoding="utf-8"))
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
    assert len(records) == 1500 and len(records) % ga == 0
    total_updates = len(records) // ga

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
            enc = encode_qwen3_sft_sample(processor, rec["crop_path"], REFINER_PROMPT, rec["target_text"])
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
        if u in (75, 150, 225, 300, 375):
            print(f"[QWEN3_R50_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f}", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r50_{arm}_step375"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts["step_375"] = {
        "step": 375, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r50_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R50_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro375={fro} vis_fro={vis_fro}", flush=True)


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _parse_refiner_json(raw: str) -> Tuple[str, Optional[List[int]]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        lbl = str(obj.get("label", "")).strip().lower()
        if lbl == "none":
            return "none", None
        bb = obj.get("bbox_2d")
        if lbl in VALID_CLASSES and isinstance(bb, list) and len(bb) == 4:
            vals = [int(round(float(v))) for v in bb]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    except Exception:
        pass
    m_lbl = re.search(r'"label"\s*:\s*"([a-z]+)"', txt)
    if m_lbl:
        lbl = m_lbl.group(1)
        if lbl == "none":
            return "none", None
        m_bb = re.search(r'"bbox_2d"\s*:\s*\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]', txt)
        if lbl in VALID_CLASSES and m_bb:
            vals = [int(m_bb.group(i)) for i in range(1, 5)]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    return "malformed", None


def do_refine_crops(arm: str) -> None:
    proto = json.loads(R50_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    rec = json.loads((RAW_DIR / f"stage1_qwen3_r50_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_375"]

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=40, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    img_path_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            img_path_map[(sname, c["case_id"])] = c["image_path"]

    unique_items: Dict[str, Tuple[str, str, List[float]]] = {}
    for _, info in proto["stage1_files"].items():
        p = pathlib.Path(info["path"])
        assert sha256_file(p) == info["sha256"]
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["task"] != "six_class":
                continue
            for b in r["predictions_in_scope"]:
                bb = [float(v) for v in b["bbox_xyxy"]]
                k = _box_key(r["suite"], r["case_id"], bb)
                if k not in unique_items:
                    unique_items[k] = (r["suite"], r["case_id"], bb)

    t0 = time.perf_counter()
    img_cache: Dict[str, Image.Image] = {}
    refined: Dict[str, Any] = {}
    valid_refined = 0

    for i, (k, (sname, cid, bb)) in enumerate(unique_items.items(), start=1):
        ip = img_path_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        crop, meta, _ = render_refiner_crop(
            img_cache[ip], bb, None, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": REFINER_PROMPT}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 64

        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        toks = out_ids[0, inputs["input_ids"].shape[1]:].tolist()
        raw = processor.decode(toks, skip_special_tokens=True)
        lbl, bb1000 = _parse_refiner_json(raw)

        ref_bb: Optional[List[float]] = None
        if bb1000 is not None:
            ox1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + bb1000[0] * meta["cw"] / 1000.0))
            oy1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + bb1000[1] * meta["ch"] / 1000.0))
            ox2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + bb1000[2] * meta["cw"] / 1000.0))
            oy2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + bb1000[3] * meta["ch"] / 1000.0))
            if (ox2 - ox1) >= 4.0 and (oy2 - oy1) >= 4.0:
                ref_bb = [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)]
                valid_refined += 1

        refined[k] = {"label": lbl if ref_bb is not None else "none", "refined_bbox_xyxy": ref_bb, "raw": raw}
        if i % 250 == 0 or i == len(unique_items):
            print(f"[REFINE_{arm}] {i}/{len(unique_items)} valid={valid_refined} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / f"stage1_qwen3_r50_{arm}_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_boxes": len(refined), "valid_refined": valid_refined, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R50_REFINE_{arm.upper()}_OK unique_boxes={len(refined)} valid_refined={valid_refined} wall_s={wall_s}", flush=True)


def do_rescore_refined() -> None:
    proto = json.loads(R50_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    check_dual_vram_gate()

    ra = json.loads((RAW_DIR / "stage1_qwen3_r50_armA_r50_refiner_vis_s50_refined.json").read_text(encoding="utf-8"))["refined"]
    rb = json.loads((RAW_DIR / "stage1_qwen3_r50_armB_r50_refiner_vis_s51_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_ref: Dict[str, Tuple[str, str, List[float]]] = {}
    for k, va in ra.items():
        vb = rb[k]
        sname, cid, _ = k.split("|", 2)
        ba, bb = va["refined_bbox_xyxy"], vb["refined_bbox_xyxy"]
        cands = []
        if ba is not None:
            cands.append(ba)
        if bb is not None:
            cands.append(bb)
        if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
            cands.append([round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)])
        for b in cands:
            rk = _box_key(sname, cid, b)
            if rk not in unique_ref:
                unique_ref[rk] = (sname, cid, b)

    img_path_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            img_path_map[(sname, c["case_id"])] = c["image_path"]

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    img_cache: Dict[str, Image.Image] = {}
    scores_by_arm: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()

    for arm_name, ckpt in proto["r49_verifiers"].items():
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(R49_CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        arm_sc: Dict[str, Any] = {}
        for rk, (sname, cid, bb) in unique_ref.items():
            ip = img_path_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop = render_r49_crop(
                img_cache[ip], bb, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": R49_CROP_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 64
            with torch.inference_mode():
                logits = model(**inputs).logits[0, -1, tok_ids].float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            arm_sc[rk] = {c: round(float(pv), 5) for c, pv in zip(R49_CLASS_NAMES, probs)}
        scores_by_arm[arm_name] = arm_sc
        del model, base_model
        torch.cuda.empty_cache()

    ens2_scores: Dict[str, Any] = {}
    a_sc = scores_by_arm["armA_r49_cropver_llm"]
    b_sc = scores_by_arm["armB_r49_cropver_vis_llm"]
    for rk in unique_ref:
        pmap = {c: round(0.5 * (a_sc[rk][c] + b_sc[rk][c]), 5) for c in R49_CLASS_NAMES}
        best_c = max(R49_CLASS_NAMES, key=lambda c: pmap[c])
        ens2_scores[rk] = {"probs": pmap, "best_cls": best_c, "best_p": pmap[best_c]}

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r50_r49ver_on_refined.json"
    out_p.write_text(json.dumps({"unique_refined": len(ens2_scores), "wall_seconds": wall_s, "scores": ens2_scores}), encoding="utf-8")
    print(f"QWEN3_R50_RESCORE_OK unique_refined={len(ens2_scores)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R50_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])

    ra = json.loads((RAW_DIR / "stage1_qwen3_r50_armA_r50_refiner_vis_s50_refined.json").read_text(encoding="utf-8"))["refined"]
    rb = json.loads((RAW_DIR / "stage1_qwen3_r50_armB_r50_refiner_vis_s51_refined.json").read_text(encoding="utf-8"))["refined"]
    r49_sc = json.loads((RAW_DIR / "stage1_qwen3_r50_r49ver_on_refined.json").read_text(encoding="utf-8"))["scores"]

    configs = [
        ("r50_ms6c2_refA", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refA"),
        ("r50_ms6c2_refB", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refB"),
        ("r50_ms6c2_refEns_agree", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refAgree"),
        ("r50_ms6c2_refEns_r49ver", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refEns_r49ver"),
        ("r50_ms6c2_refAgree_r49ver", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refAgree_r49ver"),
        ("r50_quad_refEns_r49ver", "r45_ens3_quad448_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refEns_r49ver"),
        ("r50_quad_refAgree_r49ver", "r45_ens3_quad448_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refAgree_r49ver"),
        ("r50_router_refEns_r49ver", "r45_ms_scale_router", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refEns_r49ver"),
        ("r50_ens3ce_refEns_r49ver", "r44_ens3_ce_tok768_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), "refEns_r49ver"),
        ("r50_r43e4c2_refEns_r49ver", "r43_ens4_tok768_cons2", ("fics_dev6", "nat6"), "refEns_r49ver"),
    ]

    for tname, pool_pref, suites, mode in configs:
        for sname in suites:
            in_p = pathlib.Path(proto["stage1_files"][f"{pool_pref}_{sname}"]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r50_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for ln in in_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = copy.deepcopy(json.loads(ln))
                    r["target"] = tname
                    if r["task"] == "six_class":
                        cands = []
                        for b in r["predictions_in_scope"]:
                            bb = [float(v) for v in b["bbox_xyxy"]]
                            k = _box_key(sname, r["case_id"], bb)
                            va, vb = ra[k], rb[k]
                            ba, bb_ref = va["refined_bbox_xyxy"], vb["refined_bbox_xyxy"]
                            if mode == "refA":
                                if ba is not None:
                                    cands.append({"label": va["label"], "bbox_xyxy": ba, "score": 1.0})
                            elif mode == "refB":
                                if bb_ref is not None:
                                    cands.append({"label": vb["label"], "bbox_xyxy": bb_ref, "score": 1.0})
                            elif mode == "refAgree":
                                if ba is not None and bb_ref is not None and _iou(ba, bb_ref) >= agree_iou:
                                    avg_b = [round(0.5 * (ba[j] + bb_ref[j]), 2) for j in range(4)]
                                    cands.append({"label": vb["label"], "bbox_xyxy": avg_b, "score": 1.0})
                            elif mode == "refEns_r49ver":
                                chosen = None
                                if ba is not None and bb_ref is not None and _iou(ba, bb_ref) >= agree_iou:
                                    chosen = [round(0.5 * (ba[j] + bb_ref[j]), 2) for j in range(4)]
                                elif bb_ref is not None:
                                    chosen = bb_ref
                                elif ba is not None:
                                    chosen = ba
                                if chosen is not None:
                                    sc = r49_sc[_box_key(sname, r["case_id"], chosen)]
                                    if sc["best_cls"] != "none":
                                        cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                            elif mode == "refAgree_r49ver":
                                if ba is not None and bb_ref is not None and _iou(ba, bb_ref) >= agree_iou:
                                    chosen = [round(0.5 * (ba[j] + bb_ref[j]), 2) for j in range(4)]
                                    sc = r49_sc[_box_key(sname, r["case_id"], chosen)]
                                    if sc["best_cls"] != "none":
                                        cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                        fused = _greedy_nms_scored(cands, same_iou, cross_iou)
                        r["predictions_in_scope"] = fused
                        r["duplicate_count"] = count_duplicates(fused)
                        r["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            r["merged_visual_tokens"] = 576
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    print("R50_APPLY_STAGE2_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "refine_crops", "rescore_refined", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "refine_crops":
        do_refine_crops(args.arg)
    elif args.cmd == "rescore_refined":
        do_rescore_refined()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
