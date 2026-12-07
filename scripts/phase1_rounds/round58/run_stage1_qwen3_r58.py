"""Phase 1 Round 58: 384x384 (144-Token) Recall-First Refiner v3 + 6-Refiner x 8-Verifier Grand Pipeline."""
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
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS, R57_SCRIPTS, R58_SCRIPTS):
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
from build_phase1_round57_protocol import render_redbox_crop_384 as render_r57_crop  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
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
R58_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round58-20261129\phase1_round58_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129")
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
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}

ARM_A_R58 = "armA_r58_ref384_vis_s60"
ARM_B_R58 = "armB_r58_ref384_vis_s61"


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


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, (p, key) in SUITE_INPUTS.items():
        obj = json.loads(p.read_text(encoding="utf-8"))
        for c in obj[key]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def do_train(arm: str) -> None:
    proto = json.loads(R58_PROTO.read_text(encoding="utf-8"))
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

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(0)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, quantization_config=bnb_cfg, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    base_model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=arm_cfg["target_modules"],
    )
    model = get_peft_model(base_model, peft_cfg)
    base_fp_before = base_weight_fingerprint(model)

    vis_hook_handles = []
    pe_mod = model.base_model.model.model.visual.patch_embed
    def _vis_req_grad_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out
    vis_hook_handles.append(pe_mod.register_forward_hook(_vis_req_grad_hook))

    lora_params = [p for p in model.parameters() if p.requires_grad]
    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis, f"Expected {2 * exp_vis} vis lora params ({exp_vis} modules), got {len(vis_lora_params)}"
    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))

    optimizer = bnb.optim.AdamW8bit(lora_params, lr=peak_lr, weight_decay=0.01)
    total_updates = len(records) // ga
    assert total_updates == 400

    t0 = time.perf_counter()
    mlosses: List[float] = []
    vis_nonzero_grads_step1 = 0
    saved_ckpts: Dict[str, Any] = {}
    model.train()

    for u in range(1, total_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_u = peak_lr * (u / warmup) if u <= warmup else min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_u

        acc_loss = 0.0
        for g in range(ga):
            rec = records[(u - 1) * ga + g]
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], REFINER_PROMPT, rec["target_text"])
            assert enc["merged_visual_tokens"] == 144 and enc["eos_supervised"] is True, f"Unexpected enc: {enc['merged_visual_tokens']}"
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            labels = enc["labels"].to("cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                valid = shift_labels != -100
                sel_logits = shift_logits[valid].float()
                sel_labels = shift_labels[valid]
                loss = F.cross_entropy(sel_logits, sel_labels) / float(ga)
            loss.backward()
            acc_loss += float(loss.item())
            del out, shift_logits, shift_labels, valid, sel_logits, sel_labels, loss, dev, labels, enc
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(1 for _, p in vis_lora_params if p.grad is not None and p.grad.detach().abs().max().item() > 0.0)
            assert vis_nonzero_grads_step1 >= exp_vis, f"vis_nonzero_grads_step1={vis_nonzero_grads_step1} < {exp_vis}"
            print(f"[R58_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (80, 160, 240, 320, 400):
            print(f"[QWEN3_R58_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for h in vis_hook_handles:
        h.remove()

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r58_{arm}_step400"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts["step_400"] = {
        "step": 400, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r58_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R58_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro400={fro} vis_fro={vis_fro}", flush=True)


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


def _run_refiner_on_items(
    arm: str,
    ckpt: Dict[str, str],
    items: List[Tuple[str, str, str, List[float]]],
    cp: Dict[str, Any],
    tag: str,
) -> Tuple[Dict[str, Any], int, int, float]:
    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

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

    def _gen_batch(crops: List[Image.Image]) -> List[str]:
        msgs_list = [
            [{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": REFINER_PROMPT}]}]
            for c in crops
        ]
        txts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        inputs = processor(text=txts, images=crops, padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 144 * len(crops)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        res = [processor.decode(out_ids[j, in_len:].tolist(), skip_special_tokens=True) for j in range(len(crops))]
        del inputs, out_ids
        return res

    # Parity check bs=4 vs bs=1
    bs = 4
    if len(items) >= 4:
        pcrops = []
        for _, sname, cid, bb in items[:4]:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, _, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0, apply_photo_aug=False
            )
            pcrops.append(crop)
        try:
            b4 = _gen_batch(pcrops)
            b1 = [_gen_batch([c])[0] for c in pcrops]
            if b4 != b1:
                bs = 1
                print(f"[R58_{tag}_{arm}] bs=4 parity mismatch -> fallback bs=1", flush=True)
            else:
                print(f"[R58_{tag}_{arm}] bs=4 parity=4/4 exact", flush=True)
        except Exception as exc:
            bs = 1
            print(f"[R58_{tag}_{arm}] bs=4 error ({exc}) -> fallback bs=1", flush=True)
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    refined: Dict[str, Any] = {}
    valid_cnt, none_cnt = 0, 0

    for start in range(0, len(items), bs):
        chunk = items[start : start + bs]
        crops, metas = [], []
        for _, sname, cid, bb in chunk:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, meta, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0, apply_photo_aug=False
            )
            crops.append(crop)
            metas.append(meta)

        try:
            raws = _gen_batch(crops)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = 1
            raws = [_gen_batch([c])[0] for c in crops]

        for (k, sname, cid, orig_bb), meta, raw in zip(chunk, metas, raws):
            lbl, box_1000 = _parse_refiner_json(raw)
            if lbl in VALID_CLASSES and box_1000 is not None:
                rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + box_1000[0] * meta["cw"] / 1000.0))
                ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + box_1000[1] * meta["ch"] / 1000.0))
                rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + box_1000[2] * meta["cw"] / 1000.0))
                ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + box_1000[3] * meta["ch"] / 1000.0))
                if rx2 - rx1 >= 3.0 and ry2 - ry1 >= 3.0:
                    rbox = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]
                    valid_cnt += 1
                    refined[k] = {"suite": sname, "case_id": cid, "orig_bbox_xyxy": orig_bb, "label": lbl, "refined_bbox_xyxy": rbox, "raw": raw}
                    continue
            if lbl == "none":
                none_cnt += 1
            refined[k] = {"suite": sname, "case_id": cid, "orig_bbox_xyxy": orig_bb, "label": lbl, "refined_bbox_xyxy": None, "raw": raw}

        done = min(len(items), start + bs)
        if done % 300 < bs or done == len(items):
            print(f"[R58_{tag}_{arm}] {done}/{len(items)} valid={valid_cnt} none={none_cnt} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    del model, base_model
    torch.cuda.empty_cache()
    return refined, valid_cnt, none_cnt, wall_s


def _fuse_refiner_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_refine_p1(arm: str) -> None:
    proto = json.loads(R58_PROTO.read_text(encoding="utf-8"))
    rec = json.loads((RAW_DIR / f"stage1_qwen3_r58_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_400"]
    u10 = json.loads(pathlib.Path(proto["union10_candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    items = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"]) for c in u10]
    refined, valid_cnt, none_cnt, wall_s = _run_refiner_on_items(arm, ckpt, items, proto["crop_params"], "P1")
    out_p = RAW_DIR / f"stage1_qwen3_r58_{arm}_p1_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "total": len(items), "valid": valid_cnt, "none": none_cnt, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R58_REFINE_P1_{arm.upper()}_OK total={len(items)} valid={valid_cnt} none={none_cnt} wall_s={wall_s}", flush=True)


def do_refine_p2(arm: str) -> None:
    proto = json.loads(R58_PROTO.read_text(encoding="utf-8"))
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    rec = json.loads((RAW_DIR / f"stage1_qwen3_r58_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_400"]

    u10 = json.loads(pathlib.Path(proto["union10_candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_A_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_B_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]

    items_map: Dict[str, Tuple[str, str, str, List[float]]] = {}
    for c in u10:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        ba = p1a[k]["refined_bbox_xyxy"]
        bb = p1b[k]["refined_bbox_xyxy"]
        fused = _fuse_refiner_pair(ba, bb, agree_iou)
        if fused is not None and _iou(c["bbox_xyxy"], fused) < p2_shift_iou:
            rk = _box_key(sname, cid, fused)
            if rk not in items_map:
                items_map[rk] = (rk, sname, cid, fused)

    items = [items_map[k] for k in sorted(items_map.keys())]
    refined, valid_cnt, none_cnt, wall_s = _run_refiner_on_items(arm, ckpt, items, proto["crop_params"], "P2")
    out_p = RAW_DIR / f"stage1_qwen3_r58_{arm}_p2_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "total": len(items), "valid": valid_cnt, "none": none_cnt, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R58_REFINE_P2_{arm.upper()}_OK total={len(items)} valid={valid_cnt} none={none_cnt} wall_s={wall_s}", flush=True)


def do_rescore_ver8_tta4() -> None:
    proto = json.loads(R58_PROTO.read_text(encoding="utf-8"))
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    u10 = json.loads(pathlib.Path(proto["union10_candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_A_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_B_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p2a = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_A_R58}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    p2b = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_B_R58}_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    new_boxes: Dict[str, Tuple[str, str, List[float]]] = {}
    for c in u10:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        f1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        f2 = _fuse_refiner_pair(p2a[_box_key(sname, cid, f1)]["refined_bbox_xyxy"], p2b[_box_key(sname, cid, f1)]["refined_bbox_xyxy"], agree_iou) if (f1 is not None and _iou(c["bbox_xyxy"], f1) < p2_shift_iou) else None
        fb = f2 if f2 is not None else f1
        if fb is not None:
            rk = _box_key(sname, cid, fb)
            if rk not in r57_ver and rk not in new_boxes:
                new_boxes[rk] = (sname, cid, fb)

    box_list = [(rk, *new_boxes[rk]) for rk in sorted(new_boxes.keys())]
    print(f"[R58_RESCORE_VER8] unique_new_boxes={len(box_list)}", flush=True)

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    ver_specs = [
        ("r49A", proto["verifiers"]["armA_r49_cropver_llm"], 256),
        ("r49B", proto["verifiers"]["armB_r49_cropver_vis_llm"], 256),
        ("r52A", proto["verifiers"]["armA_r52_ver2_vis_s52"], 256),
        ("r52B", proto["verifiers"]["armB_r52_ver2_vis_s53"], 256),
        ("r55A", proto["verifiers"]["armA_r55_ver3_vis_s56"], 256),
        ("r55B", proto["verifiers"]["armB_r55_ver3_vis_s57"], 256),
        ("r57A", proto["verifiers"]["armA_r57_ver384_vis_s58"], 384),
        ("r57B", proto["verifiers"]["armB_r57_ver384_vis_s59"], 384),
    ]

    t0 = time.perf_counter()
    per_ver_t4: Dict[str, Dict[str, Dict[str, float]]] = {}
    for vname, ckpt, res in ver_specs:
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        exp_tok = 64 if res == 256 else 144
        vt4: Dict[str, Dict[str, float]] = {}
        for i, (rk, sname, cid, bb) in enumerate(box_list, start=1):
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                if res == 256:
                    crop = render_r49_crop(im, bb, out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=rot_k)
                else:
                    crop = render_r57_crop(im, bb, out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=rot_k, apply_aug=False)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": R49_CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == exp_tok
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            vt4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 250 == 0 or i == len(box_list):
                print(f"[R58_VER8_{vname}] {i}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_ver_t4[vname] = vt4
        del model, base_model
        torch.cuda.empty_cache()

    scores_out: Dict[str, Any] = {}
    for rk, _, _, _ in box_list:
        def _avg2(k1: str, k2: str) -> Dict[str, Any]:
            pm = {cn: round(0.5 * (per_ver_t4[k1][rk][cn] + per_ver_t4[k2][rk][cn]), 5) for cn in CLASS_NAMES}
            bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
            return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}
        scores_out[rk] = {
            "r49_tta4": _avg2("r49A", "r49B"),
            "r52_tta4": _avg2("r52A", "r52B"),
            "r55_tta4": _avg2("r55A", "r55B"),
            "r57_tta4": _avg2("r57A", "r57B"),
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r58_ver8_tta4.json"
    out_p.write_text(json.dumps({"unique_new_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R58_RESCORE_VER8_OK unique_new_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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


def do_apply_stage2() -> None:
    proto = json.loads(R58_PROTO.read_text(encoding="utf-8"))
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

    r58_p1a = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_A_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p1b = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_B_R58}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p2a = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_A_R58}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p2b = json.loads((RAW_DIR / f"stage1_qwen3_r58_{ARM_B_R58}_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads((RAW_DIR / "stage1_qwen3_r58_ver8_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, ver_mode: str) -> Dict[str, Any]:
        if rk in r58_ver:
            rec = r58_ver[rk]
            p49 = rec["r49_tta4"]["probs"]
            p52 = rec["r52_tta4"]["probs"]
            p55 = rec["r55_tta4"]["probs"]
            p57 = rec["r57_tta4"]["probs"]
        else:
            p57 = r57_ver[rk]["tta4"]["probs"]
            p55 = r55_ver[rk]["tta4"]["probs"]
            if rk in r54_ver:
                p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
            elif rk in z_ver:
                p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
            else:
                p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]

        if ver_mode == "ens6":
            pm = {cn: (p49[cn] + p52[cn] + p55[cn]) / 3.0 for cn in CLASS_NAMES}
        elif ver_mode == "ens8":
            pm = {cn: 0.25 * (p49[cn] + p52[cn] + p55[cn] + p57[cn]) for cn in CLASS_NAMES}
        else:
            raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    def _get_p2_boxes(c: Dict[str, Any], ref_mode: str) -> List[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        out: List[List[float]] = []

        r58_1 = _fuse_refiner_pair(r58_p1a[k]["refined_bbox_xyxy"], r58_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r58_2 = _fuse_refiner_pair(r58_p2a[_box_key(sname, cid, r58_1)]["refined_bbox_xyxy"], r58_p2b[_box_key(sname, cid, r58_1)]["refined_bbox_xyxy"], agree_iou) if (r58_1 is not None and _iou(c["bbox_xyxy"], r58_1) < p2_shift_iou) else None
        b58 = r58_2 if r58_2 is not None else r58_1

        if ref_mode == "r58":
            if b58 is not None:
                out.append(b58)
            return out

        if c["src"] == "u8":
            r50_1 = _fuse_refiner_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_refiner_pair(r50_u8_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_u8_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        else:
            r50_1 = _fuse_refiner_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_refiner_pair(r50_z_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_z_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        r54_1 = _fuse_refiner_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r54_2 = _fuse_refiner_pair(r54_p2a[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], r54_p2b[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], agree_iou) if (r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < p2_shift_iou) else None
        for b in (r50_2 if r50_2 is not None else r50_1, r54_2 if r54_2 is not None else r54_1, b58):
            if b is not None and b not in out:
                out.append(b)
        return out

    # (tname, ref_mode, ver_mode, scope, fusion, u8_th, z_th)
    configs = [
        ("r58_ref384_u8_ens6_p55", "r58", "ens6", "u8", "nms", 0.55, 0.55),
        ("r58_ref384_u10_ens6_a70", "r58", "ens6", "u10", "nms", 0.55, 0.70),
        ("r58_ref384_u8_ens8_p55", "r58", "ens8", "u8", "nms", 0.55, 0.55),
        ("r58_ref384_u10_ens8_a70", "r58", "ens8", "u10", "nms", 0.55, 0.70),
        ("r58_grand6x6_u8_p55", "grand6", "ens6", "u8", "nms", 0.55, 0.55),
        ("r58_grand6x6_u10_a70", "grand6", "ens6", "u10", "nms", 0.55, 0.70),
        ("r58_grand6x8_u8_p55", "grand6", "ens8", "u8", "nms", 0.55, 0.55),
        ("r58_grand6x8_u8_p52", "grand6", "ens8", "u8", "nms", 0.52, 0.52),
        ("r58_grand6x8_u10_a70", "grand6", "ens8", "u10", "nms", 0.55, 0.70),
        ("r58_grand6x8_u10_p52_a68", "grand6", "ens8", "u10", "nms", 0.52, 0.68),
        ("r58_grand6x8_u8_wbf_p55", "grand6", "ens8", "u8", "wbf", 0.55, 0.55),
        ("r58_grand6x8_u10_wbf_a70", "grand6", "ens8", "u10", "wbf", 0.55, 0.70),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, ref_mode, ver_mode, scope, fusion, u8_th, z_th in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for c in by_sc.get((sname, cid), []):
                        if scope == "u8" and c["src"] != "u8":
                            continue
                        th = u8_th if c["src"] == "u8" else z_th
                        for fb in _get_p2_boxes(c, ref_mode):
                            sc = _score_box(_box_key(sname, cid, fb), ver_mode)
                            if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                cands.append({"label": sc["best_cls"], "bbox_xyxy": fb, "score": sc["best_p"]})
                    kept = _wbf_scored(cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r58_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R58_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r58_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R58_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("train", "refine_p1", "refine_p2"):
        sp = sub.add_parser(c)
        sp.add_argument("--arm", required=True)
    sub.add_parser("rescore_ver8_tta4")
    sub.add_parser("apply_stage2")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "refine_p1":
        do_refine_p1(args.arm)
    elif args.cmd == "refine_p2":
        do_refine_p2(args.arm)
    elif args.cmd == "rescore_ver8_tta4":
        do_rescore_ver8_tta4()
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
