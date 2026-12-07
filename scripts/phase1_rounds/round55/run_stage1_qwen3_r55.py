"""Phase 1 Round 55: Self-Mined Hard-Neg Verifier v3 + 6-Ver x 4-Ref Dual-Pool (P1+P2) & WBF."""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R40_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageEnhance  # noqa: E402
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
from run_stage1_qwen3_r40 import run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R55_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round55-20261129\phase1_round55_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129")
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

CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]
CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F", "none": "N",
}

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


def do_mine_hard_negs() -> None:
    proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))
    tiles = json.loads(pathlib.Path(proto["mine_tiles_manifest"]).read_text(encoding="utf-8"))["tiles"]
    check_dual_vram_gate()
    t0 = time.perf_counter()

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    r22_ckpt = proto["r22_ckpt"]
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    r22_model = load_verified_peft(base_model, r22_ckpt["dir"], r22_ckpt["weights_file"], r22_ckpt["weights_sha256"])
    assert isinstance(r22_model, PeftModel)
    r22_model.eval()
    torch.cuda.empty_cache()

    base_gen = r22_model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=512, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=24,
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    s1_by_tile: List[Tuple[Dict[str, Any], List[List[float]]]] = []
    tot_s1 = 0
    for idx, t in enumerate(tiles, start=1):
        with Image.open(t["tile_png_path"]) as im:
            rgb = im.convert("RGB")
        t_boxes, _, _, _, _, t_vis, _, _, _ = run_vlm_pass_any_res(
            r22_model, processor, rgb, t["prompt_text"], eos_set, gen_cfg, require_576=True
        )
        assert t_vis == 576
        bbs = [[round(float(v), 2) for v in b["bbox_xyxy"]] for b in t_boxes]
        s1_by_tile.append((t, bbs))
        tot_s1 += len(bbs)
        if idx % 16 == 0 or idx == len(tiles):
            print(f"[MINE_S1] {idx}/{len(tiles)} boxes={tot_s1} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del r22_model, base_model
    torch.cuda.empty_cache()

    # Load R54 Refiner v2 armA to refine all mined Stage-1 boxes
    ref_ckpt = proto["r54_armA_ckpt"]
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    ref_model = load_verified_peft(base_model, ref_ckpt["dir"], ref_ckpt["weights_file"], ref_ckpt["weights_sha256"])
    assert isinstance(ref_model, PeftModel)
    ref_model.eval()
    torch.cuda.empty_cache()

    ref_gen_cfg = GenerationConfig(
        max_new_tokens=40, do_sample=False, repetition_penalty=1.0,
        eos_token_id=ref_model.generation_config.eos_token_id,
        pad_token_id=ref_model.generation_config.pad_token_id,
        bos_token_id=ref_model.generation_config.bos_token_id,
    )

    mined_pos: List[Dict[str, Any]] = []
    mined_hard_nm: List[Dict[str, Any]] = []
    mined_hard_bg: List[Dict[str, Any]] = []

    for idx, (t, bbs) in enumerate(s1_by_tile, start=1):
        with Image.open(t["tile_png_path"]) as im:
            rgb = im.convert("RGB")
        gt_boxes = t["boxes"]
        for bb in bbs:
            # Classify Stage-1 box
            best_i = max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)
            if 0.12 <= best_i <= 0.45:
                mined_hard_nm.append({"tile_path": t["tile_png_path"], "bbox_xyxy": bb, "label": "none", "letter": "N", "kind": "mined_s1_nm"})
            elif best_i < 0.12:
                mined_hard_bg.append({"tile_path": t["tile_png_path"], "bbox_xyxy": bb, "label": "none", "letter": "N", "kind": "mined_s1_bg"})

            # Refine with R54 armA
            crop, meta, _ = render_refiner_crop(rgb, bb, None, out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=0)
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": REFINER_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 64
            with torch.inference_mode():
                out_ids = ref_model.generate(**inputs, generation_config=ref_gen_cfg, use_model_defaults=False)
            raw = processor.decode(out_ids[0, inputs["input_ids"].shape[1]:].tolist(), skip_special_tokens=True)
            _, bb1000 = _parse_refiner_json(raw)
            if bb1000 is not None:
                ox1 = max(0.0, min(768.0, meta["ix1"] + bb1000[0] * meta["cw"] / 1000.0))
                oy1 = max(0.0, min(768.0, meta["iy1"] + bb1000[1] * meta["ch"] / 1000.0))
                ox2 = max(0.0, min(768.0, meta["ix1"] + bb1000[2] * meta["cw"] / 1000.0))
                oy2 = max(0.0, min(768.0, meta["iy1"] + bb1000[3] * meta["ch"] / 1000.0))
                if (ox2 - ox1) >= 4.0 and (oy2 - oy1) >= 4.0:
                    rbb = [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)]
                    best_ri, best_g = 0.0, None
                    for g in gt_boxes:
                        iv = _iou(rbb, g["bbox_xyxy"])
                        if iv > best_ri:
                            best_ri, best_g = iv, g
                    if best_ri >= 0.55 and best_g is not None:
                        mined_pos.append({"tile_path": t["tile_png_path"], "bbox_xyxy": rbb, "label": best_g["label"], "letter": CLS_TO_LETTER[best_g["label"]], "kind": "mined_ref_pos"})
                    elif 0.12 <= best_ri <= 0.45:
                        mined_hard_nm.append({"tile_path": t["tile_png_path"], "bbox_xyxy": rbb, "label": "none", "letter": "N", "kind": "mined_ref_nm"})
                    elif best_ri < 0.12:
                        mined_hard_bg.append({"tile_path": t["tile_png_path"], "bbox_xyxy": rbb, "label": "none", "letter": "N", "kind": "mined_ref_bg"})

        if idx % 16 == 0 or idx == len(s1_by_tile):
            print(f"[MINE_REF] {idx}/{len(s1_by_tile)} pos={len(mined_pos)} nm={len(mined_hard_nm)} bg={len(mined_hard_bg)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = CACHE_DIR / "r55_mined_crops_meta.json"
    out_p.write_text(json.dumps({
        "wall_seconds": wall_s,
        "counts": {"pos": len(mined_pos), "hard_nm": len(mined_hard_nm), "hard_bg": len(mined_hard_bg)},
        "mined_pos": mined_pos, "mined_hard_nm": mined_hard_nm, "mined_hard_bg": mined_hard_bg,
    }, indent=2), encoding="utf-8")
    print(f"QWEN3_R55_MINE_OK pos={len(mined_pos)} hard_nm={len(mined_hard_nm)} hard_bg={len(mined_hard_bg)} wall_s={wall_s}", flush=True)


def render_redbox_crop_v3(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 256,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
    rng: Optional[random.Random] = None,
    apply_aug: bool = False,
) -> Image.Image:
    w_img, h_img = rgb.width, rgb.height
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = min(float(max(w_img, h_img)), max(max(bw, bh) * context_scale, min_crop_side))
    half = 0.5 * side
    ix1, iy1, ix2, iy2 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    cw, ch = max(1, ix2 - ix1), max(1, iy2 - iy1)

    canvas = Image.new("RGB", (cw, ch), (32, 32, 32))
    vx1, vy1 = max(0, ix1), max(0, iy1)
    vx2, vy2 = min(w_img, ix2), min(h_img, iy2)
    if vx2 > vx1 and vy2 > vy1:
        canvas.paste(rgb.crop((vx1, vy1, vx2, vy2)), (vx1 - ix1, vy1 - iy1))

    resized = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    if apply_aug and rng is not None and rng.random() < 0.80:
        resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.70, 1.32))
        resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.72, 1.32))
        resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.60, 1.40))
        resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.35, 1.40))
        arr = np.asarray(resized, dtype=np.float32)
        gains = np.array([rng.uniform(0.84, 1.16), rng.uniform(0.84, 1.16), rng.uniform(0.84, 1.16)], dtype=np.float32)
        resized = Image.fromarray(np.clip(arr * gains, 0.0, 255.0).astype(np.uint8))
        if rng.random() < 0.50:
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(48, 92))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")

    rx1 = max(1, min(out_size - 2, int(round((x1 - ix1) * out_size / float(cw)))))
    ry1 = max(1, min(out_size - 2, int(round((y1 - iy1) * out_size / float(ch)))))
    rx2 = max(rx1 + 2, min(out_size - 2, int(round((x2 - ix1) * out_size / float(cw)))))
    ry2 = max(ry1 + 2, min(out_size - 2, int(round((y2 - iy1) * out_size / float(ch)))))
    ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=(255, 32, 32), width=2)

    for _ in range(rot_k % 4):
        resized = resized.transpose(Image.Transpose.ROTATE_90)
    return resized


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def do_build_datasets() -> None:
    proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))
    steps = json.loads(pathlib.Path(proto["schedule"]["path"]).read_text(encoding="utf-8"))["steps"]
    mined = json.loads((CACHE_DIR / "r55_mined_crops_meta.json").read_text(encoding="utf-8"))

    six_tiles: Dict[str, Dict[str, Any]] = {}
    emp_tiles: List[str] = []
    for st in steps:
        for ms in st["micro_steps"]:
            p = ms["tile_png_path"]
            if ms["category"] == "six" and p not in six_tiles:
                boxes = []
                for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                    x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                    boxes.append({"label": m.group(5), "bbox_xyxy": [x1, y1, x2, y2]})
                six_tiles[p] = {"tile_path": p, "boxes": boxes}
            elif ms["category"] == "empty" and p not in emp_tiles:
                emp_tiles.append(p)
    six_list = list(six_tiles.values())

    img_cache: Dict[str, Image.Image] = {}
    summary: Dict[str, Any] = {}

    for arm_name, arm_cfg in proto["arms"].items():
        seed = int(arm_cfg["seed"])
        rng = random.Random(seed)
        crops_dir = CACHE_DIR / f"crops_train_s{seed}"
        crops_dir.mkdir(parents=True, exist_ok=True)

        samples: List[Dict[str, Any]] = []
        # 1) Mined positives (up to 300)
        mp_pool = list(mined["mined_pos"])
        rng.shuffle(mp_pool)
        used_mp = mp_pool[: min(300, len(mp_pool))]
        for x in used_mp:
            samples.append({**x, "rot_k": rng.randint(0, 3)})

        # 2) Fill remaining up to 1100 positives from full-board shuffled R22 GT (2x <36px)
        rem_pos = 1100 - len(used_mp)
        by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
        for tp, info in six_tiles.items():
            for b in info["boxes"]:
                bb = b["bbox_xyxy"]
                by_cls[b["label"]].append((tp, bb))
                if max(bb[2] - bb[0], bb[3] - bb[1]) < 36.0:
                    by_cls[b["label"]].append((tp, bb))
        for cn in by_cls:
            rng.shuffle(by_cls[cn])

        weights = [("resistor", 0.34), ("capacitor", 0.34), ("ic", 0.11), ("transistor", 0.08), ("inductor", 0.07), ("diode", 0.06)]
        quotas = {cn: int(round(rem_pos * w)) for cn, w in weights}
        quotas["resistor"] += rem_pos - sum(quotas.values())

        for cls_name, q in quotas.items():
            pool = by_cls[cls_name]
            for i in range(q):
                if i > 0 and i % len(pool) == 0:
                    rng.shuffle(pool)
                tp, gt_bb = pool[i % len(pool)]
                x1, y1, x2, y2 = gt_bb
                bw, bh = x2 - x1, y2 - y1
                cand = list(gt_bb)
                for _ in range(16):
                    dx1, dy1 = rng.uniform(-0.09, 0.09) * bw, rng.uniform(-0.09, 0.09) * bh
                    dx2, dy2 = rng.uniform(-0.09, 0.09) * bw, rng.uniform(-0.09, 0.09) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.65:
                        cand = trial
                        break
                samples.append({"tile_path": tp, "bbox_xyxy": cand, "label": cls_name, "letter": CLS_TO_LETTER[cls_name], "kind": "gt_pos", "rot_k": rng.randint(0, 3)})

        # 3) Mined hard negatives (up to 350 nm + 250 bg)
        mnm_pool = list(mined["mined_hard_nm"])
        mbg_pool = list(mined["mined_hard_bg"])
        rng.shuffle(mnm_pool)
        rng.shuffle(mbg_pool)
        used_mnm = mnm_pool[: min(350, len(mnm_pool))]
        used_mbg = mbg_pool[: min(250, len(mbg_pool))]
        for x in used_mnm + used_mbg:
            samples.append({**x, "rot_k": rng.randint(0, 3)})

        # 4) Fill remaining up to 1100 negatives with synthetic hard near-misses, oversized, pure bg, empty
        rem_neg = 1100 - len(used_mnm) - len(used_mbg)
        n_syn_nm = int(round(rem_neg * 0.45))
        n_syn_ov = int(round(rem_neg * 0.20))
        n_syn_bg = int(round(rem_neg * 0.20))
        n_syn_emp = rem_neg - n_syn_nm - n_syn_ov - n_syn_bg

        cnt = 0
        while cnt < n_syn_nm:
            tile = rng.choice(six_list)
            if not tile["boxes"]:
                continue
            gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bw
            sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bh
            sc = rng.uniform(0.65, 1.45)
            nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
            trial = [max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh), min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh)]
            if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _max_iou(trial, tile["boxes"]) <= 0.45:
                samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_nm", "rot_k": rng.randint(0, 3)})
                cnt += 1

        cnt = 0
        while cnt < n_syn_ov:
            tile = rng.choice(six_list)
            if not tile["boxes"]:
                continue
            gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
            bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
            cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
            sc = rng.uniform(1.8, 3.0)
            nw, nh = min(300.0, bw * sc), min(300.0, bh * sc)
            dx, dy = rng.uniform(-0.25, 0.25) * nw, rng.uniform(-0.25, 0.25) * nh
            trial = [max(0.0, cx + dx - 0.5 * nw), max(0.0, cy + dy - 0.5 * nh), min(768.0, cx + dx + 0.5 * nw), min(768.0, cy + dy + 0.5 * nh)]
            if trial[2] - trial[0] >= 12.0 and trial[3] - trial[1] >= 12.0 and 0.10 <= _max_iou(trial, tile["boxes"]) <= 0.42:
                samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_ov", "rot_k": rng.randint(0, 3)})
                cnt += 1

        cnt = 0
        while cnt < n_syn_bg:
            tile = rng.choice(six_list)
            w, h = rng.uniform(16.0, 120.0), rng.uniform(16.0, 120.0)
            x1, y1 = rng.uniform(0.0, 768.0 - w), rng.uniform(0.0, 768.0 - h)
            trial = [x1, y1, x1 + w, y1 + h]
            if _max_iou(trial, tile["boxes"]) < 0.05:
                samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_bg", "rot_k": rng.randint(0, 3)})
                cnt += 1

        for i in range(n_syn_emp):
            tp = emp_tiles[i % len(emp_tiles)]
            w, h = rng.uniform(16.0, 120.0), rng.uniform(16.0, 120.0)
            x1, y1 = rng.uniform(0.0, 768.0 - w), rng.uniform(0.0, 768.0 - h)
            samples.append({"tile_path": tp, "bbox_xyxy": [x1, y1, x1 + w, y1 + h], "label": "none", "letter": "N", "kind": "syn_emp", "rot_k": rng.randint(0, 3)})

        rng.shuffle(samples)
        assert len(samples) == 2200

        records: List[Dict[str, Any]] = []
        for idx, s in enumerate(samples):
            tp = s["tile_path"]
            if tp not in img_cache:
                with Image.open(tp) as im:
                    img_cache[tp] = im.convert("RGB")
            crop = render_redbox_crop_v3(
                img_cache[tp], s["bbox_xyxy"], out_size=256, context_scale=2.5,
                min_crop_side=96.0, rot_k=s["rot_k"], rng=rng, apply_aug=True,
            )
            cp = crops_dir / f"crop_{idx:04d}.png"
            crop.save(str(cp), format="PNG")
            records.append({"idx": idx, "crop_path": str(cp), "label": s["label"], "letter": s["letter"], "kind": s["kind"], "rot_k": s["rot_k"]})

        pathlib.Path(arm_cfg["manifest"]).write_text(json.dumps({"seed": seed, "total": len(records), "records": records}, indent=2), encoding="utf-8")
        summary[f"s{seed}"] = {"pos": 1100, "neg": 1100, "mined": len(used_mp) + len(used_mnm) + len(used_mbg)}

    print(f"QWEN3_R55_BUILD_DATASETS_OK {summary}", flush=True)


def do_train(arm: str) -> None:
    proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))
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
    assert len(records) == 2200 and len(records) % ga == 0
    total_updates = len(records) // ga  # 550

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
        if u in (110, 220, 330, 440, 550):
            print(f"[QWEN3_R55_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r55_{arm}_step550"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts["step_550"] = {
        "step": 550, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r55_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R55_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro550={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_tta4() -> None:
    proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    check_dual_vram_gate()

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    box_keys = sorted(set(u8_r49.keys()) | set(z_ver.keys()) | set(r54_ver.keys()))

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    t0 = time.perf_counter()

    arm_names = ("armA_r55_ver3_vis_s56", "armB_r55_ver3_vis_s57")
    per_arm_r0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_arm_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm in arm_names:
        rec = json.loads((RAW_DIR / f"stage1_qwen3_r55_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_550"]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        ar0, at4 = {}, {}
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
            ar0[rk] = probs_list[0]
            at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 300 == 0 or i == len(box_keys):
                print(f"[R55_TTA4_{arm}] {i}/{len(box_keys)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_arm_r0[arm] = ar0
        per_arm_t4[arm] = at4
        del model, base_model
        torch.cuda.empty_cache()

    a_n, b_n = arm_names
    scores_out: Dict[str, Any] = {}
    for rk in box_keys:
        pm_r0 = {cn: round(0.5 * (per_arm_r0[a_n][rk][cn] + per_arm_r0[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        pm_t4 = {cn: round(0.5 * (per_arm_t4[a_n][rk][cn] + per_arm_t4[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        bc_r0 = max(CLASS_NAMES, key=lambda cn: pm_r0[cn])
        bc_t4 = max(CLASS_NAMES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {
            "rot0": {"probs": pm_r0, "best_cls": bc_r0, "best_p": pm_r0[bc_r0]},
            "tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]},
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r55_ver3_tta4.json"
    out_p.write_text(json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R55_RESCORE_TTA4_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
        bb = c["bbox_xyxy"]
        lbl = c["label"]
        sc = float(c["score"])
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
    proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))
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
    r55_ver = json.loads((RAW_DIR / "stage1_qwen3_r55_ver3_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_any(rk: str, smode: str) -> Dict[str, Any]:
        p55 = r55_ver[rk]["tta4"]["probs"]
        if smode == "ver3":
            pm = p55
        else:
            if rk in r54_ver:
                p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
            elif rk in z_ver:
                p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
            else:
                p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
            if smode == "ens6":
                pm = {cn: (p49[cn] + p52[cn] + p55[cn]) / 3.0 for cn in CLASS_NAMES}
            elif smode == "ens6w":
                pm = {cn: 0.25 * p49[cn] + 0.30 * p52[cn] + 0.45 * p55[cn] for cn in CLASS_NAMES}
            else:
                raise ValueError(smode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        obj_p = 1.0 - pm["none"]
        best_fg = max(CLASS_NAMES[:-1], key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc], "obj_p": obj_p, "best_fg": best_fg, "best_fg_p": pm[best_fg]}

    def _get_boxes(c: Dict[str, Any], gmode: str) -> List[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        out: List[List[float]] = []
        # R50
        if c["src"] == "u8":
            r50_1 = _fuse_refiner_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = None
            if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou:
                r1k = _box_key(sname, cid, r50_1)
                r50_2 = _fuse_refiner_pair(r50_u8_p2a[r1k]["refined_bbox_xyxy"], r50_u8_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
        else:
            r50_1 = _fuse_refiner_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = None
            if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou:
                r1k = _box_key(sname, cid, r50_1)
                r50_2 = _fuse_refiner_pair(r50_z_p2a[r1k]["refined_bbox_xyxy"], r50_z_p2b[r1k]["refined_bbox_xyxy"], agree_iou)

        # R54
        r54_1 = _fuse_refiner_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r54_2 = None
        if r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < p2_shift_iou:
            r1k = _box_key(sname, cid, r54_1)
            r54_2 = _fuse_refiner_pair(r54_p2a[r1k]["refined_bbox_xyxy"], r54_p2b[r1k]["refined_bbox_xyxy"], agree_iou)

        if gmode == "p2":
            for b in (r50_2 if r50_2 is not None else r50_1, r54_2 if r54_2 is not None else r54_1):
                if b is not None and b not in out:
                    out.append(b)
        else:  # p1p2 dual-pool
            for b in (r50_1, r50_2, r54_1, r54_2):
                if b is not None and b not in out:
                    out.append(b)
        return out

    # (tname, scope, gmode, smode, fusion, use_fb60, obj_mode, u8_p, z_p)
    configs = [
        ("r55_ver3_u8_p2_p55", "u8", "p2", "ver3", "nms", False, False, 0.55, 0.55),
        ("r55_ver3_u10_p2_asym70", "u10", "p2", "ver3", "nms", False, False, 0.55, 0.70),
        ("r55_ens6_u8_p2_p55", "u8", "p2", "ens6", "nms", False, False, 0.55, 0.55),
        ("r55_ens6_u10_p2_p55", "u10", "p2", "ens6", "nms", False, False, 0.55, 0.55),
        ("r55_ens6_u10_p2_asym70", "u10", "p2", "ens6", "nms", False, False, 0.55, 0.70),
        ("r55_ens6_u10_p2_p60", "u10", "p2", "ens6", "nms", False, False, 0.60, 0.60),
        ("r55_ens6_u10_p1p2_asym70", "u10", "p1p2", "ens6", "nms", False, False, 0.55, 0.70),
        ("r55_ens6_u10_p1p2_fb60", "u10", "p1p2", "ens6", "nms", True, False, 0.55, 0.70),
        ("r55_ens6_u10_wbf_asym70", "u10", "p1p2", "ens6", "wbf", False, False, 0.55, 0.70),
        ("r55_ens6_u10_obj65_p45", "u10", "p1p2", "ens6", "nms", False, True, 0.65, 0.75),
        ("r55_ens6w_u10_p1p2_asym70", "u10", "p1p2", "ens6w", "nms", False, False, 0.55, 0.70),
        ("r55_ens6_u8_p1p2_wbf_p55", "u8", "p1p2", "ens6", "wbf", False, False, 0.55, 0.55),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, scope, gmode, smode, fusion, use_fb, obj_mode, u8_th, z_th in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r55_{tname}_{sname}.jsonl"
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
                            boxes = _get_boxes(c, gmode)
                            for bb in boxes:
                                sc = _score_any(_box_key(sname, cid, bb), smode)
                                if obj_mode:
                                    if sc["obj_p"] >= th and sc["best_fg_p"] >= 0.45:
                                        scored_cands.append({"label": sc["best_fg"], "bbox_xyxy": bb, "score": sc["obj_p"]})
                                else:
                                    if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                        scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})
                            if use_fb and len(boxes) == 0 and c["src"] == "u8" and c["votes"] >= 2 and c["key"] in r55_ver:
                                osc = _score_any(c["key"], smode)
                                if osc["best_cls"] != "none" and osc["best_p"] >= max(0.60, th):
                                    scored_cands.append({"label": osc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": osc["best_p"] * 0.90})

                        fused = _wbf_scored(scored_cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R55_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("mine_hard_negs", "build_datasets", "train", "rescore_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "mine_hard_negs":
        do_mine_hard_negs()
    elif args.cmd == "build_datasets":
        do_build_datasets()
    elif args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "rescore_tta4":
        do_rescore_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
