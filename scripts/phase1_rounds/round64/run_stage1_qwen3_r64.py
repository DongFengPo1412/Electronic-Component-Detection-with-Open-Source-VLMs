"""Phase 1 Round 64: Full 4-Orientation Stage-1 (rot270 -> u16) + Outward-Halo & ISP-Bridged 384px Verifier v6 + Selective Fusion."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pathlib
import random
import re
import subprocess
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
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
R60_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\scripts"
R63_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129\scripts"
R64_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129\scripts"
for _p in (
    QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R40_SCRIPTS,
    R49_SCRIPTS, R50_SCRIPTS, R57_SCRIPTS, R58_SCRIPTS, R60_SCRIPTS, R63_SCRIPTS, R64_SCRIPTS
):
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
from build_phase1_round50_protocol import _rot_box_ccw90_1000  # noqa: E402
from build_phase1_round57_protocol import render_redbox_crop_384 as render_r57_crop  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from build_phase1_round60_protocol import inv_rot_stage1_768  # noqa: E402
from build_phase1_round63_protocol import render_specialist6_crop_384  # noqa: E402
from build_phase1_round64_protocol import render_halobox_crop_384  # noqa: E402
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
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R64_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round64-20261129\phase1_round64_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

REFINER_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. If a real SMD component "
    "(capacitor, resistor, inductor, transistor, diode, or ic) is centered or partially inside the red box, "
    "output its exact tight bounding box in [0,1000] crop coordinates and true class as JSON: "
    '{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}. '
    'If the red box contains only background, via, trace, silkscreen, or no valid component, output: {"label": "none"}.'
)
R49_CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
SPECIALIST6_PROMPT = (
    "Inspect the SMD electronic component framed inside the red bounding box in this zoomed PCB crop. "
    "Focus carefully on package shape, lead/pin count, polarity bands, coil windings, and body markings "
    "to classify it into exact one of the 6 classes:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "Answer with a single letter (A, B, C, D, E, or F)."
)
HALO_CROP_PROMPT = (
    "Inspect the PCB region inside the red halo frame (drawn 5 pixels outside the candidate boundary "
    "so component leads and end-caps remain visible). Classify the SMD component tightly framed inside:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)

SIX_CLASSES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic"]
VALID_CLASSES = set(SIX_CLASSES)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]
SPECIALIST6_TOKEN_IDS = [32, 33, 34, 35, 36, 37]

SUITE_INPUTS = [
    ("fics_dev6", R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    ("nat6", R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    ("fpic_extra6", R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    ("phone2", R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
]

ARM_A_R58 = "armA_r58_ref384_vis_s60"
ARM_B_R58 = "armB_r58_ref384_vis_s61"


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, inp_p, kname in SUITE_INPUTS:
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def _quad_and_global_windows(w_img: int, h_img: int, quad_frac: float) -> List[Tuple[str, List[int]]]:
    tw = int(round(w_img * quad_frac))
    th = int(round(h_img * quad_frac))
    return [
        ("global", [0, 0, w_img, h_img]),
        ("q_tl", [0, 0, tw, th]),
        ("q_tr", [w_img - tw, 0, w_img, th]),
        ("q_bl", [0, h_img - th, tw, h_img]),
        ("q_br", [w_img - tw, h_img - th, w_img, h_img]),
    ]


def _split_vis_fro(w_p: pathlib.Path, scale: float = 2.0) -> float:
    sd = safetensors_load_file(str(w_p))
    vis_sq = 0.0
    for k, t_a in sd.items():
        if k.endswith(".lora_A.weight") and "visual" in k:
            k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[k_b].float() @ t_a.float()) * scale
            vis_sq += float((dw * dw).sum().item())
    return round(math.sqrt(vis_sq), 5)


def do_infer_rot270_stage1(adapter_key: str) -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    assert adapter_key in proto["stage1_ckpts"], f"Unknown Stage-1 adapter: {adapter_key}"
    rp = proto["rot270_stage1_params"]
    rots = [int(x) for x in rp["rots"]]
    assert rots == [3], f"Expected [3], got {rots}"
    quad_frac = float(rp["quad_frac"])
    cut_margin = float(rp["cut_margin"])
    max_ratio = float(rp["max_tile_box_ratio"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = proto["stage1_ckpts"][adapter_key]
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(rp["max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
        no_repeat_ngram_size=int(rp["no_repeat_ngram_size"]),
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    t0 = time.perf_counter()
    total_passes = 0
    total_boxes = 0

    for sname, inp_p, key_name in SUITE_INPUTS:
        cases = [c for c in json.loads(inp_p.read_text(encoding="utf-8"))[key_name] if c["task"] == "six_class"]
        out_p = RAW_DIR / f"stage1_qwen3_r64_{adapter_key}_rot3_raw_{sname}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for c in cases:
                img_p = pathlib.Path(c["image_path"])
                assert sha256_file(img_p) == c["image_sha256"]
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                w_img, h_img = rgb.width, rgb.height
                windows = _quad_and_global_windows(w_img, h_img, quad_frac)

                view_recs = []
                for wname, win in windows:
                    wx1, wy1, wx2, wy2 = win
                    tw, th = float(wx2 - wx1), float(wy2 - wy1)
                    crop = rgb.crop((wx1, wy1, wx2, wy2)).resize((768, 768), Image.Resampling.BICUBIC)
                    sx, sy = tw / 768.0, th / 768.0
                    for rk in rots:
                        c_rot = crop
                        for _ in range(rk):
                            c_rot = c_rot.transpose(Image.Transpose.ROTATE_90)
                        t_boxes, _, t_toks, _, t_trunc, t_vis, t_wall, _, _ = run_vlm_pass_any_res(
                            model, processor, c_rot, c["prompt"], eos_set, gen_cfg, require_576=True
                        )
                        assert t_vis == 576
                        total_passes += 1

                        mapped = []
                        for b in t_boxes:
                            ux1, uy1, ux2, uy2 = inv_rot_stage1_768(b["bbox_xyxy"], rk)
                            ox1 = max(0.0, min(float(w_img), wx1 + ux1 * sx))
                            oy1 = max(0.0, min(float(h_img), wy1 + uy1 * sy))
                            ox2 = max(0.0, min(float(w_img), wx1 + ux2 * sx))
                            oy2 = max(0.0, min(float(h_img), wy1 + uy2 * sy))
                            bb = [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)]
                            if not _valid_box_wh(bb, float(w_img), float(h_img)):
                                continue
                            if wname != "global":
                                if max(ox2 - ox1, oy2 - oy1) > min(tw, th) * max_ratio:
                                    continue
                                if (wx1 > 0 and ox1 <= wx1 + cut_margin) or (wx2 < w_img and ox2 >= wx2 - cut_margin):
                                    continue
                                if (wy1 > 0 and oy1 <= wy1 + cut_margin) or (wy2 < h_img and oy2 >= wy2 - cut_margin):
                                    continue
                            mapped.append({"label": b["label"], "bbox_xyxy": bb})
                            total_boxes += 1

                        view_recs.append({"win": wname, "rot_k": rk, "tokens": t_toks, "trunc": t_trunc, "wall_s": t_wall, "boxes_mapped": mapped})

                row = {"adapter": adapter_key, "suite": sname, "case_id": c["case_id"], "image_wh": [w_img, h_img], "views": view_recs}
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"[R64_ROT270_{adapter_key}] finished {sname} passes={total_passes} boxes={total_boxes} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R64_STAGE1_ROT270_{adapter_key.upper()}_OK passes={total_passes} boxes={total_boxes} wall_s={time.perf_counter()-t0:.1f}", flush=True)


def do_extract_rot270_new() -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    dedup_iou = float(proto["rot270_stage1_params"]["dedup_iou"])

    u8 = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(proto["cached_files"]["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    r60n = json.loads(pathlib.Path(proto["cached_files"]["r60_rot_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u14_by_sc: Dict[Tuple[str, str], List[List[float]]] = {}
    for c in u8 + zn + r60n:
        u14_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c["bbox_xyxy"])

    raw_new_by_sc: Dict[Tuple[str, str], List[List[float]]] = {}
    tot_raw = 0
    for ad in ("r22", "r27"):
        for sname, _, _ in SUITE_INPUTS:
            p = RAW_DIR / f"stage1_qwen3_r64_{ad}_rot3_raw_{sname}.jsonl"
            assert p.exists(), f"Missing {p}"
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                cid = row["case_id"]
                existing = u14_by_sc.get((sname, cid), [])
                for v in row["views"]:
                    for b in v["boxes_mapped"]:
                        tot_raw += 1
                        bb = b["bbox_xyxy"]
                        if max((_iou(bb, eb) for eb in existing), default=0.0) < dedup_iou:
                            raw_new_by_sc.setdefault((sname, cid), []).append(bb)

    cands = []
    by_suite_cnt: Dict[str, int] = {}
    for (sname, cid), boxes in sorted(raw_new_by_sc.items()):
        clusters: List[List[List[float]]] = []
        for bb in boxes:
            placed = False
            for cl in clusters:
                mean_bb = [sum(x[d] for x in cl) / len(cl) for d in range(4)]
                if _iou(bb, mean_bb) >= dedup_iou:
                    cl.append(bb)
                    placed = True
                    break
            if not placed:
                clusters.append([bb])
        for idx, cl in enumerate(clusters):
            mean_bb = [round(sum(x[d] for x in cl) / len(cl), 2) for d in range(4)]
            cands.append({
                "key": f"rot270|{sname}|{cid}|{idx}",
                "suite": sname, "case_id": cid, "src": "rot270",
                "bbox_xyxy": mean_bb, "s1_votes": len(cl),
            })
            by_suite_cnt[sname] = by_suite_cnt.get(sname, 0) + 1

    out_p = CACHE_DIR / "r64_rot270_new_candidates.json"
    out_p.write_text(json.dumps({"total_raw_rot270_boxes": tot_raw, "count": len(cands), "by_suite": by_suite_cnt, "candidates": cands}, indent=2), encoding="utf-8")
    print(f"QWEN3_R64_EXTRACT_ROT270_NEW_OK count={len(cands)} raw={tot_raw} by_suite={by_suite_cnt}", flush=True)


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


def do_refine_rot270_tta(arm: str, phase: str) -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["refiners_r58"], f"Unknown arm: {arm}"
    ckpt = proto["refiners_r58"][arm]
    cp = proto["crop_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    cands = json.loads((CACHE_DIR / "r64_rot270_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    if phase == "02":
        rots = (0, 2)
        target_cands = cands
    elif phase == "13":
        rots = (1, 3)
        r02_a = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_A_R58}_rot270_02_refined.json").read_text(encoding="utf-8"))["by_cand"]
        r02_b = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_B_R58}_rot270_02_refined.json").read_text(encoding="utf-8"))["by_cand"]
        target_cands = []
        for c in cands:
            k = c["key"]
            has_any = any(e["bbox_xyxy"] is not None for e in r02_a.get(k, {}).values()) or any(e["bbox_xyxy"] is not None for e in r02_b.get(k, {}).values())
            if has_any:
                target_cands.append(c)
    else:
        raise ValueError(phase)

    tasks = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"], rk) for c in target_cands for rk in rots]
    out_p = RAW_DIR / f"stage1_qwen3_r64_{arm}_rot270_{phase}_refined.json"
    print(f"[R64_REF270_{arm}_P{phase}] cands={len(target_cands)}/{len(cands)} tasks={len(tasks)}", flush=True)
    if not tasks:
        out_p.write_text(json.dumps({"arm": arm, "phase": phase, "tasks": 0, "valid": 0, "none": 0, "wall_seconds": 0.0, "by_cand": {}}), encoding="utf-8")
        print(f"QWEN3_R64_REFINE_{arm.upper()}_P{phase}_OK tasks=0 valid=0 none=0 wall_s=0.0", flush=True)
        return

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
        msgs_list = [[{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": REFINER_PROMPT}]}] for c in crops]
        txts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        inputs = processor(text=txts, images=crops, padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 144 * len(crops)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        res = [processor.decode(out_ids[j, in_len:].tolist(), skip_special_tokens=True) for j in range(len(crops))]
        del inputs, out_ids
        return res

    bs = 1
    if len(tasks) >= 4:
        pcrops = []
        for _, sname, cid, bb, rk in tasks[:4]:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, _, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rk, apply_photo_aug=False
            )
            pcrops.append(crop)
        b1 = [_gen_batch([c])[0] for c in pcrops]
        try:
            if _gen_batch(pcrops) == b1:
                bs = 4
            elif _gen_batch(pcrops[:2]) + _gen_batch(pcrops[2:4]) == b1:
                bs = 2
        except Exception:
            bs = 1
        print(f"[R64_REF270_{arm}_P{phase}] selected bs={bs}", flush=True)
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    by_cand: Dict[str, Dict[str, Any]] = {}
    valid_cnt, none_cnt = 0, 0

    for start in range(0, len(tasks), bs):
        chunk = tasks[start : start + bs]
        crops, metas = [], []
        for _, sname, cid, bb, rk in chunk:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, meta, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rk, apply_photo_aug=False
            )
            crops.append(crop)
            metas.append(meta)
        try:
            raws = _gen_batch(crops)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = 1
            raws = [_gen_batch([c])[0] for c in crops]

        for (k, sname, cid, _, rk), meta, raw in zip(chunk, metas, raws):
            lbl, box_1000 = _parse_refiner_json(raw)
            rbox: Optional[List[float]] = None
            if lbl in VALID_CLASSES and box_1000 is not None:
                unrot = _rot_box_ccw90_1000(box_1000, (4 - rk) % 4)
                rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[0] * meta["cw"] / 1000.0))
                ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[1] * meta["ch"] / 1000.0))
                rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[2] * meta["cw"] / 1000.0))
                ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[3] * meta["ch"] / 1000.0))
                if rx2 - rx1 >= 3.0 and ry2 - ry1 >= 3.0:
                    rbox = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]
                    valid_cnt += 1
            if rbox is None and lbl == "none":
                none_cnt += 1
            by_cand.setdefault(k, {})[str(rk)] = {"label": lbl, "bbox_xyxy": rbox, "raw": raw}

    wall_s = round(time.perf_counter() - t0, 2)
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    out_p.write_text(json.dumps({"arm": arm, "phase": phase, "tasks": len(tasks), "valid": valid_cnt, "none": none_cnt, "wall_seconds": wall_s, "by_cand": by_cand}), encoding="utf-8")
    print(f"QWEN3_R64_REFINE_{arm.upper()}_P{phase}_OK tasks={len(tasks)} valid={valid_cnt} none={none_cnt} wall_s={wall_s}", flush=True)


def _fuse_multiview_boxes(boxes: List[List[float]], cluster_iou: float = 0.45) -> Tuple[Optional[List[float]], int, int]:
    if not boxes:
        return None, 0, 0
    best_cluster: List[int] = []
    best_score = (-1, -1.0)
    n = len(boxes)
    for i in range(n):
        c_idx = [j for j in range(n) if _iou(boxes[i], boxes[j]) >= cluster_iou]
        if len(c_idx) == 1:
            mean_iou = 1.0
        else:
            pair_ious = [_iou(boxes[a], boxes[b]) for p, a in enumerate(c_idx) for b in c_idx[p + 1 :]]
            mean_iou = sum(pair_ious) / max(1, len(pair_ious))
        sc = (len(c_idx), mean_iou)
        if sc > best_score:
            best_score = sc
            best_cluster = c_idx
    cons_bb = [round(sum(boxes[j][d] for j in best_cluster) / len(best_cluster), 2) for d in range(4)]
    return cons_bb, len(best_cluster), n


def do_fuse_and_rescore_rot270(only: Optional[str] = None) -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    cands = json.loads((CACHE_DIR / "r64_rot270_new_candidates.json").read_text(encoding="utf-8"))["candidates"]

    a02 = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_A_R58}_rot270_02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    b02 = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_B_R58}_rot270_02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    a13 = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_A_R58}_rot270_13_refined.json").read_text(encoding="utf-8"))["by_cand"]
    b13 = json.loads((RAW_DIR / f"stage1_qwen3_r64_{ARM_B_R58}_rot270_13_refined.json").read_text(encoding="utf-8"))["by_cand"]

    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads(pathlib.Path(proto["cached_files"]["r59_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r60_ver = json.loads(pathlib.Path(proto["cached_files"]["r60_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r62_ver = json.loads(pathlib.Path(proto["cached_files"]["r62_ver10_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r63_cls6 = json.loads(pathlib.Path(proto["cached_files"]["r63_cls384_bal_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    consensus_map: Dict[str, Any] = {}
    need_ver8_map: Dict[str, Tuple[str, str, List[float]]] = {}
    need_cls6_map: Dict[str, Tuple[str, str, List[float]]] = {}
    rot270_surv_boxes: List[Tuple[str, str, str, List[float]]] = []
    n_valid = 0

    for c in cands:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        boxes: List[List[float]] = []
        ref_cls_cnts: Dict[str, int] = {}
        for tmap in (a02, b02, a13, b13):
            for entry in tmap.get(k, {}).values():
                if entry["bbox_xyxy"] is not None:
                    boxes.append(entry["bbox_xyxy"])
                    lbl = entry.get("label")
                    if lbl in VALID_CLASSES:
                        ref_cls_cnts[lbl] = ref_cls_cnts.get(lbl, 0) + 1
        cons_bb, ref_votes, tot_valid = _fuse_multiview_boxes(boxes, cluster_iou=0.45)
        consensus_map[k] = {
            "cons_bb": cons_bb, "ref_votes": ref_votes, "total_valid": tot_valid,
            "ref_cls_counts": ref_cls_cnts, "suite": sname, "case_id": cid, "src": "rot270",
        }
        if cons_bb is not None:
            n_valid += 1
            rk = _box_key(sname, cid, cons_bb)
            rot270_surv_boxes.append((rk, sname, cid, cons_bb))
            if rk not in r57_ver and rk not in r58_ver and rk not in r59_ver and rk not in r60_ver and rk not in r62_ver:
                need_ver8_map[rk] = (sname, cid, cons_bb)
            if rk not in r63_cls6:
                need_cls6_map[rk] = (sname, cid, cons_bb)

    (RAW_DIR / "stage1_qwen3_r64_rot270_tta8_consensus.json").write_text(
        json.dumps({"total_rot270_cands": len(cands), "cons_valid": n_valid, "consensus": consensus_map}), encoding="utf-8"
    )

    ver_list = [(rk, *need_ver8_map[rk]) for rk in sorted(need_ver8_map.keys())]
    cls6_list = [(rk, *need_cls6_map[rk]) for rk in sorted(need_cls6_map.keys())]
    if only is None:
        print(f"[R64_FUSE_ROT270] cons_valid={n_valid}/{len(cands)} need_ver8={len(ver_list)} need_cls6={len(cls6_list)}", flush=True)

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
    cls6_arms = ("armA_r63_cls384_bal_s66", "armB_r63_cls384_bal_s67")

    if only is None:
        t0_all = time.perf_counter()
        for vname, _, _ in ver_specs:
            part_p = RAW_DIR / f"r64_rot270_ver_part_{vname}.json"
            if not part_p.exists() and ver_list:
                rc = subprocess.call([sys.executable, __file__, "fuse_and_rescore_rot270", "--only", f"ver:{vname}"])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"
        for arm in cls6_arms:
            part_p = RAW_DIR / f"r64_rot270_cls6_part_{arm}.json"
            if not part_p.exists() and cls6_list:
                rc = subprocess.call([sys.executable, __file__, "fuse_and_rescore_rot270", "--only", f"cls6:{arm}"])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"

        per_ver_t4 = {vname: json.loads((RAW_DIR / f"r64_rot270_ver_part_{vname}.json").read_text(encoding="utf-8")) for vname, _, _ in ver_specs} if ver_list else {}
        per_cls6_t4 = {arm: json.loads((RAW_DIR / f"r64_rot270_cls6_part_{arm}.json").read_text(encoding="utf-8")) for arm in cls6_arms} if cls6_list else {}

        ver8_scores: Dict[str, Any] = {}
        for rk, _, _, _ in ver_list:
            def _avg2(k1: str, k2: str) -> Dict[str, Any]:
                pm = {cn: round(0.5 * (per_ver_t4[k1][rk][cn] + per_ver_t4[k2][rk][cn]), 5) for cn in CLASS_NAMES}
                bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
                return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}
            ver8_scores[rk] = {
                "r49_tta4": _avg2("r49A", "r49B"),
                "r52_tta4": _avg2("r52A", "r52B"),
                "r55_tta4": _avg2("r55A", "r55B"),
                "r57_tta4": _avg2("r57A", "r57B"),
            }

        cls6_scores: Dict[str, Any] = {}
        a_c, b_c = cls6_arms
        for rk, _, _, _ in cls6_list:
            pm = {cn: round(0.5 * (per_cls6_t4[a_c][rk][cn] + per_cls6_t4[b_c][rk][cn]), 5) for cn in SIX_CLASSES}
            bc = max(SIX_CLASSES, key=lambda cn: pm[cn])
            cls6_scores[rk] = {"tta4": {"probs": pm, "best_cls": bc, "best_p": pm[bc]}}

        wall_s = round(time.perf_counter() - t0_all, 2)
        (RAW_DIR / "stage1_qwen3_r64_rot270_ver8_cls6_tta4.json").write_text(
            json.dumps({"wall_seconds": wall_s, "ver8_scores": ver8_scores, "cls6_scores": cls6_scores}), encoding="utf-8"
        )

        all_map: Dict[str, Dict[str, Any]] = {}
        r63_boxes = json.loads(pathlib.Path(proto["cached_files"]["r63_eval_boxes"]["path"]).read_text(encoding="utf-8"))["boxes"]
        for item in r63_boxes:
            all_map[item["key"]] = item
        for rk, sname, cid, bb in rot270_surv_boxes:
            if rk not in all_map:
                all_map[rk] = {"key": rk, "suite": sname, "case_id": cid, "bbox_xyxy": bb}
        u8_cands = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
        u8_v2_added = 0
        for c in u8_cands:
            if int(c.get("votes", 0)) >= 2:
                rk = _box_key(c["suite"], c["case_id"], c["bbox_xyxy"])
                if rk not in all_map:
                    all_map[rk] = {"key": rk, "suite": c["suite"], "case_id": c["case_id"], "bbox_xyxy": c["bbox_xyxy"]}
                    u8_v2_added += 1

        all_list = [all_map[k] for k in sorted(all_map.keys())]
        (CACHE_DIR / "r64_all_eval_boxes.json").write_text(
            json.dumps({"total": len(all_list), "r63_cnt": len(r63_boxes), "u8_v2_added": u8_v2_added, "boxes": all_list}),
            encoding="utf-8",
        )
        print(f"QWEN3_R64_FUSE_RESCORE_ROT270_OK ver8={len(ver8_scores)} cls6={len(cls6_scores)} all_eval_boxes={len(all_list)} wall_s={wall_s}", flush=True)
        return

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    t0 = time.perf_counter()

    if only.startswith("ver:"):
        target_v = only.split(":", 1)[1]
        vname, ckpt, res = [x for x in ver_specs if x[0] == target_v][0]
        part_p = RAW_DIR / f"r64_rot270_ver_part_{vname}.json"
        if part_p.exists():
            return
        tok_ids7 = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        exp_tok = 64 if res == 256 else 144
        vt4: Dict[str, Dict[str, float]] = {}
        for i, (rk, sname, cid, bb) in enumerate(ver_list, start=1):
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
                    out = model(**inputs)
                    logits = out.logits[0, -1, tok_ids7].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                del inputs, out, logits
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            vt4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 100 == 0 or i == len(ver_list):
                print(f"[R64_ROT270_VER8_{vname}] {i}/{len(ver_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        part_p.write_text(json.dumps(vt4), encoding="utf-8")
        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()
        return

    if only.startswith("cls6:"):
        arm = only.split(":", 1)[1]
        part_p = RAW_DIR / f"r64_rot270_cls6_part_{arm}.json"
        if part_p.exists():
            return
        tok_ids6 = torch.tensor(SPECIALIST6_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        ckpt = proto["cls6_ckpts"][arm]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        at4: Dict[str, Dict[str, float]] = {}
        for i, (rk, sname, cid, bb) in enumerate(cls6_list, start=1):
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                crop = render_specialist6_crop_384(im, bb, out_size=384, context_scale=2.0, min_crop_side=72.0, rot_k=rot_k, apply_aug=False)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": SPECIALIST6_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 144
                with torch.inference_mode():
                    out = model(**inputs)
                    logits = out.logits[0, -1, tok_ids6].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                del inputs, out, logits
                probs_list.append({cn: float(pv) for cn, pv in zip(SIX_CLASSES, probs)})
            at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in SIX_CLASSES}
            if i % 100 == 0 or i == len(cls6_list):
                print(f"[R64_ROT270_CLS6_{arm}] {i}/{len(cls6_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        part_p.write_text(json.dumps(at4), encoding="utf-8")
        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()
        return
    raise ValueError(only)


def do_train(arm: str) -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    arm_cfg = proto["arms"][arm]
    seed = int(arm_cfg["seed"])
    exp_vis = int(arm_cfg["expected_vis_modules"])
    ga = int(arm_cfg["grad_accum"])
    expected_updates = int(arm_cfg["total_updates"])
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

    peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=arm_cfg["target_modules"])
    model = get_peft_model(base_model, peft_cfg)
    base_fp_before = base_weight_fingerprint(model)

    pe_mod = model.base_model.model.model.visual.patch_embed
    def _vis_req_grad_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out
    hook_h = pe_mod.register_forward_hook(_vis_req_grad_hook)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis, f"Expected {2*exp_vis} vis params, got {len(vis_lora_params)}"
    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))

    optimizer = bnb.optim.AdamW8bit(lora_params, lr=peak_lr, weight_decay=0.01)
    total_updates = len(records) // ga
    assert total_updates == expected_updates, f"Expected {expected_updates} updates, got {total_updates}"

    t0 = time.perf_counter()
    mlosses: List[float] = []
    vis_nonzero_grads_step1 = 0
    model.train()

    for u in range(1, total_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_u = peak_lr * (u / warmup) if u <= warmup else min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_u

        acc_loss = 0.0
        for g in range(ga):
            rec = records[(u - 1) * ga + g]
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], HALO_CROP_PROMPT, rec["target_text"])
            assert enc["merged_visual_tokens"] == 144 and enc["eos_supervised"] is True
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
            assert vis_nonzero_grads_step1 >= exp_vis
            print(f"[R64_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{2*exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (100, 200, 300, 400, 500):
            print(f"[QWEN3_R64_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hook_h.remove()
    ckpt_dir = ADAPTERS_DIR / f"qwen3_r64_{arm}_step500"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts = {
        "step_500": {
            "step": 500, "dir": str(ckpt_dir), "weights_file": str(w_p),
            "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
            "deltaW_fro": fro, "visual_deltaW_fro": vis_fro,
        }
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
    (RAW_DIR / f"stage1_qwen3_r64_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R64_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro500={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_ver6(only: Optional[str] = None) -> None:
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    hp = proto["halo_crop_params"]
    eval_boxes = json.loads((CACHE_DIR / "r64_all_eval_boxes.json").read_text(encoding="utf-8"))["boxes"]
    arm_names = ("armA_r64_ver384_halo_s68", "armB_r64_ver384_halo_s69")

    if only is None:
        t0_all = time.perf_counter()
        for arm in arm_names:
            part_p = RAW_DIR / f"r64_ver6_part_{arm}.json"
            if not part_p.exists():
                rc = subprocess.call([sys.executable, __file__, "rescore_ver6_halo_tta4", "--only", arm])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"
        per_arm_t4 = {arm: json.loads((RAW_DIR / f"r64_ver6_part_{arm}.json").read_text(encoding="utf-8")) for arm in arm_names}
        a_n, b_n = arm_names
        scores_out: Dict[str, Any] = {}
        for item in eval_boxes:
            rk = item["key"]
            pm_t4 = {cn: round(0.5 * (per_arm_t4[a_n][rk][cn] + per_arm_t4[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
            bc_t4 = max(CLASS_NAMES, key=lambda cn: pm_t4[cn])
            scores_out[rk] = {"tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]}}
        wall_s = round(time.perf_counter() - t0_all, 2)
        (RAW_DIR / "stage1_qwen3_r64_ver6_halo_tta4.json").write_text(
            json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8"
        )
        print(f"QWEN3_R64_RESCORE_VER6_HALO_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)
        return

    assert only in arm_names, f"Unknown ver6 arm: {only}"
    part_p = RAW_DIR / f"r64_ver6_part_{only}.json"
    if part_p.exists():
        return

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
    t0 = time.perf_counter()

    rec = json.loads((RAW_DIR / f"stage1_qwen3_r64_{only}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_500"]
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    at4: Dict[str, Dict[str, float]] = {}
    for i, item in enumerate(eval_boxes, start=1):
        rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
        ip = ip_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        im = img_cache[ip]
        probs_list = []
        for rot_k in range(4):
            crop = render_halobox_crop_384(
                im, bb, out_size=int(hp["out_size"]), context_scale=float(hp["context_scale"]),
                min_crop_side=float(hp["min_crop_side"]), halo_pad=int(hp["halo_pad"]),
                red_width=int(hp["red_width"]), rot_k=rot_k, apply_aug=False
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": HALO_CROP_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 144
            with torch.inference_mode():
                out = model(**inputs)
                logits = out.logits[0, -1, tok_ids].float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            del inputs, out, logits
            probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
        at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
        if i % 300 == 0 or i == len(eval_boxes):
            print(f"[R64_VER6_{only}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    part_p.write_text(json.dumps(at4), encoding="utf-8")
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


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
    proto = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    r63_pools = json.loads(pathlib.Path(proto["cached_files"]["r63_pools"]["path"]).read_text(encoding="utf-8"))["pools"]
    rot270_cons = json.loads((RAW_DIR / "stage1_qwen3_r64_rot270_tta8_consensus.json").read_text(encoding="utf-8"))["consensus"]

    pools: Dict[str, Any] = dict(r63_pools)
    for k, rec in rot270_cons.items():
        pools[k] = {
            "suite": rec["suite"],
            "case_id": rec["case_id"],
            "src": "rot270",
            "ref_cls_counts": rec["ref_cls_counts"],
            "tta8": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
            "tta12": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
        }

    by_sc: Dict[Tuple[str, str], List[Tuple[str, Dict[str, Any]]]] = {}
    for ak, rec in pools.items():
        by_sc.setdefault((rec["suite"], rec["case_id"]), []).append((ak, rec))

    u8_cands = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u8_v2_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in u8_cands:
        if int(c.get("votes", 0)) >= 2:
            u8_v2_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads(pathlib.Path(proto["cached_files"]["r59_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r60_ver = json.loads(pathlib.Path(proto["cached_files"]["r60_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r62_ver = json.loads(pathlib.Path(proto["cached_files"]["r62_ver10_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    rot270_scores = json.loads((RAW_DIR / "stage1_qwen3_r64_rot270_ver8_cls6_tta4.json").read_text(encoding="utf-8"))
    rot270_ver = rot270_scores["ver8_scores"]
    rot270_cls6 = rot270_scores["cls6_scores"]

    r63_cls6 = json.loads(pathlib.Path(proto["cached_files"]["r63_cls384_bal_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r64_ver6 = json.loads((RAW_DIR / "stage1_qwen3_r64_ver6_halo_tta4.json").read_text(encoding="utf-8"))["scores"]
    r49_orig = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_on_orig"]["path"]).read_text(encoding="utf-8"))["scores"]

    def _get_probs(rk: str) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        p64 = r64_ver6[rk]["tta4"]["probs"]
        pc6 = r63_cls6[rk]["tta4"]["probs"] if rk in r63_cls6 else rot270_cls6[rk]["tta4"]["probs"]
        for vm in (rot270_ver, r62_ver, r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                return rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"], p64, pc6
        p57 = r57_ver[rk]["tta4"]["probs"]
        p55 = r55_ver[rk]["tta4"]["probs"]
        if rk in r54_ver:
            p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
        elif rk in z_ver:
            p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
        else:
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
        return p49, p52, p55, p57, p64, pc6

    def _mix_ver(p49, p52, p55, p57, p64, vmode: str) -> Dict[str, float]:
        if vmode == "ver8":
            return {c: 0.25 * (p49[c] + p52[c] + p55[c] + p57[c]) for c in CLASS_NAMES}
        if vmode == "ver8hr":
            return {c: 0.20 * p49[c] + 0.25 * p52[c] + 0.20 * p55[c] + 0.35 * p57[c] for c in CLASS_NAMES}
        if vmode == "halo_only":
            return dict(p64)
        if vmode == "ens10halo":
            return {c: 0.18 * p49[c] + 0.22 * p52[c] + 0.16 * p55[c] + 0.22 * p57[c] + 0.22 * p64[c] for c in CLASS_NAMES}
        if vmode == "ens10halohr":
            return {c: 0.15 * p49[c] + 0.20 * p52[c] + 0.15 * p55[c] + 0.25 * p57[c] + 0.25 * p64[c] for c in CLASS_NAMES}
        if vmode == "isp_bridge":
            return {c: 0.22 * p49[c] + 0.30 * p52[c] + 0.10 * p55[c] + 0.13 * p57[c] + 0.25 * p64[c] for c in CLASS_NAMES}
        raise ValueError(vmode)

    # (tname, branch, allowed_srcs, min_v_default, min_v_rot270, vmode, sel_rare, fb_th, th_map)
    configs = [
        ("r64_u16_v3_ver8_p48_a65_r58", "tta8", {"u8", "z", "rot", "rot270"}, 3, 3, "ver8", False, 1.1, {"u8": 0.48, "z": 0.65, "rot": 0.58, "rot270": 0.58}),
        ("r64_u16_v4_ver8hr_p45_a60_r55", "tta8", {"u8", "z", "rot", "rot270"}, 4, 4, "ver8hr", False, 1.1, {"u8": 0.45, "z": 0.60, "rot": 0.55, "rot270": 0.55}),
        ("r64_halo_only_u14_v3_p48", "tta8", {"u8", "z", "rot"}, 3, 3, "halo_only", False, 1.1, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r64_ens10halo_u8_v2_p52", "tta8", {"u8"}, 2, 2, "ens10halo", False, 1.1, {"u8": 0.52}),
        ("r64_ens10halo_u8only_v3_p50", "tta8", {"u8"}, 3, 3, "ens10halohr", False, 1.1, {"u8": 0.50}),
        ("r64_ens10halo_u14_v3_p48_a65_r58", "tta8", {"u8", "z", "rot"}, 3, 3, "ens10halo", False, 1.1, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r64_ens10halo_u16_v3_p48_a65_r58", "tta8", {"u8", "z", "rot", "rot270"}, 3, 3, "ens10halo", False, 1.1, {"u8": 0.48, "z": 0.65, "rot": 0.58, "rot270": 0.58}),
        ("r64_ens10halohr_u16_v3_p46_a62_r56", "tta8", {"u8", "z", "rot", "rot270"}, 3, 3, "ens10halohr", False, 1.1, {"u8": 0.46, "z": 0.62, "rot": 0.56, "rot270": 0.56}),
        ("r64_ens10halohr_u16_v4_p45_a60_r55", "tta8", {"u8", "z", "rot", "rot270"}, 4, 4, "ens10halohr", False, 1.1, {"u8": 0.45, "z": 0.60, "rot": 0.55, "rot270": 0.55}),
        ("r64_ens10halo_selrare_u16_v3_p47", "tta8", {"u8", "z", "rot", "rot270"}, 3, 3, "ens10halo", True, 1.1, {"u8": 0.47, "z": 0.64, "rot": 0.57, "rot270": 0.57}),
        ("r64_isp_bridge_u16_v3_fb58", "tta8", {"u8", "z", "rot", "rot270"}, 3, 3, "isp_bridge", True, 0.58, {"u8": 0.47, "z": 0.64, "rot": 0.58, "rot270": 0.58}),
        ("r64_tta12_ens10halohr_selrare_u16_v4", "tta12", {"u8", "z", "rot", "rot270"}, 4, 3, "ens10halohr", True, 1.1, {"u8": 0.46, "z": 0.62, "rot": 0.56, "rot270": 0.56}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, branch, allowed_srcs, min_v_def, min_v_r270, vmode, sel_rare, fb_th, th_map in configs:
            out_rows = []
            tot_boxes = 0
            fb_added = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for _, rec in by_sc.get((sname, cid), []):
                        src = rec["src"]
                        if src not in allowed_srcs:
                            continue
                        sub = rec[branch]
                        bb, votes = sub["cons_bb"], int(sub["ref_votes"])
                        req_votes = min_v_r270 if src == "rot270" else min_v_def
                        if bb is None or votes < req_votes:
                            continue
                        rk = _box_key(sname, cid, bb)
                        p49, p52, p55, p57, p64, p_cls6 = _get_probs(rk)
                        pv = _mix_ver(p49, p52, p55, p57, p64, vmode)
                        bc = max(CLASS_NAMES, key=lambda c: pv[c])
                        bp = pv[bc]
                        th = th_map[src]
                        keep = (bc != "none" and bp >= th)

                        if sel_rare:
                            p_obj = 1.0 - pv["none"]
                            p64_nonnone = max(0.10, 1.0 - p64["none"])
                            if not keep and votes >= 5 and p_obj >= 0.64:
                                for rc_name in ("inductor", "transistor", "diode"):
                                    p64_cond = p64[rc_name] / p64_nonnone
                                    if p_cls6[rc_name] >= 0.74 and (p64_cond >= 0.22 or p64[rc_name] >= 0.38):
                                        keep = True
                                        bc = rc_name
                                        bp = max(bp, 0.58 * p_obj)
                                        break
                            elif keep and votes >= 5 and p_obj >= 0.64 and bp < 0.56:
                                for rc_name in ("inductor", "transistor", "diode"):
                                    p64_cond = p64[rc_name] / p64_nonnone
                                    if p_cls6[rc_name] >= 0.75 and p64_cond >= 0.20:
                                        bc = rc_name
                                        break

                        if keep:
                            cands.append({"label": bc, "bbox_xyxy": bb, "score": bp})

                    if fb_th <= 1.0:
                        existing_bbs = [c_k["bbox_xyxy"] for c_k in cands]
                        for c_raw in u8_v2_by_sc.get((sname, cid), []):
                            anchor = pools.get(c_raw["key"])
                            if anchor is not None:
                                req_v = min_v_r270 if anchor["src"] == "rot270" else min_v_def
                                if int(anchor[branch]["ref_votes"]) >= req_v:
                                    continue
                            bb_raw = c_raw["bbox_xyxy"]
                            if max((_iou(bb_raw, eb) for eb in existing_bbs), default=0.0) >= 0.45:
                                continue
                            rk_raw = _box_key(sname, cid, bb_raw)
                            p49_raw = r49_orig[c_raw["key"]]["probs"]
                            p64_raw = r64_ver6[rk_raw]["tta4"]["probs"]
                            p_fb = {cn: 0.45 * p49_raw[cn] + 0.55 * p64_raw[cn] for cn in CLASS_NAMES}
                            bc_fb = max(CLASS_NAMES, key=lambda cn: p_fb[cn])
                            bp_fb = p_fb[bc_fb]
                            if bc_fb != "none" and bp_fb >= fb_th:
                                cands.append({"label": bc_fb, "bbox_xyxy": bb_raw, "score": bp_fb * 0.88})
                                fb_added += 1

                    kept = _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r64_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = {"boxes": tot_boxes, "fb_added": fb_added}
        print(f"[R64_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r64_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R64_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("infer_rot270_stage1")
    s1.add_argument("--adapter", required=True)
    sub.add_parser("extract_rot270_new")
    sr = sub.add_parser("refine_rot270_tta")
    sr.add_argument("--arm", required=True)
    sr.add_argument("--phase", required=True)
    sf = sub.add_parser("fuse_and_rescore_rot270")
    sf.add_argument("--only", default=None)
    st = sub.add_parser("train")
    st.add_argument("--arm", required=True)
    sv6 = sub.add_parser("rescore_ver6_halo_tta4")
    sv6.add_argument("--only", default=None)
    sub.add_parser("apply_stage2")

    args = ap.parse_args()
    if args.cmd == "infer_rot270_stage1":
        do_infer_rot270_stage1(args.adapter)
    elif args.cmd == "extract_rot270_new":
        do_extract_rot270_new()
    elif args.cmd == "refine_rot270_tta":
        do_refine_rot270_tta(args.arm, args.phase)
    elif args.cmd == "fuse_and_rescore_rot270":
        do_fuse_and_rescore_rot270(args.only)
    elif args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "rescore_ver6_halo_tta4":
        do_rescore_ver6(args.only)
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
