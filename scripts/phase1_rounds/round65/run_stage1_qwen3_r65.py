"""Phase 1 Round 65: 5-Teacher Soft-Logit KD (Verifier v7) + Authentic Fast Pure-VLM Pareto Pipeline + 12-Verifier-KD Fusion."""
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
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
R63_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129\scripts"
R64_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129\scripts"
R65_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129\scripts"
for _p in (
    QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS,
    R50_SCRIPTS, R57_SCRIPTS, R58_SCRIPTS, R63_SCRIPTS, R64_SCRIPTS, R65_SCRIPTS,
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
from build_phase1_round63_protocol import render_specialist6_crop_384  # noqa: E402
from build_phase1_round64_protocol import render_halobox_crop_384  # noqa: E402
from build_phase1_round65_protocol import render_tight_halo_crop_384  # noqa: E402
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
R64_ALL_EVAL = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129\r64_all_eval_boxes.json")
R65_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round65-20261129\phase1_round65_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129")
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
KD_HALO2_PROMPT = (
    "Inspect the SMD component tightly framed just inside the thin red rim in this zoomed PCB crop. "
    "Examine package body, solder terminations, pin count, polarity markings, and printed codes to classify it:\n"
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


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, inp_p, kname in SUITE_INPUTS:
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def _split_vis_fro(w_p: pathlib.Path, scale: float = 2.0) -> float:
    sd = safetensors_load_file(str(w_p))
    vis_sq = 0.0
    for k, t_a in sd.items():
        if k.endswith(".lora_A.weight") and "visual" in k:
            k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[k_b].float() @ t_a.float()) * scale
            vis_sq += float((dw * dw).sum().item())
    return round(math.sqrt(vis_sq), 5)


def do_compute_teacher_soft_targets(only: Optional[str] = None) -> None:
    proto = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    specs = json.loads(pathlib.Path(proto["cached_files"]["r65_kd_base_specs"]["path"]).read_text(encoding="utf-8"))["specs"]

    teacher_tags = ("r52B", "r55A", "r57B", "r64B", "r63A")
    if only is None:
        t0_all = time.perf_counter()
        for tag in teacher_tags:
            part_p = RAW_DIR / f"r65_teach_part_{tag}.json"
            if not part_p.exists():
                rc = subprocess.call([sys.executable, __file__, "compute_teacher_soft_targets", "--only", tag])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"
        t_parts = {tag: json.loads((RAW_DIR / f"r65_teach_part_{tag}.json").read_text(encoding="utf-8")) for tag in teacher_tags}

        targets_out: Dict[str, Dict[str, float]] = {}
        for s in specs:
            sk = str(s["spec_idx"])
            p52, p55, p57, p64, p63 = t_parts["r52B"][sk], t_parts["r55A"][sk], t_parts["r57B"][sk], t_parts["r64B"][sk], t_parts["r63A"][sk]
            pv4 = {c: 0.20 * p52[c] + 0.20 * p55[c] + 0.32 * p57[c] + 0.28 * p64[c] for c in CLASS_NAMES}
            if s["label"] == "none":
                pt = pv4
            else:
                p_none = min(0.30, pv4["none"])
                obj_m = 1.0 - p_none
                s6 = max(1e-6, sum(pv4[c] for c in SIX_CLASSES))
                w63 = 0.40 if s["label"] in ("inductor", "transistor", "diode") else 0.20
                pt = {c: obj_m * ((1.0 - w63) * (pv4[c] / s6) + w63 * p63[c]) for c in SIX_CLASSES}
                pt["none"] = p_none
            z = max(1e-8, sum(pt[c] for c in CLASS_NAMES))
            targets_out[sk] = {c: round(pt[c] / z, 6) for c in CLASS_NAMES}

        wall_s = round(time.perf_counter() - t0_all, 2)
        (RAW_DIR / "stage1_qwen3_r65_teacher_soft_targets.json").write_text(
            json.dumps({"count": len(targets_out), "wall_seconds": wall_s, "targets": targets_out}), encoding="utf-8"
        )
        print(f"QWEN3_R65_TEACHER_TARGETS_OK count={len(targets_out)} wall_s={wall_s}", flush=True)
        return

    assert only in teacher_tags, f"Unknown teacher tag: {only}"
    part_p = RAW_DIR / f"r65_teach_part_{only}.json"
    if part_p.exists():
        return

    ckpt_map = {
        "r52B": proto["verifiers"]["armB_r52_ver2_vis_s53"],
        "r55A": proto["verifiers"]["armA_r55_ver3_vis_s56"],
        "r57B": proto["verifiers"]["armB_r57_ver384_vis_s59"],
        "r64B": proto["r64_ver6_ckpts"]["armB_r64_ver384_halo_s69"],
        "r63A": proto["cls6_ckpts"]["armA_r63_cls384_bal_s66"],
    }
    ckpt = ckpt_map[only]
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(SPECIALIST6_TOKEN_IDS if only == "r63A" else CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
    cls_list = SIX_CLASSES if only == "r63A" else CLASS_NAMES
    exp_tok = 64 if only in ("r52B", "r55A") else 144

    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    img_cache: Dict[str, Image.Image] = {}
    t0 = time.perf_counter()
    res_map: Dict[str, Dict[str, float]] = {}

    for i, s in enumerate(specs, start=1):
        tp, bb = s["tile_path"], s["bbox_xyxy"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        im = img_cache[tp]
        if only in ("r52B", "r55A"):
            crop = render_r49_crop(im, bb, out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=0)
            prompt = R49_CROP_PROMPT
        elif only == "r57B":
            crop = render_r57_crop(im, bb, out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=0, apply_aug=False)
            prompt = R49_CROP_PROMPT
        elif only == "r64B":
            crop = render_halobox_crop_384(im, bb, out_size=384, context_scale=2.3, min_crop_side=88.0, halo_pad=5, red_width=2, rot_k=0, apply_aug=False)
            prompt = HALO_CROP_PROMPT
        else:
            crop = render_specialist6_crop_384(im, bb, out_size=384, context_scale=2.0, min_crop_side=72.0, rot_k=0, apply_aug=False)
            prompt = SPECIALIST6_PROMPT

        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == exp_tok
        with torch.inference_mode():
            out = model(**inputs)
            logits = out.logits[0, -1, tok_ids].float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        del inputs, out, logits
        res_map[str(s["spec_idx"])] = {cn: float(pv) for cn, pv in zip(cls_list, probs)}
        if i % 400 == 0 or i == len(specs):
            print(f"[R65_TEACH_{only}] {i}/{len(specs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    part_p.write_text(json.dumps(res_map), encoding="utf-8")
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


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


def do_refine_fast_pools() -> None:
    proto = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cp = proto["crop_params"]
    fast_pools = json.loads(pathlib.Path(proto["cached_files"]["r65_fast_s1_pools"]["path"]).read_text(encoding="utf-8"))
    fast5_cands = fast_pools["fast5_r22"]
    med10_cands = fast_pools["med10_r22r27"]

    ckpt = proto["refiners_r58"]["armB_r58_ref384_vis_s61"]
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

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    ref_memo: Dict[Tuple[str, str, float, float, float, float, int], Optional[List[float]]] = {}
    lbl_memo: Dict[Tuple[str, str, float, float, float, float, int], str] = {}

    def _run_one(sname: str, cid: str, bb: List[float], rot_k: int) -> Tuple[Optional[List[float]], str]:
        mk = (sname, cid, round(bb[0], 2), round(bb[1], 2), round(bb[2], 2), round(bb[3], 2), rot_k)
        if mk in ref_memo:
            return ref_memo[mk], lbl_memo[mk]
        ip = ip_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        crop, meta, _ = render_refiner_crop_384(
            img_cache[ip], bb, None, out_size=int(cp["out_size"]),
            context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k, apply_photo_aug=False
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": REFINER_PROMPT}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 144
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        raw = processor.decode(out_ids[0, in_len:].tolist(), skip_special_tokens=True)
        del inputs, out_ids
        lbl, box_1000 = _parse_refiner_json(raw)
        rbox: Optional[List[float]] = None
        if lbl in VALID_CLASSES and box_1000 is not None:
            unrot = _rot_box_ccw90_1000(box_1000, (4 - rot_k) % 4)
            rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[0] * meta["cw"] / 1000.0))
            ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[1] * meta["ch"] / 1000.0))
            rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[2] * meta["cw"] / 1000.0))
            ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[3] * meta["ch"] / 1000.0))
            if rx2 - rx1 >= 3.0 and ry2 - ry1 >= 3.0:
                rbox = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]
        ref_memo[mk] = rbox
        lbl_memo[mk] = lbl
        return rbox, lbl

    # 1. fast5_r22 rot0 (1 pass / cand)
    fast5_ref: Dict[str, Any] = {}
    fast5_wall_by_suite: Dict[str, float] = {}
    for suite_target in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        ts = time.perf_counter()
        sub_c = [c for c in fast5_cands if c["suite"] == suite_target]
        for c in sub_c:
            rbox, lbl = _run_one(c["suite"], c["case_id"], c["bbox_xyxy"], 0)
            fast5_ref[c["key"]] = {"suite": c["suite"], "case_id": c["case_id"], "cons_bb": rbox, "label": lbl, "ref_votes": 1 if rbox is not None else 0}
        fast5_wall_by_suite[suite_target] = round(time.perf_counter() - ts, 3)
        print(f"[R65_FAST5_REF] {suite_target}: cands={len(sub_c)} wall_s={fast5_wall_by_suite[suite_target]}", flush=True)

    # 2. med10_r22r27 rot 0 & 2 (reusing cached rot0 from fast5_r22!)
    med10_ref: Dict[str, Any] = {}
    med10_extra_wall_by_suite: Dict[str, float] = {}
    for suite_target in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        ts = time.perf_counter()
        sub_c = [c for c in med10_cands if c["suite"] == suite_target]
        for c in sub_c:
            boxes: List[List[float]] = []
            for rk in (0, 2):
                rbox, _ = _run_one(c["suite"], c["case_id"], c["bbox_xyxy"], rk)
                if rbox is not None:
                    boxes.append(rbox)
            cons_bb, votes, _ = _fuse_multiview_boxes(boxes, cluster_iou=0.45)
            med10_ref[c["key"]] = {"suite": c["suite"], "case_id": c["case_id"], "cons_bb": cons_bb, "ref_votes": votes}
        med10_extra_wall_by_suite[suite_target] = round(time.perf_counter() - ts, 3)
        print(f"[R65_MED10_REF] {suite_target}: cands={len(sub_c)} wall_s={med10_extra_wall_by_suite[suite_target]}", flush=True)

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    (RAW_DIR / "stage1_qwen3_r65_fast_pools_refined.json").write_text(
        json.dumps({
            "fast5_ref_wall_by_suite": fast5_wall_by_suite,
            "med10_extra_ref_wall_by_suite": med10_extra_wall_by_suite,
            "fast5_ref": fast5_ref,
            "med10_ref": med10_ref,
        }),
        encoding="utf-8",
    )

    all_map: Dict[str, Dict[str, Any]] = {}
    for item in json.loads(R64_ALL_EVAL.read_text(encoding="utf-8"))["boxes"]:
        all_map[item["key"]] = item
    fast_added = 0
    for d in list(fast5_ref.values()) + list(med10_ref.values()):
        bb = d["cons_bb"]
        if bb is not None:
            rk = _box_key(d["suite"], d["case_id"], bb)
            if rk not in all_map:
                all_map[rk] = {"key": rk, "suite": d["suite"], "case_id": d["case_id"], "bbox_xyxy": bb}
                fast_added += 1

    all_list = [all_map[k] for k in sorted(all_map.keys())]
    (CACHE_DIR / "r65_all_eval_boxes.json").write_text(
        json.dumps({"total": len(all_list), "r64_cnt": len(all_list) - fast_added, "fast_added": fast_added, "boxes": all_list}),
        encoding="utf-8",
    )
    print(f"QWEN3_R65_REFINE_FAST_OK fast5_valid={sum(1 for v in fast5_ref.values() if v['cons_bb'])} med10_valid={sum(1 for v in med10_ref.values() if v['cons_bb'])} all_eval_boxes={len(all_list)}", flush=True)


def do_train(arm: str) -> None:
    proto = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    kd_cfg = proto["kd_params"]
    temp = float(kd_cfg["temperature"])
    alpha_ce = float(kd_cfg["alpha_ce"])
    alpha_kd = float(kd_cfg["alpha_kd"])
    teach_by_spec = json.loads((RAW_DIR / "stage1_qwen3_r65_teacher_soft_targets.json").read_text(encoding="utf-8"))["targets"]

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
    tok_ids7 = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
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
    assert len(vis_lora_params) == 2 * exp_vis
    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))

    optimizer = bnb.optim.AdamW8bit(lora_params, lr=peak_lr, weight_decay=0.01)
    total_updates = len(records) // ga
    assert total_updates == expected_updates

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
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], KD_HALO2_PROMPT, rec["target_text"])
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
                assert int(sel_labels[0].item()) in CLASS_TOKEN_IDS
                loss_ce = F.cross_entropy(sel_logits, sel_labels)
                t_dict = teach_by_spec[str(rec["spec_idx"])]
                p_t = torch.tensor([t_dict[cn] for cn in CLASS_NAMES], dtype=torch.float32, device="cuda:0")
                p_t_T = F.softmax(torch.log(torch.clamp(p_t, min=1e-5)) / temp, dim=-1)
                log_p_s_T = F.log_softmax(sel_logits[0, tok_ids7] / temp, dim=-1)
                loss_kd = F.kl_div(log_p_s_T, p_t_T, reduction="sum") * (temp * temp)
                loss = (alpha_ce * loss_ce + alpha_kd * loss_kd) / float(ga)
            loss.backward()
            acc_loss += float(loss.item())
            del out, shift_logits, shift_labels, valid, sel_logits, sel_labels, loss_ce, loss_kd, loss, dev, labels, enc, p_t, p_t_T, log_p_s_T
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(1 for _, p in vis_lora_params if p.grad is not None and p.grad.detach().abs().max().item() > 0.0)
            assert vis_nonzero_grads_step1 >= exp_vis
            print(f"[R65_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{2*exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (110, 220, 330, 440, 550):
            print(f"[QWEN3_R65_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hook_h.remove()
    ckpt_dir = ADAPTERS_DIR / f"qwen3_r65_{arm}_step550"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts = {
        "step_550": {
            "step": 550, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
        "kd_temp": temp, "alpha_ce": alpha_ce, "alpha_kd": alpha_kd,
        "expected_vis_modules": exp_vis, "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts,
    }
    (RAW_DIR / f"stage1_qwen3_r65_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R65_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro550={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_ver7_kd(only: Optional[str] = None) -> None:
    proto = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    kcp = proto["kd_crop_params"]
    eval_boxes = json.loads((CACHE_DIR / "r65_all_eval_boxes.json").read_text(encoding="utf-8"))["boxes"]
    arm_names = ("armA_r65_ver384_kd_s70", "armB_r65_ver384_kd_s71")

    if only is None:
        t0_all = time.perf_counter()
        for arm in arm_names:
            part_p = RAW_DIR / f"r65_ver7_part_{arm}.json"
            if not part_p.exists():
                rc = subprocess.call([sys.executable, __file__, "rescore_ver7_kd", "--only", arm])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"
        part_a = json.loads((RAW_DIR / f"r65_ver7_part_{arm_names[0]}.json").read_text(encoding="utf-8"))
        part_b = json.loads((RAW_DIR / f"r65_ver7_part_{arm_names[1]}.json").read_text(encoding="utf-8"))
        fast_ref = json.loads((RAW_DIR / "stage1_qwen3_r65_fast_pools_refined.json").read_text(encoding="utf-8"))

        scores_a = part_a["scores"]
        scores_b = part_b["scores"]
        scores_out: Dict[str, Any] = {}
        for item in eval_boxes:
            rk = item["key"]
            pa0, pa2, pa4 = scores_a[rk]["rot0"], scores_a[rk]["tta2"], scores_a[rk]["tta4"]
            pb4 = scores_b[rk]["tta4"]
            kd2 = {cn: round(0.5 * (pa4[cn] + pb4[cn]), 5) for cn in CLASS_NAMES}

            def _pack(pm: Dict[str, float]) -> Dict[str, Any]:
                pm_r = {cn: round(float(pm[cn]), 5) for cn in CLASS_NAMES}
                bc = max(CLASS_NAMES, key=lambda cn: pm_r[cn])
                return {"probs": pm_r, "best_cls": bc, "best_p": pm_r[bc]}

            scores_out[rk] = {
                "armA_rot0": _pack(pa0),
                "armA_tta2": _pack(pa2),
                "armA_tta4": _pack(pa4),
                "kd2_tta4": _pack(kd2),
            }

        timing_summary = {
            "armA_single_pass_ms": part_a["mean_single_pass_ms"],
            "armB_single_pass_ms": part_b["mean_single_pass_ms"],
            "fast5_s1_timing": proto["fast5_meta"]["s1_timing"],
            "fast5_ref_wall_by_suite": fast_ref["fast5_ref_wall_by_suite"],
            "med10_s1_timing": proto["med10_meta"]["s1_timing"],
            "med10_extra_ref_wall_by_suite": fast_ref["med10_extra_ref_wall_by_suite"],
        }
        wall_s = round(time.perf_counter() - t0_all, 2)
        (RAW_DIR / "stage1_qwen3_r65_ver7_kd_scores.json").write_text(
            json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "timing_summary": timing_summary, "scores": scores_out}),
            encoding="utf-8",
        )
        print(f"QWEN3_R65_RESCORE_VER7_KD_OK unique_boxes={len(scores_out)} single_pass_ms={part_a['mean_single_pass_ms']} wall_s={wall_s}", flush=True)
        return

    assert only in arm_names
    part_p = RAW_DIR / f"r65_ver7_part_{only}.json"
    if part_p.exists():
        return

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    rec = json.loads((RAW_DIR / f"stage1_qwen3_r65_{only}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_550"]
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    scores_arm: Dict[str, Any] = {}
    n_passes = 0
    for i, item in enumerate(eval_boxes, start=1):
        rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
        ip = ip_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        im = img_cache[ip]
        probs_list = []
        for rot_k in range(4):
            crop = render_tight_halo_crop_384(
                im, bb, out_size=int(kcp["out_size"]), context_scale=float(kcp["context_scale"]),
                min_crop_side=float(kcp["min_crop_side"]), halo_pad=int(kcp["halo_pad"]),
                red_width=int(kcp["red_width"]), rot_k=rot_k, apply_aug=False
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": KD_HALO2_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 144
            with torch.inference_mode():
                out = model(**inputs)
                logits = out.logits[0, -1, tok_ids].float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            del inputs, out, logits
            n_passes += 1
            probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
        scores_arm[rk] = {
            "rot0": probs_list[0],
            "tta2": {cn: 0.5 * (probs_list[0][cn] + probs_list[2][cn]) for cn in CLASS_NAMES},
            "tta4": {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES},
        }
        if i % 300 == 0 or i == len(eval_boxes):
            print(f"[R65_VER7_{only}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = time.perf_counter() - t0
    part_p.write_text(json.dumps({"mean_single_pass_ms": round(1000.0 * wall_s / max(1, n_passes), 2), "scores": scores_arm}), encoding="utf-8")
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
    proto = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    r63_pools = json.loads(pathlib.Path(proto["cached_files"]["r63_pools"]["path"]).read_text(encoding="utf-8"))["pools"]
    rot270_cons = json.loads(pathlib.Path(proto["cached_files"]["r64_rot270_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    fast_ref = json.loads((RAW_DIR / "stage1_qwen3_r65_fast_pools_refined.json").read_text(encoding="utf-8"))

    heavy_pools: Dict[str, Any] = dict(r63_pools)
    for k, rec in rot270_cons.items():
        heavy_pools[k] = {
            "suite": rec["suite"], "case_id": rec["case_id"], "src": "rot270",
            "ref_cls_counts": rec["ref_cls_counts"],
            "tta8": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
        }
    heavy_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in heavy_pools.values():
        heavy_by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

    fast5_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in fast_ref["fast5_ref"].values():
        fast5_by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

    med10_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in fast_ref["med10_ref"].values():
        med10_by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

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
    r64_rot270_sc = json.loads(pathlib.Path(proto["cached_files"]["r64_rot270_ver8_cls6_tta4"]["path"]).read_text(encoding="utf-8"))
    rot270_ver = r64_rot270_sc["ver8_scores"]
    rot270_cls6 = r64_rot270_sc["cls6_scores"]
    r63_cls6 = json.loads(pathlib.Path(proto["cached_files"]["r63_cls384_bal_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r64_ver6 = json.loads(pathlib.Path(proto["cached_files"]["r64_ver6_halo_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r65_kd = json.loads((RAW_DIR / "stage1_qwen3_r65_ver7_kd_scores.json").read_text(encoding="utf-8"))["scores"]

    def _get_ver12_probs(rk: str) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        p64 = r64_ver6[rk]["tta4"]["probs"]
        p65 = r65_kd[rk]["kd2_tta4"]["probs"]
        pc6 = r63_cls6[rk]["tta4"]["probs"] if rk in r63_cls6 else rot270_cls6[rk]["tta4"]["probs"]
        for vm in (rot270_ver, r62_ver, r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                return rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"], p64, p65, pc6
        p57 = r57_ver[rk]["tta4"]["probs"]
        p55 = r55_ver[rk]["tta4"]["probs"]
        if rk in r54_ver:
            p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
        elif rk in z_ver:
            p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
        else:
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
        return p49, p52, p55, p57, p64, p65, pc6

    def _score_fast_mode(rk: str, vmode: str) -> Dict[str, float]:
        return r65_kd[rk][vmode]["probs"]

    # (tname, pool_kind, allowed_srcs, min_v_map, vmode, sel_ind, th_map)
    configs = [
        ("r65_fast_tierS_1lora_rot0", "fast5", {"fast5"}, {"fast5": 1}, "armA_rot0", False, {"fast5": 0.50}),
        ("r65_fast_tierS_1lora_tta4", "fast5", {"fast5"}, {"fast5": 1}, "armA_tta4", False, {"fast5": 0.50}),
        ("r65_fast_tierM_2view_1stu_tta2", "med10", {"med10"}, {"med10": 1}, "armA_tta2", False, {"med10": 0.48}),
        ("r65_fast_tierM_2view_kd2_tta4", "med10", {"med10"}, {"med10": 1}, "kd2_tta4", False, {"med10": 0.48}),
        ("r65_kd1_only_u14_v3_rot0", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "armA_rot0", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r65_kd2_only_u14_v3_p48", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "kd2_tta4", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r65_ens12kd_u8_v2_p52", "heavy", {"u8"}, {"u8": 2}, "ens12kd", False, {"u8": 0.52}),
        ("r65_ens12kdhr_u8only_v3_p50", "heavy", {"u8"}, {"u8": 3}, "ens12kdhr", False, {"u8": 0.50}),
        ("r65_ens12kd_u14_v3_p48_a65_r58", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "ens12kd", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r65_ens12kdhr_u14_v4_p45_a60_r55", "heavy", {"u8", "z", "rot"}, {"u8": 4, "z": 4, "rot": 4}, "ens12kdhr", False, {"u8": 0.45, "z": 0.60, "rot": 0.55}),
        ("r65_ens12kdhr_u16strict_v3_p48", "heavy", {"u8", "z", "rot", "rot270"}, {"u8": 3, "z": 3, "rot": 3, "rot270": 5}, "ens12kdhr", False, {"u8": 0.48, "z": 0.65, "rot": 0.58, "rot270": 0.66}),
        ("r65_ens12kdhr_selind_u16strict_v4", "heavy", {"u8", "z", "rot", "rot270"}, {"u8": 4, "z": 4, "rot": 4, "rot270": 5}, "ens12kdhr", True, {"u8": 0.45, "z": 0.60, "rot": 0.55, "rot270": 0.65}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, pool_kind, allowed_srcs, min_v_map, vmode, sel_ind, th_map in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    if pool_kind == "fast5":
                        items = [{"src": "fast5", "cons_bb": x["cons_bb"], "votes": x["ref_votes"]} for x in fast5_by_sc.get((sname, cid), [])]
                    elif pool_kind == "med10":
                        items = [{"src": "med10", "cons_bb": x["cons_bb"], "votes": x["ref_votes"]} for x in med10_by_sc.get((sname, cid), [])]
                    else:
                        items = [{"src": x["src"], "cons_bb": x["tta8"]["cons_bb"], "votes": int(x["tta8"]["ref_votes"])} for x in heavy_by_sc.get((sname, cid), [])]

                    for it in items:
                        src, bb, votes = it["src"], it["cons_bb"], it["votes"]
                        if src not in allowed_srcs or bb is None or votes < min_v_map[src]:
                            continue
                        rk = _box_key(sname, cid, bb)
                        if vmode in ("armA_rot0", "armA_tta2", "armA_tta4", "kd2_tta4"):
                            pv = _score_fast_mode(rk, vmode)
                            p65_kd2, pc6 = pv, {}
                        else:
                            p49, p52, p55, p57, p64, p65_kd2, pc6 = _get_ver12_probs(rk)
                            if vmode == "ens12kd":
                                pv = {c: 0.15*p49[c] + 0.18*p52[c] + 0.14*p55[c] + 0.19*p57[c] + 0.14*p64[c] + 0.20*p65_kd2[c] for c in CLASS_NAMES}
                            else:
                                pv = {c: 0.12*p49[c] + 0.16*p52[c] + 0.12*p55[c] + 0.22*p57[c] + 0.14*p64[c] + 0.24*p65_kd2[c] for c in CLASS_NAMES}

                        bc = max(CLASS_NAMES, key=lambda c: pv[c])
                        bp = pv[bc]
                        th = th_map[src]
                        keep = (bc != "none" and bp >= th)

                        if sel_ind and votes >= 5:
                            p_obj = 1.0 - pv["none"]
                            p65_ind_cond = p65_kd2["inductor"] / max(0.10, 1.0 - p65_kd2["none"])
                            if p_obj >= 0.66 and pc6.get("inductor", 0.0) >= 0.78 and p65_ind_cond >= 0.22:
                                if not keep or bp < 0.56:
                                    keep = True
                                    bc = "inductor"
                                    bp = max(bp, 0.58 * p_obj)

                        if keep:
                            cands.append({"label": bc, "bbox_xyxy": bb, "score": bp})

                    kept = _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r65_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R65_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r65_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R65_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st_p = sub.add_parser("compute_teacher_soft_targets")
    st_p.add_argument("--only", default=None)
    sub.add_parser("refine_fast_pools")
    tr = sub.add_parser("train")
    tr.add_argument("--arm", required=True)
    sv = sub.add_parser("rescore_ver7_kd")
    sv.add_argument("--only", default=None)
    sub.add_parser("apply_stage2")

    args = ap.parse_args()
    if args.cmd == "compute_teacher_soft_targets":
        do_compute_teacher_soft_targets(args.only)
    elif args.cmd == "refine_fast_pools":
        do_refine_fast_pools()
    elif args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "rescore_ver7_kd":
        do_rescore_ver7_kd(args.only)
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
