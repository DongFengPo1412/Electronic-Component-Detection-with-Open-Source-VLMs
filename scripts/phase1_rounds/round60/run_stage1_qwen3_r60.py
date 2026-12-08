"""Phase 1 Round 60: Stage-1 Multi-Orientation 90/180-deg Expansion + 2-Stage 384px TTA + Ver-8."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import pathlib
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
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
R60_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R40_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS, R57_SCRIPTS, R58_SCRIPTS, R60_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import _rot_box_ccw90_1000  # noqa: E402
from build_phase1_round57_protocol import render_redbox_crop_384 as render_r57_crop  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from build_phase1_round60_protocol import inv_rot_stage1_768  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R60_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129")
RAW_DIR = CACHE_DIR / "raw"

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


def do_infer_rot_stage1(adapter_key: str) -> None:
    proto = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    assert adapter_key in proto["stage1_ckpts"], f"Unknown Stage-1 adapter: {adapter_key}"
    rp = proto["rot_stage1_params"]
    rots = [int(x) for x in rp["rots"]]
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
        out_p = RAW_DIR / f"stage1_qwen3_r60_{adapter_key}_rot12_raw_{sname}.jsonl"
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
        print(f"[R60_ROT_{adapter_key}] finished {sname} passes={total_passes} boxes={total_boxes} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model, base_model
    torch.cuda.empty_cache()
    print(f"QWEN3_R60_STAGE1_ROT_{adapter_key.upper()}_OK passes={total_passes} boxes={total_boxes} wall_s={time.perf_counter()-t0:.1f}", flush=True)


def do_extract_rot_new() -> None:
    proto = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    dedup_iou = float(proto["rot_stage1_params"]["dedup_iou"])

    u8 = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(proto["cached_files"]["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u10_by_sc: Dict[Tuple[str, str], List[List[float]]] = {}
    for c in u8 + zn:
        u10_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c["bbox_xyxy"])

    raw_new_by_sc: Dict[Tuple[str, str], List[List[float]]] = {}
    tot_raw = 0
    for ad in ("r22", "r27"):
        for sname, _, _ in SUITE_INPUTS:
            p = RAW_DIR / f"stage1_qwen3_r60_{ad}_rot12_raw_{sname}.jsonl"
            assert p.exists(), f"Missing {p}"
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                cid = row["case_id"]
                existing = u10_by_sc.get((sname, cid), [])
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
                "key": f"rot|{sname}|{cid}|{idx}",
                "suite": sname, "case_id": cid, "src": "rot",
                "bbox_xyxy": mean_bb, "s1_votes": len(cl),
            })
            by_suite_cnt[sname] = by_suite_cnt.get(sname, 0) + 1

    out_p = CACHE_DIR / "r60_rot_new_candidates.json"
    out_p.write_text(json.dumps({"total_raw_rot_boxes": tot_raw, "count": len(cands), "by_suite": by_suite_cnt, "candidates": cands}, indent=2), encoding="utf-8")
    print(f"QWEN3_R60_EXTRACT_ROT_NEW_OK count={len(cands)} raw={tot_raw} by_suite={by_suite_cnt}", flush=True)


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


def do_refine_rot_tta(arm: str, phase: str) -> None:
    proto = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["refiners_r58"], f"Unknown arm: {arm}"
    ckpt = proto["refiners_r58"][arm]
    cp = proto["crop_params"]

    cands = json.loads((CACHE_DIR / "r60_rot_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    if phase == "02":
        rots = (0, 2)
        target_cands = cands
    elif phase == "13":
        rots = (1, 3)
        r02_a = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_A_R58}_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
        r02_b = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_B_R58}_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
        target_cands = []
        for c in cands:
            k = c["key"]
            has_any = any(e["bbox_xyxy"] is not None for e in r02_a.get(k, {}).values()) or any(e["bbox_xyxy"] is not None for e in r02_b.get(k, {}).values())
            if has_any:
                target_cands.append(c)
    else:
        raise ValueError(phase)

    tasks = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"], rk) for c in target_cands for rk in rots]
    print(f"[R60_REF_{arm}_P{phase}] cands={len(target_cands)}/{len(cands)} tasks={len(tasks)}", flush=True)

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
        print(f"[R60_REF_{arm}_P{phase}] selected bs={bs}", flush=True)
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
    torch.cuda.empty_cache()
    out_p = RAW_DIR / f"stage1_qwen3_r60_{arm}_rot{phase}_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "phase": phase, "tasks": len(tasks), "valid": valid_cnt, "none": none_cnt, "wall_seconds": wall_s, "by_cand": by_cand}), encoding="utf-8")
    print(f"QWEN3_R60_REFINE_{arm.upper()}_P{phase}_OK tasks={len(tasks)} valid={valid_cnt} none={none_cnt} wall_s={wall_s}", flush=True)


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
            pair_ious = [_iou(boxes[a], boxes[b]) for p, a in enumerate(c_idx) for b in c_idx[p + 1:]]
            mean_iou = sum(pair_ious) / max(1, len(pair_ious))
        sc = (len(c_idx), mean_iou)
        if sc > best_score:
            best_score = sc
            best_cluster = c_idx
    cons_bb = [round(sum(boxes[j][d] for j in best_cluster) / len(best_cluster), 2) for d in range(4)]
    return cons_bb, len(best_cluster), n


def do_fuse_and_rescore_rot() -> None:
    proto = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    cands = json.loads((CACHE_DIR / "r60_rot_new_candidates.json").read_text(encoding="utf-8"))["candidates"]

    a02 = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_A_R58}_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    b02 = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_B_R58}_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    a13 = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_A_R58}_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]
    b13 = json.loads((RAW_DIR / f"stage1_qwen3_r60_{ARM_B_R58}_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]

    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads(pathlib.Path(proto["cached_files"]["r59_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    consensus_map: Dict[str, Any] = {}
    new_boxes: Dict[str, Tuple[str, str, List[float]]] = {}
    n_valid = 0

    for c in cands:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        boxes: List[List[float]] = []
        for tmap in (a02, b02, a13, b13):
            for entry in tmap.get(k, {}).values():
                if entry["bbox_xyxy"] is not None:
                    boxes.append(entry["bbox_xyxy"])
        cons_bb, ref_votes, tot_valid = _fuse_multiview_boxes(boxes, cluster_iou=0.45)
        consensus_map[k] = {
            "cons_bb": cons_bb, "ref_votes": ref_votes, "total_valid": tot_valid,
            "suite": sname, "case_id": cid, "src": "rot",
        }
        if cons_bb is not None:
            n_valid += 1
            rk = _box_key(sname, cid, cons_bb)
            if rk not in r57_ver and rk not in r58_ver and rk not in r59_ver and rk not in new_boxes:
                new_boxes[rk] = (sname, cid, cons_bb)

    (RAW_DIR / "stage1_qwen3_r60_rot_tta8_consensus.json").write_text(
        json.dumps({"total_rot_cands": len(cands), "cons_valid": n_valid, "consensus": consensus_map}), encoding="utf-8"
    )
    box_list = [(rk, *new_boxes[rk]) for rk in sorted(new_boxes.keys())]
    print(f"[R60_FUSE] cons_valid={n_valid}/{len(cands)} unique_new_boxes={len(box_list)}", flush=True)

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
            if i % 200 == 0 or i == len(box_list):
                print(f"[R60_VER8_{vname}] {i}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_ver_t4[vname] = vt4
        del model, base_model
        gc.collect()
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
    (RAW_DIR / "stage1_qwen3_r60_ver8_tta4.json").write_text(
        json.dumps({"unique_new_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8"
    )
    print(f"QWEN3_R60_RESCORE_VER8_OK unique_new_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    wbf_iou = float(proto["nms_params"]["wbf_iou"])

    r59_cons = json.loads(pathlib.Path(proto["cached_files"]["r59_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r60_cons = json.loads((RAW_DIR / "stage1_qwen3_r60_rot_tta8_consensus.json").read_text(encoding="utf-8"))["consensus"]

    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in list(r59_cons.values()) + list(r60_cons.values()):
        if rec["cons_bb"] is not None:
            by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads(pathlib.Path(proto["cached_files"]["r59_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r60_ver = json.loads((RAW_DIR / "stage1_qwen3_r60_ver8_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, ver_mode: str) -> Dict[str, Any]:
        for vm in (r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                p49, p52, p55, p57 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"]
                break
        else:
            p57 = r57_ver[rk]["tta4"]["probs"]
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
        else:
            raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    # (tname, allowed_srcs, min_votes, ver_mode, fusion, th_by_src)
    configs = [
        ("r60_u10_v3_ens8hr_p48_a65", {"u8", "z"}, 3, "ens8hr", "nms", {"u8": 0.48, "z": 0.65}),
        ("r60_u10_v3_ens8hr_p46_a62", {"u8", "z"}, 3, "ens8hr", "nms", {"u8": 0.46, "z": 0.62}),
        ("r60_u10_v4_ens8_p45_a60", {"u8", "z"}, 4, "ens8", "nms", {"u8": 0.45, "z": 0.60}),
        ("r60_u10_v3_u8only_ens8hr_p50", {"u8"}, 3, "ens8hr", "nms", {"u8": 0.50}),
        ("r60_u14_v3_ens8_p48_a65_r65", {"u8", "z", "rot"}, 3, "ens8", "nms", {"u8": 0.48, "z": 0.65, "rot": 0.65}),
        ("r60_u14_v3_ens8_p48_a65_r58", {"u8", "z", "rot"}, 3, "ens8", "nms", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r60_u14_v3_ens8hr_p48_a65_r65", {"u8", "z", "rot"}, 3, "ens8hr", "nms", {"u8": 0.48, "z": 0.65, "rot": 0.65}),
        ("r60_u14_v3_ens8hr_p48_a65_r58", {"u8", "z", "rot"}, 3, "ens8hr", "nms", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r60_u14_v3_ens8hr_p46_a62_r55", {"u8", "z", "rot"}, 3, "ens8hr", "nms", {"u8": 0.46, "z": 0.62, "rot": 0.55}),
        ("r60_u14_v4_ens8hr_p45_a60_r55", {"u8", "z", "rot"}, 4, "ens8hr", "nms", {"u8": 0.45, "z": 0.60, "rot": 0.55}),
        ("r60_u14_v2_u8r_ens8hr_p52_r62", {"u8", "rot"}, 2, "ens8hr", "nms", {"u8": 0.52, "rot": 0.62}),
        ("r60_u14_v3_ens8hr_wbf_p48", {"u8", "z", "rot"}, 3, "ens8hr", "wbf", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, allowed_srcs, min_votes, ver_mode, fusion, th_map in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for rec in by_sc.get((sname, cid), []):
                        if rec["src"] not in allowed_srcs or int(rec["ref_votes"]) < min_votes:
                            continue
                        th = th_map[rec["src"]]
                        bb = rec["cons_bb"]
                        sc = _score_box(_box_key(sname, cid, bb), ver_mode)
                        if sc["best_cls"] != "none" and sc["best_p"] >= th:
                            cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})
                    kept = _wbf_scored(cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r60_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R60_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r60_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R60_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("infer_rot_stage1")
    s1.add_argument("--adapter", required=True)
    sub.add_parser("extract_rot_new")
    sr = sub.add_parser("refine_rot_tta")
    sr.add_argument("--arm", required=True)
    sr.add_argument("--phase", required=True)
    sub.add_parser("fuse_and_rescore_rot_ver8")
    sub.add_parser("apply_stage2")
    args = ap.parse_args()
    if args.cmd == "infer_rot_stage1":
        do_infer_rot_stage1(args.adapter)
    elif args.cmd == "extract_rot_new":
        do_extract_rot_new()
    elif args.cmd == "refine_rot_tta":
        do_refine_rot_tta(args.arm, args.phase)
    elif args.cmd == "fuse_and_rescore_rot_ver8":
        do_fuse_and_rescore_rot()
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
