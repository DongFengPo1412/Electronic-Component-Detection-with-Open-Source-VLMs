"""Phase 1 Round 63 Protocol: 1:1:1:1:1:1 Balanced Tight-Crop (2.0x/72px @384px) Pure 6-Class Specialist + Refiner Votes."""
from __future__ import annotations

import io
import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R58_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\raw")
R59_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129\raw")
R60_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\raw")
R62_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round62-20261129\phase1_round62_frozen_protocol.json")
R62_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round62-20261129")
R62_RAW = R62_CACHE / "raw"

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129")

SIX_CLASSES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic"]
CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F",
}
TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def render_specialist6_crop_384(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 384,
    context_scale: float = 2.0,
    min_crop_side: float = 72.0,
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
    if apply_aug and rng is not None and rng.random() < 0.75:
        resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.72, 1.30))
        resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.74, 1.30))
        resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.65, 1.35))
        resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.55, 1.40))
        arr = np.asarray(resized, dtype=np.float32)
        gains = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12)], dtype=np.float32)
        resized = Image.fromarray(np.clip(arr * gains, 0.0, 255.0).astype(np.uint8))
        if rng.random() < 0.30:
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(58, 94))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")

    rx1 = max(1, min(out_size - 2, int(round((x1 - ix1) * out_size / float(cw)))))
    ry1 = max(1, min(out_size - 2, int(round((y1 - iy1) * out_size / float(ch)))))
    rx2 = max(rx1 + 2, min(out_size - 2, int(round((x2 - ix1) * out_size / float(cw)))))
    ry2 = max(ry1 + 2, min(out_size - 2, int(round((y2 - iy1) * out_size / float(ch)))))
    ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=(255, 32, 32), width=3)

    for _ in range(rot_k % 4):
        resized = resized.transpose(Image.Transpose.ROTATE_90)
    return resized


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _build_crops_for_seed(
    seed: int,
    fics_pool: Dict[str, List[Tuple[str, List[float]]]],
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, Any]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    samples: List[Dict[str, Any]] = []

    for cn in SIX_CLASSES:
        for dom_name, pool_map in (("fics", fics_pool), ("fpic", fpic_pool)):
            raw_list = list(pool_map[cn])
            assert len(raw_list) > 0, f"Empty {dom_name} pool for {cn}"
            weighted: List[Tuple[str, List[float]]] = []
            for tp, bb in raw_list:
                weighted.append((tp, bb))
                if max(bb[2] - bb[0], bb[3] - bb[1]) < 40.0:
                    weighted.append((tp, bb))
            rng.shuffle(weighted)
            for i in range(150):
                if i > 0 and i % len(weighted) == 0:
                    rng.shuffle(weighted)
                tp, gt_bb = weighted[i % len(weighted)]
                x1, y1, x2, y2 = gt_bb
                bw, bh = x2 - x1, y2 - y1
                cand = list(gt_bb)
                for _ in range(20):
                    dx1, dy1 = rng.uniform(-0.08, 0.08) * bw, rng.uniform(-0.08, 0.08) * bh
                    dx2, dy2 = rng.uniform(-0.08, 0.08) * bw, rng.uniform(-0.08, 0.08) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.65:
                        cand = trial
                        break
                samples.append({"tile_path": tp, "bbox_xyxy": cand, "label": cn, "letter": CLS_TO_LETTER[cn], "domain": dom_name, "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 1800

    records: List[Dict[str, Any]] = []
    cls_counts: Dict[str, int] = defaultdict(int)
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_specialist6_crop_384(
            img_cache[tp], s["bbox_xyxy"], out_size=384, context_scale=2.0, min_crop_side=72.0,
            rot_k=s["rot_k"], rng=rng, apply_aug=True,
        )
        out_img = crops_dir / f"crop_{idx:04d}.png"
        crop.save(out_img, format="PNG")
        records.append({"idx": idx, "image_path": str(out_img), "label": s["label"], "target_text": s["letter"], "domain": s["domain"]})
        cls_counts[s["label"]] += 1

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {"total": len(records), "per_class": dict(cls_counts)}


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]

    fics_pool: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    seen_boxes = set()
    train_boards = set()

    for st in steps:
        for ms in st["micro_steps"]:
            train_boards.add(ms["physical_board"])
            if ms["category"] not in ("six", "target"):
                continue
            tp = ms["tile_png_path"]
            is_fics = ms["physical_board"].startswith("s")
            for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                lbl = m.group(5)
                if lbl not in SIX_CLASSES:
                    continue
                dedup_k = (tp, lbl, round(x1, 1), round(y1, 1))
                if dedup_k in seen_boxes:
                    continue
                seen_boxes.add(dedup_k)
                (fics_pool if is_fics else fpic_pool)[lbl].append((tp, [x1, y1, x2, y2]))

    eval_boards = set()
    for p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0, f"Board overlap: {train_boards & eval_boards}"

    for cn in SIX_CLASSES:
        assert len(fics_pool[cn]) > 0 and len(fpic_pool[cn]) > 0, f"Zero pool for {cn}"

    img_cache: Dict[str, Image.Image] = {}
    s66_stats = _build_crops_for_seed(66, fics_pool, fpic_pool, CACHE_DIR / "crops_train_s66", CACHE_DIR / "crops_train_s66.json", img_cache)
    s67_stats = _build_crops_for_seed(67, fics_pool, fpic_pool, CACHE_DIR / "crops_train_s67", CACHE_DIR / "crops_train_s67.json", img_cache)

    p62 = json.loads(R62_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(p62["cached_files"])
    for k, p in (
        ("r62_tta12_consensus", R62_RAW / "stage1_qwen3_r62_tta12_consensus.json"),
        ("r62_ver10_tta4", R62_RAW / "stage1_qwen3_r62_ver10_tta4.json"),
    ):
        assert p.exists(), f"Missing R62 file: {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Aggregate 12-view Refiner class votes + tta8 & tta12 consensus boxes (Zero GT Read)
    r58_p1a = json.loads((R58_RAW / "stage1_qwen3_r58_armA_r58_ref384_vis_s60_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p1b = json.loads((R58_RAW / "stage1_qwen3_r58_armB_r58_ref384_vis_s61_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p2a = json.loads((R58_RAW / "stage1_qwen3_r58_armA_r58_ref384_vis_s60_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    r58_p2b = json.loads((R58_RAW / "stage1_qwen3_r58_armB_r58_ref384_vis_s61_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    r59_tta_a = json.loads((R59_RAW / "stage1_qwen3_r59_armA_r58_ref384_vis_s60_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r59_tta_b = json.loads((R59_RAW / "stage1_qwen3_r59_armB_r58_ref384_vis_s61_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r59_cons = json.loads(pathlib.Path(cached_files["r59_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]

    r60_a02 = json.loads((R60_RAW / "stage1_qwen3_r60_armA_r58_ref384_vis_s60_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_b02 = json.loads((R60_RAW / "stage1_qwen3_r60_armB_r58_ref384_vis_s61_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_a13 = json.loads((R60_RAW / "stage1_qwen3_r60_armA_r58_ref384_vis_s60_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_b13 = json.loads((R60_RAW / "stage1_qwen3_r60_armB_r58_ref384_vis_s61_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_cons = json.loads(pathlib.Path(cached_files["r60_rot_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]

    r62_a = json.loads((R62_RAW / "stage1_qwen3_r62_armA_r62_ref384v4_vis_s64_tta02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r62_b = json.loads((R62_RAW / "stage1_qwen3_r62_armB_r62_ref384v4_vis_s65_tta02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r62_cons = json.loads(pathlib.Path(cached_files["r62_tta12_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r62_anc = json.loads((R62_CACHE / "r62_active_u14_anchors.json").read_text(encoding="utf-8"))["anchors"]

    u10_r59_anc = {a["key"]: a for a in json.loads(pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129\r59_active_anchors.json").read_text(encoding="utf-8"))["anchors"]}

    pools: Dict[str, Any] = {}
    eval_map: Dict[str, Dict[str, Any]] = {}

    def _add_cls(cnts: Dict[str, int], lbl: Optional[str]) -> None:
        if lbl in SIX_CLASSES:
            cnts[lbl] = cnts.get(lbl, 0) + 1

    for anc in r62_anc:
        k, sname, cid, src = anc["key"], anc["suite"], anc["case_id"], anc["src"]
        cls_cnts: Dict[str, int] = {}

        if src != "rot":
            r59_a_info = u10_r59_anc[k]
            if r59_a_info["kind"] == "r58_any":
                for p1 in (r58_p1a.get(k), r58_p1b.get(k)):
                    if p1 and p1.get("refined_bbox_xyxy") is not None:
                        _add_cls(cls_cnts, p1.get("label"))
                if r59_a_info.get("b58") is not None:
                    for b0 in r59_a_info.get("rot0_boxes", []):
                        pass  # P1 already captured; also check P2 if shifted
                    for p2d in (r58_p2a, r58_p2b):
                        for e in p2d.values():
                            if e["suite"] == sname and e["case_id"] == cid and e.get("refined_bbox_xyxy") is not None:
                                if _iou(e["refined_bbox_xyxy"], r59_a_info["b58"]) >= 0.65:
                                    _add_cls(cls_cnts, e.get("label"))
            for tmap in (r59_tta_a, r59_tta_b):
                for e in tmap.get(k, {}).values():
                    if e["bbox_xyxy"] is not None:
                        _add_cls(cls_cnts, e.get("label"))
            t8_rec = r59_cons[k]
            tta8_info = {"cons_bb": t8_rec["cons_bb"], "ref_votes": int(t8_rec["ref_votes"])}
        else:
            for tmap in (r60_a02, r60_b02, r60_a13, r60_b13):
                for e in tmap.get(k, {}).values():
                    if e["bbox_xyxy"] is not None:
                        _add_cls(cls_cnts, e.get("label"))
            t8_rec = r60_cons[k]
            tta8_info = {"cons_bb": t8_rec["cons_bb"], "ref_votes": int(t8_rec["ref_votes"])}

        for tmap in (r62_a, r62_b):
            for e in tmap.get(k, {}).values():
                if e["bbox_xyxy"] is not None:
                    _add_cls(cls_cnts, e.get("label"))

        t12_sub = r62_cons[k]["tta12"]
        tta12_info = {"cons_bb": t12_sub["cons_bb"], "ref_votes": int(t12_sub["ref_votes"])}

        pools[k] = {
            "suite": sname, "case_id": cid, "src": src,
            "ref_cls_counts": cls_cnts, "tta8": tta8_info, "tta12": tta12_info,
        }
        for sub in (tta8_info, tta12_info):
            bb = sub["cons_bb"]
            if bb is not None:
                rk = _box_key(sname, cid, bb)
                if rk not in eval_map:
                    eval_map[rk] = {"key": rk, "suite": sname, "case_id": cid, "bbox_xyxy": bb}

    pools_p = CACHE_DIR / "r63_refiner_votes_and_pools.json"
    write_json(pools_p, {"total_anchors": len(pools), "pools": pools})
    eval_list = [eval_map[k] for k in sorted(eval_map.keys())]
    eval_p = CACHE_DIR / "r63_eval_boxes.json"
    write_json(eval_p, {"total": len(eval_list), "boxes": eval_list})

    proto = {
        "schema_version": "phase1_round63_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "pool_counts": {
            "fics": {cn: len(fics_pool[cn]) for cn in SIX_CLASSES},
            "fpic": {cn: len(fpic_pool[cn]) for cn in SIX_CLASSES},
        },
        "crop_params": {"out_size": 384, "context_scale": 2.0, "min_crop_side": 72.0, "red_width": 3, "expected_visual_tokens": 144},
        "nms_params": p62["nms_params"],
        "pools_file": str(pools_p),
        "pools_sha256": sha256_file(pools_p),
        "eval_boxes_file": str(eval_p),
        "eval_boxes_sha256": sha256_file(eval_p),
        "arms": {
            "armA_r63_cls384_bal_s66": {
                "seed": 66, "manifest": str(CACHE_DIR / "crops_train_s66.json"), "stats": s66_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
            "armB_r63_cls384_bal_s67": {
                "seed": 67, "manifest": str(CACHE_DIR / "crops_train_s67.json"), "stats": s67_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
        },
        "cached_files": cached_files,
        "template_files": p62["template_files"],
    }
    write_json(ART_DIR / "phase1_round63_frozen_protocol.json", proto)
    print(f"R63_PROTOCOL_OK board_overlap=0 anchors={len(pools)} eval_boxes={len(eval_list)} s66={s66_stats}", flush=True)


if __name__ == "__main__":
    main()
