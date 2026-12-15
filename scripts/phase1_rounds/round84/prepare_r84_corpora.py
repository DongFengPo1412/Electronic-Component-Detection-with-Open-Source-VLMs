"""Prepare Round 84 corpora & 4-view evaluation inputs (no GT read for eval):
1. Built-in unit assertion verifying PIL rotation/flip box coordinate math (orig, rot90, rot180, rot270, hflip, vflip).
2. Pure-train crop7_v5_train_1680.json (504x504, ctx=2.0, min_side=112.0, +5% unoccluding red box width=2, 6-way augs).
3. Track A eval inputs: 607 R83 proposals x 4 rotations (448px ctx=1.8, matching Crop7-v4) = 2,428 views.
4. Track B eval inputs: 607 R83 proposals x 4 rotations (504px ctx=2.0, +5% box_expand, width=2, matching Crop7-v5) = 2,428 views.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R76_SCRIPTS, R80_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import PAD_RGB, compute_board_roi  # noqa: E402
from prepare_r74_corpora import load_fics_gt, sample_random_bg  # noqa: E402
from prepare_r76_corpora import sample_shifted_hard_bg_r76, select_stratified_with_augs  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN, jitter_bbox_realistic  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R82_S20_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_s20_nf4_b4_s2_inputs_only.json")
R83_5B_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round83-20261213\inputs\r83_5board_nf4b4_s2_inputs_only.json")

R84_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213")
R84_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213")

SEED = 84
CROP7_V4_PROMPT = (
    "Classify the electronic component inside the red box in this zoomed PCB crop. "
    "Use package and pin cues: capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often dark with printed digits), "
    "inductor (wire coil, ferrite bead, or chunky shielded core), "
    "diode (2-terminal body with cathode stripe/band), "
    "transistor (3-terminal SOT-23/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip), or "
    "background (empty PCB/via/pad/misaligned). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
CROP7_V5_PROMPT = (
    "Classify the electronic component inside the red frame in this high-resolution zoomed PCB crop. "
    "Carefully inspect leads/pins (do NOT confuse 3-lead SOT-23/TO transistors with >=4-lead SOIC/QFP/BGA ICs, or 2-lead diodes with resistors) "
    "and nearby silkscreen markings if visible (C=capacitor, R=resistor, L/FB=inductor, D=diode, Q=transistor, U=ic): "
    "capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often with digits or black film), "
    "inductor (wire coil, ferrite bead, or chunky shielded/toroid core), "
    "diode (2-terminal body with polarity band/cathode stripe), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/TSSOP/QFP/BGA chip), or "
    "background (empty PCB/via/trace/misaligned). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)

SIDE_TIF_MAP: Dict[str, Path] = {
    "s1_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s1\DSLR\img\s1_front.tif"),
    "s2_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s2\DSLR\img\s2_front.tif"),
    "s3_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s3\DSLR\img\s3_front.tif"),
    "s4_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s4\DSLR\img\s4_front.tif"),
    "s20_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif"),
    "s30_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s30\DSLR\img\s30_front.tif"),
}


def render_redbox_crop_v5(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 504,
    context_scale: float = 2.0,
    min_side: float = 112.0,
    aug: str = "orig",
    box_expand: float = 0.05,
    box_width: int = 2,
    bright_factor: float = 1.0,
    contrast_factor: float = 1.0,
) -> Image.Image:
    img_w, img_h = board_rgb.size
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    side = max(float(min_side), context_scale * max(bw, bh))
    sx1, sy1 = cx - 0.5 * side, cy - 0.5 * side
    sx2, sy2 = sx1 + side, sy1 + side

    side_i = max(2, int(round(side)))
    canvas = Image.new("RGB", (side_i, side_i), PAD_RGB)
    cx1, cy1 = max(0, int(math.floor(sx1))), max(0, int(math.floor(sy1)))
    cx2, cy2 = min(img_w, int(math.ceil(sx2))), min(img_h, int(math.ceil(sy2)))
    if cx2 > cx1 and cy2 > cy1:
        sub = board_rgb.crop((cx1, cy1, cx2, cy2))
        canvas.paste(sub, (int(round(cx1 - sx1)), int(round(cy1 - sy1))))

    out = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    rx1 = ((bx1 - sx1) / side) * out_size
    ry1 = ((by1 - sy1) / side) * out_size
    rx2 = ((bx2 - sx1) / side) * out_size
    ry2 = ((by2 - sy1) / side) * out_size

    if aug == "hflip":
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rx1, rx2 = out_size - rx2, out_size - rx1
    elif aug == "vflip":
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        ry1, ry2 = out_size - ry2, out_size - ry1
    elif aug == "rot90":
        out = out.transpose(Image.Transpose.ROTATE_90)
        rx1, ry1, rx2, ry2 = ry1, out_size - rx2, ry2, out_size - rx1
    elif aug == "rot180":
        out = out.transpose(Image.Transpose.ROTATE_180)
        rx1, rx2 = out_size - rx2, out_size - rx1
        ry1, ry2 = out_size - ry2, out_size - ry1
    elif aug == "rot270":
        out = out.transpose(Image.Transpose.ROTATE_270)
        rx1, ry1, rx2, ry2 = out_size - ry2, rx1, out_size - ry1, rx2
    elif aug != "orig":
        raise ValueError(f"Unsupported aug={aug}")

    if box_expand > 0.0:
        pad = box_expand * max(rx2 - rx1, ry2 - ry1)
        rx1 -= pad
        ry1 -= pad
        rx2 += pad
        ry2 += pad

    if abs(bright_factor - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(bright_factor)
    if abs(contrast_factor - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast_factor)

    rx1 = max(0.0, min(out_size - 3.0, rx1))
    ry1 = max(0.0, min(out_size - 3.0, ry1))
    rx2 = max(rx1 + 3.0, min(out_size - 1.0, rx2))
    ry2 = max(ry1 + 3.0, min(out_size - 1.0, ry2))
    ImageDraw.Draw(out).rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=box_width)
    return out


def unit_test_rotations() -> None:
    """Verify exact geometric alignment of rotated/flipped red boxes against asymmetric object."""
    canvas = Image.new("RGB", (400, 400), (20, 20, 20))
    box = [130.0, 140.0, 240.0, 195.0]
    ImageDraw.Draw(canvas).rectangle(box, fill=(255, 255, 255))
    for aug in ("orig", "rot90", "rot180", "rot270", "hflip", "vflip"):
        rendered = render_redbox_crop_v5(canvas, box, out_size=400, context_scale=2.0, min_side=112.0, aug=aug, box_expand=0.0, box_width=2)
        arr = np.asarray(rendered)
        white_mask = (arr[:, :, 0] > 230) & (arr[:, :, 1] > 230) & (arr[:, :, 2] > 230)
        red_mask = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
        wy, wx = np.where(white_mask)
        ry, rx = np.where(red_mask)
        wbox = [float(wx.min()), float(wy.min()), float(wx.max()), float(wy.max())]
        rbox = [float(rx.min()), float(ry.min()), float(rx.max()), float(ry.max())]
        iou = cleanroom_box_iou(wbox, rbox)
        assert iou >= 0.90, f"Rotation box mismatch for aug={aug}: wbox={wbox} rbox={rbox} iou={iou:.4f}"
    print("UNIT_TEST_ROTATION_BOXES_OK (all 6 augs IoU >= 0.90)")


def main() -> None:
    t0 = time.perf_counter()
    unit_test_rotations()

    for sub in ("scripts", "corpus/crop7v5_train", "inputs/v4_rot4", "inputs/v5_rot4", "adapters", "raw"):
        (R84_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R84_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Build pure-train crop7_v5_train_1680.json (1,680 crops)
    rng = random.Random(SEED)
    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e.get("r68_role") == "train_pool"]
    assert len(train_entries) == 19

    by_class_pool: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    rand_bg_pool: List[Dict[str, Any]] = []
    shift_bg_pool: List[Dict[str, Any]] = []
    side_meta: Dict[str, Dict[str, Any]] = {}

    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        side_meta[sid] = {"tif_path": tif_p, "board_id": e["board_id"], "family_id": e["family_id"], "roi_box": roi_box}
        gt_bbs = [a["bbox"] for a in anns]
        for a in anns:
            by_class_pool[a["label"]].append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": a["label"], "bbox": a["bbox"]})
        for nb in sample_random_bg(roi_box, gt_bbs, 10, rng):
            rand_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": nb})
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 16, rng, iou_min=0.05, iou_max=0.30):
            shift_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": sb})

    quotas = {"capacitor": 266, "resistor": 266, "ic": 240, "diode": 240, "transistor": 260, "inductor": 168}
    augs_6 = ("orig", "rot90", "rot180", "rot270", "hflip", "vflip")
    selected: List[Dict[str, Any]] = []
    for cls, q in quotas.items():
        selected.extend(select_stratified_with_augs(by_class_pool[cls], q, rng, augs=augs_6))
    selected.extend(select_stratified_with_augs(rand_bg_pool, 80, rng, augs=augs_6))
    selected.extend(select_stratified_with_augs(shift_bg_pool, 160, rng, augs=augs_6))
    assert len(selected) == 1680, f"Expected 1680, got {len(selected)}"
    rng.shuffle(selected)

    by_sid: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, it in enumerate(selected):
        by_sid[it["side_id"]].append((idx, it))

    crop_records: List[Dict[str, Any]] = [None] * len(selected)  # type: ignore[list-item]
    class_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    jittered_count = 0

    for sid, pairs in sorted(by_sid.items()):
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            for idx, it in pairs:
                bb = it["bbox"]
                did_jit = False
                if it["label"] != "background" and (idx % 2 == 1):
                    bb, did_jit = jitter_bbox_realistic(bb, iw, ih, rng)
                    if did_jit:
                        jittered_count += 1
                bf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                cf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                out_p = R84_CACHE / "corpus" / "crop7v5_train" / f"tr84_{idx:04d}_{sid}_{it['label']}_{it['aug']}.png"
                if not out_p.is_file():
                    render_redbox_crop_v5(
                        rgb, bb, out_size=504, context_scale=2.0, min_side=112.0, aug=it["aug"], box_expand=0.05, box_width=2, bright_factor=bf, contrast_factor=cf
                    ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr84_{idx:04d}",
                    "side_id": sid,
                    "board_id": it["board_id"],
                    "family_id": it["family_id"],
                    "label": it["label"],
                    "aug": it["aug"],
                    "jittered": did_jit,
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_V5_PROMPT,
                    "target_text": it["label"],
                }
                class_counts[it["label"]] += 1
                fam_counts[it["family_id"]] += 1

    tr_crop_p = R84_CACHE / "corpus" / "crop7_v5_train_1680.json"
    tr_stats = {
        "total": len(crop_records),
        "jittered_positives": jittered_count,
        "out_size": 504,
        "context_scale": 2.0,
        "min_side": 112.0,
        "box_expand": 0.05,
        "box_width": 2,
        "class_counts": dict(sorted(class_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
    }
    tr_crop_p.write_text(json.dumps({"schema_version": "r84_crop7_v5_1680_v1", "seed": SEED, "stats": tr_stats, "crops": crop_records}, indent=2), encoding="utf-8")

    # 2. Load frozen 607 R83 proposals (490 R83 + 117 R82 s20_front) & render 4-view inputs for Track A & Track B
    r83_d = json.loads(R83_5B_IN.read_text(encoding="utf-8"))
    r82_d = json.loads(R82_S20_IN.read_text(encoding="utf-8"))
    assert r83_d.get("gt_included") is False and r82_d.get("gt_included") is False
    props_607 = r83_d["proposals"] + r82_d["proposals"]
    assert len(props_607) == 607, f"Expected 607 proposals, got {len(props_607)}"

    props_by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
        props_by_side[p["side_id"]].append(p)

    v4_views: List[Dict[str, Any]] = []
    v5_views: List[Dict[str, Any]] = []
    rot4 = ("orig", "rot90", "rot180", "rot270")

    for sid in ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"):
        tif_p = SIDE_TIF_MAP[sid]
        assert_not_sealed_path(tif_p)
        v4_dir = R84_CACHE / "inputs" / "v4_rot4" / sid
        v5_dir = R84_CACHE / "inputs" / "v5_rot4" / sid
        v4_dir.mkdir(parents=True, exist_ok=True)
        v5_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for p in props_by_side[sid]:
                cid = p["crop_id"]
                for view_tag in rot4:
                    p4 = v4_dir / f"{cid}__{view_tag}.png"
                    if not p4.is_file():
                        render_redbox_crop_v5(
                            board_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=view_tag, box_expand=0.0, box_width=3
                        ).save(p4, format="PNG")
                    v4_views.append(
                        {
                            "view_id": f"{cid}__{view_tag}",
                            "crop_id": cid,
                            "view": view_tag,
                            "side_id": sid,
                            "board_id": p["board_id"],
                            "orig_label": p["orig_label"],
                            "bbox": p["bbox"],
                            "image_path": str(p4),
                            "image_sha256": file_sha256(p4),
                        }
                    )
                    p5 = v5_dir / f"{cid}__{view_tag}.png"
                    if not p5.is_file():
                        render_redbox_crop_v5(
                            board_rgb, p["bbox"], out_size=504, context_scale=2.0, min_side=112.0, aug=view_tag, box_expand=0.05, box_width=2
                        ).save(p5, format="PNG")
                    v5_views.append(
                        {
                            "view_id": f"{cid}__{view_tag}",
                            "crop_id": cid,
                            "view": view_tag,
                            "side_id": sid,
                            "board_id": p["board_id"],
                            "orig_label": p["orig_label"],
                            "bbox": p["bbox"],
                            "image_path": str(p5),
                            "image_sha256": file_sha256(p5),
                        }
                    )

    assert len(v4_views) == 2428 and len(v5_views) == 2428
    v4_in_p = R84_CACHE / "inputs" / "r84_607_v4_rot4_inputs_only.json"
    v5_in_p = R84_CACHE / "inputs" / "r84_607_v5_rot4_inputs_only.json"
    v4_in_p.write_text(json.dumps({"schema_version": "r84_v4_rot4_v1", "gt_included": False, "proposals_count": 607, "views_count": 2428, "proposals": props_607, "views": v4_views}, indent=2), encoding="utf-8")
    v5_in_p.write_text(json.dumps({"schema_version": "r84_v5_rot4_v1", "gt_included": False, "proposals_count": 607, "views_count": 2428, "proposals": props_607, "views": v5_views}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r84_protocol_v1",
        "round": "phase1_round84",
        "title": "Pin/Silkscreen-Unoccluded 504px Crop7-v5 & 4-View Calibrated Rotation-TTA on Frozen 607 R83 Proposals (583 GT)",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_eval_prepare": False,
        "crop7_v5_train_1680": {"path": str(tr_crop_p), "sha256": file_sha256(tr_crop_p), "stats": tr_stats},
        "eval_inputs": {
            "v4_rot4_2428": {"path": str(v4_in_p), "sha256": file_sha256(v4_in_p)},
            "v5_rot4_2428": {"path": str(v5_in_p), "sha256": file_sha256(v5_in_p)},
        },
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R84_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R84_OK train=1680 eval_views=2428x2 wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
