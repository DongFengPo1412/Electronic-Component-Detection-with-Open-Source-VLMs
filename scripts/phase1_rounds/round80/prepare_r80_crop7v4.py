"""Prepare Round 80 Jittered Package-Cue Crop7-v4 Training Corpus (1,260 crops)
and merge frozen 6-board 608 proposal crops (zero GT read during eval).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageEnhance

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R76_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import PAD_RGB, compute_board_roi  # noqa: E402
from prepare_r74_corpora import load_fics_gt, sample_random_bg  # noqa: E402
from prepare_r76_corpora import sample_shifted_hard_bg_r76, select_stratified_with_augs  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R76_EVAL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\corpus\r76_q3_eval_inputs_only.json")
R77_EVAL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_q3_s2_inputs_only.json")
R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R80_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round80-20261213")

SEED = 80
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset(
    {"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"}
)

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


def jitter_bbox_realistic(bb: List[float], img_w: int, img_h: int, rng: random.Random) -> Tuple[List[float], bool]:
    bx1, by1, bx2, by2 = [float(v) for v in bb]
    bw, bh = max(4.0, bx2 - bx1), max(4.0, by2 - by1)
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    for _ in range(40):
        nw = bw * rng.uniform(0.86, 1.18)
        nh = bh * rng.uniform(0.86, 1.18)
        ncx = cx + rng.uniform(-0.10, 0.10) * bw
        ncy = cy + rng.uniform(-0.10, 0.10) * bh
        x1 = max(0.0, min(img_w - 4.0, ncx - 0.5 * nw))
        y1 = max(0.0, min(img_h - 4.0, ncy - 0.5 * nh))
        x2 = max(x1 + 3.0, min(float(img_w), ncx + 0.5 * nw))
        y2 = max(y1 + 3.0, min(float(img_h), ncy + 0.5 * nh))
        cand = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
        iou = cleanroom_box_iou(cand, bb)
        if 0.60 <= iou <= 0.92:
            return cand, True
    return list(bb), False


def render_crop7v4(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 448,
    context_scale: float = 1.8,
    min_side: float = 96.0,
    aug: str = "orig",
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
    elif aug == "rot180":
        out = out.transpose(Image.Transpose.ROTATE_180)
        rx1, rx2 = out_size - rx2, out_size - rx1
        ry1, ry2 = out_size - ry2, out_size - ry1

    if abs(bright_factor - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(bright_factor)
    if abs(contrast_factor - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast_factor)

    rx1 = max(0.0, min(out_size - 3.0, rx1))
    ry1 = max(0.0, min(out_size - 3.0, ry1))
    rx2 = max(rx1 + 3.0, min(out_size - 1.0, rx2))
    ry2 = max(ry1 + 3.0, min(out_size - 1.0, ry2))
    ImageDraw.Draw(out).rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=3)
    return out


def main() -> None:
    rng = random.Random(SEED)
    R80_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus_dir = R80_CACHE / "corpus"
    tr_dir = corpus_dir / "crop7v4_train"
    tr_dir.mkdir(parents=True, exist_ok=True)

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
            by_class_pool[a["label"]].append(
                {"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": a["label"], "bbox": a["bbox"]}
            )
        for nb in sample_random_bg(roi_box, gt_bbs, 10, rng):
            rand_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": nb})
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 16, rng, iou_min=0.05, iou_max=0.30):
            shift_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": sb})

    quotas = {"capacitor": 240, "resistor": 240, "ic": 140, "diode": 160, "transistor": 140, "inductor": 120}
    augs_ext = ("orig", "hflip", "vflip", "rot180", "orig", "hflip")
    selected: List[Dict[str, Any]] = []
    for cls, q in quotas.items():
        selected.extend(select_stratified_with_augs(by_class_pool[cls], q, rng, augs=augs_ext))
    selected.extend(select_stratified_with_augs(rand_bg_pool, 80, rng))
    selected.extend(select_stratified_with_augs(shift_bg_pool, 140, rng))
    assert len(selected) == 1260, f"Expected 1260 crops, got {len(selected)}"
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
                out_p = tr_dir / f"tr80_{idx:04d}_{sid}_{it['label']}_{it['aug']}.png"
                render_crop7v4(
                    rgb, bb, out_size=448, context_scale=1.8, min_side=96.0, aug=it["aug"], bright_factor=bf, contrast_factor=cf
                ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr80_{idx:04d}",
                    "side_id": sid,
                    "board_id": it["board_id"],
                    "family_id": it["family_id"],
                    "label": it["label"],
                    "aug": it["aug"],
                    "jittered": did_jit,
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_V4_PROMPT,
                    "target_text": it["label"],
                }
                class_counts[it["label"]] += 1
                fam_counts[it["family_id"]] += 1

    tr_crop_p = corpus_dir / "crop7_v4_train_1260.json"
    tr_stats = {
        "total": len(crop_records),
        "jittered_positives": jittered_count,
        "out_size": 448,
        "context_scale": 1.8,
        "min_side": 96.0,
        "class_counts": dict(sorted(class_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
    }
    tr_crop_p.write_text(
        json.dumps({"schema_version": "r80_crop7_v4_1260_v1", "seed": SEED, "stats": tr_stats, "crops": crop_records}, indent=2),
        encoding="utf-8",
    )

    # Merge existing GT-free 608 448px proposals across all 6 DSLR_DEV_6FAM boards
    r77_props = json.loads(R77_EVAL_IN.read_text(encoding="utf-8"))["proposals"]
    r76_props = json.loads(R76_EVAL_IN.read_text(encoding="utf-8"))["qwen3_s20_proposals_448"]
    merged_608: List[Dict[str, Any]] = []
    for p in r77_props:
        ip = Path(p["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == p["image_sha256"]
        merged_608.append(p)
    for p in r76_props:
        ip = Path(p["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == p["image_sha256"]
        merged_608.append({**p, "side_id": "s20_front", "board_id": "s20"})

    assert len(merged_608) == 608, f"Expected 608 proposals, got {len(merged_608)}"
    ev_in_p = corpus_dir / "r80_6board_608_inputs_only.json"
    ev_in_p.write_text(
        json.dumps({"schema_version": "r80_6board_608_inputs_only_v1", "gt_included": False, "total": len(merged_608), "proposals": merged_608}, indent=2),
        encoding="utf-8",
    )

    protocol = {
        "round": "phase1_round80",
        "seed_base": SEED,
        "seeds": [101, 202, 303],
        "objective": "3-Seed Reproducibility & Jittered Package-Cue Crop7-v4 Weak-Class Breakthrough across 6 Families (583 GT)",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "crop7_v4_train_1260": {"path": str(tr_crop_p), "sha256": file_sha256(tr_crop_p), "stats": tr_stats},
        "eval_6board_608_inputs": {"path": str(ev_in_p), "sha256": file_sha256(ev_in_p), "gt_included": False, "total": 608},
        "arms": ["qwen3_r80_crop7v4_s101", "qwen3_r80_crop7v4_s202", "qwen3_r80_crop7v4_s303", "qwen3_r80_crop7v4_3seed_vote"],
    }
    (R80_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("crop7_v4_train stats:", json.dumps(tr_stats))
    print("STEP1_R80_OK total_eval_proposals=608")


if __name__ == "__main__":
    main()
