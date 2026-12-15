"""Prepare Round 76 corpora:
1. crop7_v3_train_1080.json: 1,080 448x448 crops (context_scale=1.8, min_side=96.0) with hard shifted negatives
2. r76_q3_eval_inputs_only.json (gt_included=False) + sealed_r76_diag_gt.json
3. protocol.json frozen in artifacts
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import PAD_RGB, compute_board_roi  # noqa: E402
from prepare_r74_corpora import load_fics_gt, sample_random_bg  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R74_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters")
R75_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213")
R76_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213")
R76_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round76-20261213")

SEED = 76
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset(
    {"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"}
)
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")


def render_redbox_crop_aug(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 448,
    context_scale: float = 1.8,
    min_side: float = 96.0,
    aug: str = "orig",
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
    elif aug != "orig":
        raise ValueError(f"Unsupported aug={aug}")

    rx1 = max(0.0, min(out_size - 3.0, rx1))
    ry1 = max(0.0, min(out_size - 3.0, ry1))
    rx2 = max(rx1 + 3.0, min(out_size - 1.0, rx2))
    ry2 = max(ry1 + 3.0, min(out_size - 1.0, ry2))
    ImageDraw.Draw(out).rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=3)
    return out


def sample_shifted_hard_bg_r76(
    gt_boxes: List[List[float]],
    roi_box: List[int],
    n: int,
    rng: random.Random,
    *,
    iou_min: float = 0.05,
    iou_max: float = 0.30,
) -> List[List[float]]:
    rx1, ry1, rx2, ry2 = roi_box
    out: List[List[float]] = []
    tries = 0
    while len(out) < n and tries < n * 120 and gt_boxes:
        tries += 1
        g = rng.choice(gt_boxes)
        bw, bh = max(8.0, g[2] - g[0]), max(8.0, g[3] - g[1])
        mode = tries % 3
        if mode == 0:
            dx = rng.choice([-1, 1]) * rng.uniform(0.55, 1.15) * bw
            dy = rng.uniform(-0.35, 0.35) * bh
            cand = [g[0] + dx, g[1] + dy, g[2] + dx, g[3] + dy]
        elif mode == 1:
            dx = rng.uniform(-0.35, 0.35) * bw
            dy = rng.choice([-1, 1]) * rng.uniform(0.55, 1.15) * bh
            cand = [g[0] + dx, g[1] + dy, g[2] + dx, g[3] + dy]
        else:
            dx = rng.choice([-1, 1]) * rng.uniform(0.55, 1.15) * bw
            dy = rng.choice([-1, 1]) * rng.uniform(0.55, 1.15) * bh
            cand = [g[0] + dx, g[1] + dy, g[2] + dx, g[3] + dy]
        cand = [round(v, 2) for v in cand]
        if cand[0] < rx1 or cand[1] < ry1 or cand[2] > rx2 or cand[3] > ry2:
            continue
        max_ov = max(cleanroom_box_iou(cand, gg) for gg in gt_boxes)
        if iou_min <= max_ov <= iou_max:
            out.append(cand)
    return out


def select_stratified_with_augs(
    items: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
    augs: Tuple[str, ...] = ("orig", "hflip", "vflip", "rot180"),
) -> List[Dict[str, Any]]:
    picked: List[Dict[str, Any]] = []
    for aug in augs:
        if len(picked) >= target_n:
            break
        by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_fam[it["family_id"]].append({**it, "aug": aug})
        for fam in by_fam:
            rng.shuffle(by_fam[fam])
        fams = sorted(by_fam.keys())
        while len(picked) < target_n:
            progressed = False
            for fam in fams:
                if len(picked) >= target_n:
                    break
                if by_fam[fam]:
                    picked.append(by_fam[fam].pop())
                    progressed = True
            if not progressed:
                break
    assert len(picked) == target_n, f"Shortfall selecting {target_n}: got {len(picked)}"
    return picked


def main() -> None:
    rng = random.Random(SEED)
    R76_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus_dir = R76_CACHE / "corpus"
    tr_dir = corpus_dir / "crop7v3_train"
    diag_dir = corpus_dir / "crop7v3_diag"
    q3_s2_dir = corpus_dir / "q3_s1_600_crops448"
    for d in (tr_dir, diag_dir, q3_s2_dir):
        d.mkdir(parents=True, exist_ok=True)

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
                {
                    "side_id": sid,
                    "board_id": e["board_id"],
                    "family_id": e["family_id"],
                    "label": a["label"],
                    "bbox": a["bbox"],
                }
            )
        for nb in sample_random_bg(roi_box, gt_bbs, 10, rng):
            rand_bg_pool.append(
                {"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": nb}
            )
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 16, rng, iou_min=0.05, iou_max=0.30):
            shift_bg_pool.append(
                {"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": sb}
            )

    quotas = {
        "capacitor": 220,
        "resistor": 220,
        "ic": 120,
        "diode": 120,
        "transistor": 100,
        "inductor": 80,
    }
    selected: List[Dict[str, Any]] = []
    for cls, q in quotas.items():
        selected.extend(select_stratified_with_augs(by_class_pool[cls], q, rng))
    selected.extend(select_stratified_with_augs(rand_bg_pool, 80, rng))
    selected.extend(select_stratified_with_augs(shift_bg_pool, 140, rng))
    assert len(selected) == 1080, f"Expected 1080 crops, got {len(selected)}"
    rng.shuffle(selected)

    by_sid: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, it in enumerate(selected):
        by_sid[it["side_id"]].append((idx, it))

    crop_records: List[Dict[str, Any]] = [None] * len(selected)  # type: ignore[list-item]
    class_counts: Counter = Counter()
    fam_counts: Counter = Counter()

    for sid, pairs in sorted(by_sid.items()):
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for idx, it in pairs:
                out_p = tr_dir / f"tr76_{idx:04d}_{sid}_{it['label']}_{it['aug']}.png"
                render_redbox_crop_aug(
                    rgb, it["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=it["aug"]
                ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr76_{idx:04d}",
                    "side_id": sid,
                    "board_id": it["board_id"],
                    "family_id": it["family_id"],
                    "label": it["label"],
                    "aug": it["aug"],
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_PROMPT,
                    "target_text": it["label"],
                }
                class_counts[it["label"]] += 1
                fam_counts[it["family_id"]] += 1

    tr_crop_p = corpus_dir / "crop7_v3_train_1080.json"
    tr_stats = {
        "total": len(crop_records),
        "out_size": 448,
        "context_scale": 1.8,
        "min_side": 96.0,
        "class_counts": dict(sorted(class_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
    }
    tr_crop_p.write_text(
        json.dumps({"schema_version": "r76_crop7_v3_1080_v1", "seed": SEED, "stats": tr_stats, "crops": crop_records}, indent=2),
        encoding="utf-8",
    )

    # 2. Eval inputs: (a) 113 R75 Qwen3 600-tile proposals rendered at 448px + (b) 141 unseen s20_front diag crops
    r75_q3_props_p = R75_CACHE / "raw" / "r75_qwen3_s1_600_proposals.json"
    r75_q3_props = json.loads(r75_q3_props_p.read_text(encoding="utf-8"))["post_nms_boxes"]

    assert_not_sealed_board("s20")
    assert_not_sealed_path(S20_TIF)
    s20_roi = compute_board_roi(S20_TIF, roi_pad=32, white_thresh=248)["roi_box"]
    s20_gt = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["s20_front_gt"]["annotations"]
    assert len(s20_gt) == 111
    s20_gt_bbs = [a["bbox"] for a in s20_gt]
    s20_bg_rand = sample_random_bg(s20_roi, s20_gt_bbs, 15, rng)
    s20_bg_shift = sample_shifted_hard_bg_r76(s20_gt_bbs, s20_roi, 15, rng, iou_min=0.05, iou_max=0.25)
    assert len(s20_bg_rand) == 15 and len(s20_bg_shift) == 15

    q3_props_448: List[Dict[str, Any]] = []
    diag_in: List[Dict[str, Any]] = []
    diag_gt: Dict[str, Any] = {}

    with Image.open(S20_TIF) as im:
        s20_rgb = im.convert("RGB")
        for i, p in enumerate(r75_q3_props):
            cid = f"q3prop448_{i:04d}"
            out_p = q3_s2_dir / f"{cid}.png"
            render_redbox_crop_aug(s20_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(out_p, format="PNG")
            q3_props_448.append(
                {
                    "crop_id": cid,
                    "orig_label": p["label"],
                    "bbox": p["bbox"],
                    "score": p.get("score", 1.0),
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                }
            )

        diag_items = [("gt", a["label"], a["bbox"]) for a in s20_gt] + [("bg_rand", "background", bb) for bb in s20_bg_rand] + [("bg_shift", "background", bb) for bb in s20_bg_shift]
        for i, (kind, lbl, bb) in enumerate(diag_items):
            cid = f"s20gt448_{i:03d}"
            out_p = diag_dir / f"{cid}.png"
            render_redbox_crop_aug(s20_rgb, bb, out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(out_p, format="PNG")
            diag_in.append({"crop_id": cid, "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
            diag_gt[cid] = {"label": lbl, "is_background": (lbl == "background"), "kind": kind}

    assert len(diag_in) == 141
    eval_in_p = corpus_dir / "r76_q3_eval_inputs_only.json"
    eval_in_p.write_text(
        json.dumps(
            {
                "schema_version": "r76_eval_inputs_only_v1",
                "gt_included": False,
                "qwen3_s20_proposals_448": q3_props_448,
                "s20_oracle_crop7_diag_448": diag_in,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sealed_diag_p = corpus_dir / "sealed_r76_diag_gt.json"
    sealed_diag_p.write_text(
        json.dumps({"schema_version": "r76_sealed_diag_gt_v1", "gt_by_crop": diag_gt}, indent=2),
        encoding="utf-8",
    )

    q3_s1_600_json = R75_CACHE / "corpus" / "q3_s1_train_600.json"
    protocol = {
        "round": "phase1_round76",
        "seed": SEED,
        "objective": "Track A: Qwen3 448px lossless-vision Crop7-v3 (1080 crops, context=1.8) + Track B: Qwen2 600-tile Stage-1 + frozen qwen2_crop7_v2",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "train_pool_sides": len(train_entries),
        "crop7_v3_train": {"path": str(tr_crop_p), "sha256": file_sha256(tr_crop_p), "stats": tr_stats},
        "r76_q3_eval_inputs_only": {
            "path": str(eval_in_p),
            "sha256": file_sha256(eval_in_p),
            "proposals": len(q3_props_448),
            "diag": len(diag_in),
            "gt_included": False,
        },
        "qwen2_s1_train_600_source": {"path": str(q3_s1_600_json), "sha256": file_sha256(q3_s1_600_json)},
        "r75_q3_s1_600_proposals_source": {"path": str(r75_q3_props_p), "sha256": file_sha256(r75_q3_props_p)},
        "r74_qwen2_crop7_v2_adapter": str(R74_ADAPTERS / "qwen2_crop7_v2"),
        "arms": [
            "qwen3_r76_s1_600_crop7v3_pure",
            "qwen2_r76_s1_600",
            "qwen2_r76_s1_600_2stage_pure",
        ],
    }
    (R76_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print("crop7_v3_train stats:", json.dumps(tr_stats))
    print(f"eval_inputs: proposals={len(q3_props_448)} diag={len(diag_in)}")
    print("STEP1_R76_OK")


if __name__ == "__main__":
    main()
