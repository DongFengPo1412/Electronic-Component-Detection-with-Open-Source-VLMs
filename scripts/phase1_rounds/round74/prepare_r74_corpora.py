"""Prepare 320x320 realistic-ratio Crop7-v2 + DeepSeek zoomed 256x256 jittered single-box corpora for Round 74."""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256
from pcb_vlm.data.fics_dslr import FICS_RAW_TO_CANONICAL, parse_component_location, validate_box_within_image
from dslr_lib_r70 import PAD_RGB, compute_board_roi

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R71_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round71-20261213")
R72_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round72-20261213")
R74_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213")
R74_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round74-20261213")

SEED = 74
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset({"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"})

CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
DS_ZOOM_PROMPT_TPL = (
    "Locate the {cls} in this zoomed PCB image. Output ONLY valid JSON: "
    '{{"bbox_2d":[x1,y1,x2,y2]}} with integer coordinates in [0,1000], or null if absent.'
)


def render_redbox_crop(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 320,
    context_scale: float = 2.5,
    min_side: float = 128.0,
    hflip: bool = False,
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

    if hflip:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rx1, rx2 = out_size - rx2, out_size - rx1

    rx1 = max(0.0, min(out_size - 2.0, rx1))
    ry1 = max(0.0, min(out_size - 2.0, ry1))
    rx2 = max(rx1 + 2.0, min(out_size - 1.0, rx2))
    ry2 = max(ry1 + 2.0, min(out_size - 1.0, ry2))
    ImageDraw.Draw(out).rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=2)
    return out


def render_jittered_zoom_box(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    other_same_class: List[List[float]],
    rng: random.Random,
    *,
    out_size: int = 256,
    op: str = "orig",
) -> Optional[Tuple[Image.Image, List[int]]]:
    """Crop a jittered square containing target bbox cleanly (no red box), return (256x256 img, norm1000 bbox)."""
    img_w, img_h = board_rgb.size
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    side = rng.uniform(max(200.0, 2.0 * max(bw, bh)), max(280.0, 3.4 * max(bw, bh)))

    # Ensure target bbox stays inside [0.12*side, 0.88*side]
    min_sx1 = bx2 - 0.88 * side
    max_sx1 = bx1 - 0.12 * side
    min_sy1 = by2 - 0.88 * side
    max_sy1 = by1 - 0.12 * side
    if max_sx1 <= min_sx1 or max_sy1 <= min_sy1:
        return None

    for _ in range(12):
        sx1 = rng.uniform(min_sx1, max_sx1)
        sy1 = rng.uniform(min_sy1, max_sy1)
        sx2, sy2 = sx1 + side, sy1 + side
        # Avoid bringing another instance of the SAME class fully inside the zoom window
        clash = any(
            min(ob[2], sx2) > max(ob[0], sx1) and min(ob[3], sy2) > max(ob[1], sy1)
            for ob in other_same_class
        )
        if clash:
            continue

        side_i = max(2, int(round(side)))
        canvas = Image.new("RGB", (side_i, side_i), PAD_RGB)
        cx1, cy1 = max(0, int(math.floor(sx1))), max(0, int(math.floor(sy1)))
        cx2, cy2 = min(img_w, int(math.ceil(sx2))), min(img_h, int(math.ceil(sy2)))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        canvas.paste(board_rgb.crop((cx1, cy1, cx2, cy2)), (int(round(cx1 - sx1)), int(round(cy1 - sy1))))
        out = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)

        nx1 = max(0, min(1000, int(round(((bx1 - sx1) / side) * 1000.0))))
        ny1 = max(0, min(1000, int(round(((by1 - sy1) / side) * 1000.0))))
        nx2 = max(0, min(1000, int(round(((bx2 - sx1) / side) * 1000.0))))
        ny2 = max(0, min(1000, int(round(((by2 - sy1) / side) * 1000.0))))
        if op == "hflip":
            out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            nx1, nx2 = 1000 - nx2, 1000 - nx1
        elif op == "vflip":
            out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            ny1, ny2 = 1000 - ny2, 1000 - ny1
        if nx2 > nx1 + 5 and ny2 > ny1 + 5:
            return out, [nx1, ny1, nx2, ny2]
    return None


def load_fics_gt(tif_p: Path, csv_p: Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(tif_p)
    assert_not_sealed_path(csv_p)
    with Image.open(tif_p) as im:
        w, h = im.size
    anns: List[Dict[str, Any]] = []
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rt = (r.get("component_type") or "").strip()
            if rt not in FICS_RAW_TO_CANONICAL:
                continue
            _, bb, _ = parse_component_location(r.get("component_location") or "")
            validate_box_within_image(bb, w, h)
            anns.append({"ann_id": len(anns) + 1, "label": FICS_RAW_TO_CANONICAL[rt], "bbox": [float(v) for v in bb]})
    return anns


def sample_random_bg(roi_box: List[int], gt_boxes: List[List[float]], n: int, rng: random.Random) -> List[List[float]]:
    rx1, ry1, rx2, ry2 = roi_box
    out: List[List[float]] = []
    tries = 0
    while len(out) < n and tries < n * 80:
        tries += 1
        bw, bh = rng.uniform(35.0, 155.0), rng.uniform(35.0, 155.0)
        if rx2 - rx1 <= bw + 20 or ry2 - ry1 <= bh + 20:
            continue
        x1 = rng.uniform(rx1 + 10.0, rx2 - bw - 10.0)
        y1 = rng.uniform(ry1 + 10.0, ry2 - bh - 10.0)
        cand = [round(x1, 2), round(y1, 2), round(x1 + bw, 2), round(y1 + bh, 2)]
        if all(cleanroom_box_iou(cand, g) < 0.15 for g in gt_boxes):
            out.append(cand)
    return out


def sample_shifted_hard_bg(gt_boxes: List[List[float]], roi_box: List[int], n: int, rng: random.Random) -> List[List[float]]:
    rx1, ry1, rx2, ry2 = roi_box
    out: List[List[float]] = []
    tries = 0
    while len(out) < n and tries < n * 60 and gt_boxes:
        tries += 1
        g = rng.choice(gt_boxes)
        bw, bh = g[2] - g[0], g[3] - g[1]
        dx = rng.choice([-1, 1]) * rng.uniform(0.8, 1.4) * bw
        dy = rng.choice([-1, 1]) * rng.uniform(0.8, 1.4) * bh
        cand = [round(g[0] + dx, 2), round(g[1] + dy, 2), round(g[2] + dx, 2), round(g[3] + dy, 2)]
        if cand[0] < rx1 or cand[1] < ry1 or cand[2] > rx2 or cand[3] > ry2:
            continue
        max_ov = max(cleanroom_box_iou(cand, gg) for gg in gt_boxes)
        if 0.0 <= max_ov <= 0.25:
            out.append(cand)
    return out


def main() -> None:
    rng = random.Random(SEED)
    R74_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tr_dir = R74_CACHE / "corpus" / "train_crops"
    ev_dir = R74_CACHE / "corpus" / "eval_crops"
    dz_tr_dir = R74_CACHE / "corpus" / "ds_zoom_train"
    dz_te_dir = R74_CACHE / "corpus" / "ds_zoom_test"
    for d in (tr_dir, ev_dir, dz_tr_dir, dz_te_dir):
        d.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    by_side = {e["side_id"]: e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"]}
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e["r68_role"] == "train_pool"]

    by_class_pool: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    side_meta: Dict[str, Dict[str, Any]] = {}
    rand_bg_pool: List[Dict[str, Any]] = []
    shift_bg_pool: List[Dict[str, Any]] = []
    all_anns_by_side: Dict[str, List[Dict[str, Any]]] = {}

    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        all_anns_by_side[sid] = anns
        side_meta[sid] = {"tif_path": tif_p, "board_id": e["board_id"], "family_id": e["family_id"], "roi_box": roi_box}
        gt_bbs = [a["bbox"] for a in anns]
        for a in anns:
            by_class_pool[a["label"]].append({
                "side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"],
                "label": a["label"], "bbox": a["bbox"], "hflip": False,
                "max_side": max(a["bbox"][2] - a["bbox"][0], a["bbox"][3] - a["bbox"][1]),
            })
        for nb in sample_random_bg(roi_box, gt_bbs, 4, rng):
            rand_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": nb, "hflip": False})
        for sb in sample_shifted_hard_bg(gt_bbs, roi_box, 4, rng):
            shift_bg_pool.append({"side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": sb, "hflip": False})

    # --- A) Realistic-ratio 720 train crops @ 320x320 ---
    sel_tr: List[Dict[str, Any]] = []
    cap_sm = [x for x in by_class_pool["capacitor"] if x["max_side"] < 96.0]
    cap_lg = [x for x in by_class_pool["capacitor"] if x["max_side"] >= 96.0]
    rng.shuffle(cap_sm)
    rng.shuffle(cap_lg)
    sel_tr.extend(cap_sm[:90] + cap_lg[:90])

    for cls, k in (("resistor", 180), ("ic", 84), ("transistor", 80)):
        pool = list(by_class_pool[cls])
        rng.shuffle(pool)
        sel_tr.extend(pool[:k])

    dio_orig = list(by_class_pool["diode"])
    rng.shuffle(dio_orig)
    sel_tr.extend(dio_orig + [{**x, "hflip": True} for x in dio_orig[:17]])

    ind_orig = list(by_class_pool["inductor"])
    rng.shuffle(ind_orig)
    sel_tr.extend(ind_orig + [{**x, "hflip": True} for x in ind_orig[:16]])

    rng.shuffle(rand_bg_pool)
    rng.shuffle(shift_bg_pool)
    sel_tr.extend(rand_bg_pool[:44] + shift_bg_pool[:44])
    assert len(sel_tr) == 720, len(sel_tr)

    by_sid_tr: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for i, it in enumerate(sel_tr):
        by_sid_tr.setdefault(it["side_id"], []).append((i, it))

    crop_records: List[Dict[str, Any]] = [None] * len(sel_tr)  # type: ignore
    for sid, items in sorted(by_sid_tr.items()):
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for i, it in items:
                tag = "hf" if it["hflip"] else "orig"
                out_p = tr_dir / f"tr74_{i:03d}_{sid}_{it['label']}_{tag}.png"
                render_redbox_crop(rgb, it["bbox"], out_size=320, context_scale=2.5, min_side=128.0, hflip=it["hflip"]).save(out_p)
                crop_records[i] = {
                    "crop_id": f"tr74_{i:03d}", "side_id": sid, "board_id": it["board_id"], "family_id": it["family_id"],
                    "label": it["label"], "image_path": str(out_p), "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_PROMPT, "target_text": it["label"],
                }

    tr_crop_p = R74_CACHE / "corpus" / "crop7_v2_train_720.json"
    tr_crop_p.write_text(json.dumps({"schema_version": "r74_crop7_v2_720_v1", "seed": SEED, "crops": crop_records}, indent=2), encoding="utf-8")

    # --- B) Eval crops on s20_front @ 320x320 ---
    s20_tif, s20_csv = Path(by_side["s20_front"]["tif_path"]), Path(by_side["s20_front"]["csv_path"])
    s20_roi = compute_board_roi(s20_tif, roi_pad=32, white_thresh=248)["roi_box"]
    s20_anns = load_fics_gt(s20_tif, s20_csv)

    q3_pred = next(json.loads(ln) for ln in (R72_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["arm"] == "qwen3_tableB_240")
    q2_pred = next(json.loads(ln) for ln in (R71_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["arm"] == "qwen2_r71_native_sft")

    q3_props, q2_props, diag_in = [], [], []
    diag_gt: Dict[str, Any] = {}
    with Image.open(s20_tif) as im:
        s20_rgb = im.convert("RGB")
        for i, p in enumerate(q3_pred["predictions"]):
            cid = f"q3prop320_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, p["bbox"], out_size=320).save(out_p)
            q3_props.append({"crop_id": cid, "orig_label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0), "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
        for i, p in enumerate(q2_pred["predictions"]):
            cid = f"q2prop320_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, p["bbox"], out_size=320).save(out_p)
            q2_props.append({"crop_id": cid, "orig_label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0), "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
        for a in s20_anns:
            cid = f"s20gt320_{a['ann_id']:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, a["bbox"], out_size=320).save(out_p)
            diag_in.append({"crop_id": cid, "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
            diag_gt[cid] = {"label": a["label"], "is_background": False}
        s20_negs = sample_random_bg([s20_roi[0], s20_roi[1], s20_roi[2], s20_roi[3]], [x["bbox"] for x in s20_anns], 30, rng)
        for i, nb in enumerate(s20_negs):
            cid = f"s20bg320_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, nb, out_size=320).save(out_p)
            diag_in.append({"crop_id": cid, "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
            diag_gt[cid] = {"label": "background", "is_background": True}

    ev_in_p = R74_CACHE / "corpus" / "r74_eval_inputs_only.json"
    ev_in_p.write_text(json.dumps({"schema_version": "r74_eval_in_v1", "gt_included": False, "qwen3_s20_proposals": q3_props, "qwen2_s20_proposals": q2_props, "s20_oracle_crop7_diag": diag_in}, indent=2), encoding="utf-8")
    ev_gt_p = R74_CACHE / "corpus" / "sealed_r74_diag_gt.json"
    ev_gt_p.write_text(json.dumps({"schema_version": "r74_diag_gt_v1", "gt_by_crop": diag_gt}, indent=2), encoding="utf-8")

    # --- C) DeepSeek Zoomed 256x256 Jittered Single-Box Corpus ---
    zoom_tr_cands = []
    for cls in ("ic", "diode", "inductor", "transistor", "capacitor", "resistor"):
        sub = [x for x in by_class_pool[cls] if 40.0 <= x["max_side"] <= 160.0]
        rng.shuffle(sub)
        zoom_tr_cands.extend(sub[:20])
    rng.shuffle(zoom_tr_cands)

    dz_train_samples: List[Dict[str, Any]] = []
    by_sid_dz: Dict[str, List[Dict[str, Any]]] = {}
    for x in zoom_tr_cands:
        by_sid_dz.setdefault(x["side_id"], []).append(x)

    done_comps = 0
    for sid, items in sorted(by_sid_dz.items()):
        if done_comps >= 80:
            break
        anns_here = all_anns_by_side[sid]
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for it in items:
                if done_comps >= 80:
                    break
                others = [a["bbox"] for a in anns_here if a["label"] == it["label"] and a["bbox"] != it["bbox"]]
                ops = ["orig", "hflip", "vflip"]
                rendered_3 = []
                for vi, op in enumerate(ops):
                    res = render_jittered_zoom_box(rgb, it["bbox"], others, rng, out_size=256, op=op)
                    if res is not None:
                        rendered_3.append((vi, op, res))
                if len(rendered_3) < 3:
                    continue
                done_comps += 1
                for vi, op, (zimg, norm_bb) in rendered_3:
                    qid = f"DZZ_TR_{done_comps:03d}_{sid}_{it['label']}_{op}"
                    zp = dz_tr_dir / f"{qid}.png"
                    zimg.save(zp)
                    dz_train_samples.append({
                        "query_id": qid, "board_id": it["board_id"], "target_class": it["label"], "is_blank": False,
                        "image_path": str(zp), "image_sha256": file_sha256(zp),
                        "prompt": DS_ZOOM_PROMPT_TPL.format(cls=it["label"]),
                        "target_text": json.dumps({"bbox_2d": norm_bb}, separators=(",", ":")),
                    })

    # 24 empty PCB 256x256 controls (sampled strictly with 0 intersecting GT!)
    empty_added = 0
    for sid in sorted(side_meta.keys()):
        if empty_added >= 24:
            break
        rx1, ry1, rx2, ry2 = side_meta[sid]["roi_box"]
        gt_bbs = [a["bbox"] for a in all_anns_by_side[sid]]
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for _ in range(40):
                if empty_added >= 24:
                    break
                x1, y1 = rng.uniform(rx1 + 10, rx2 - 270), rng.uniform(ry1 + 10, ry2 - 270)
                if any(min(g[2], x1 + 256) > max(g[0], x1) and min(g[3], y1 + 256) > max(g[1], y1) for g in gt_bbs):
                    continue
                crop_e = rgb.crop((int(x1), int(y1), int(x1 + 256), int(y1 + 256)))
                cls_b = ("ic", "resistor", "capacitor", "diode")[empty_added % 4]
                empty_added += 1
                qid = f"DZZ_TR_BLANK_{empty_added:02d}_{cls_b}"
                bp = dz_tr_dir / f"{qid}.png"
                crop_e.save(bp)
                dz_train_samples.append({
                    "query_id": qid, "board_id": side_meta[sid]["board_id"], "target_class": cls_b, "is_blank": True,
                    "image_path": str(bp), "image_sha256": file_sha256(bp),
                    "prompt": DS_ZOOM_PROMPT_TPL.format(cls=cls_b), "target_text": "null",
                })

    # Unseen s20_front Zoom256 test: 8 isolated components x (orig, hflip, vflip) + 4 empty PCB controls = 28 queries
    dz_test_in: List[Dict[str, Any]] = []
    dz_test_gt: Dict[str, Any] = {}
    s20_cands = [a for a in s20_anns if 35.0 <= max(a["bbox"][2] - a["bbox"][0], a["bbox"][3] - a["bbox"][1]) <= 160.0]
    rng.shuffle(s20_cands)
    with Image.open(s20_tif) as im:
        s20_rgb = im.convert("RGB")
        test_done = 0
        for a in s20_cands:
            if test_done >= 8:
                break
            others = [x["bbox"] for x in s20_anns if x["label"] == a["label"] and x["ann_id"] != a["ann_id"]]
            # Use identical base crop for orig, then flip orig for strict hflip/vflip pairing!
            res0 = render_jittered_zoom_box(s20_rgb, a["bbox"], others, rng, out_size=256, op="orig")
            if res0 is None:
                continue
            orig_img, bb0 = res0
            test_done += 1
            pid = f"DZZ_TE_P{test_done:02d}_{a['label']}"
            hf_img = orig_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            bb_hf = [1000 - bb0[2], bb0[1], 1000 - bb0[0], bb0[3]]
            vf_img = orig_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            bb_vf = [bb0[0], 1000 - bb0[3], bb0[2], 1000 - bb0[1]]
            for var, img_v, bb_v in (("orig", orig_img, bb0), ("hflip", hf_img, bb_hf), ("vflip", vf_img, bb_vf)):
                qid = f"{pid}__{var}"
                vp = dz_te_dir / f"{qid}.png"
                img_v.save(vp)
                dz_test_in.append({
                    "query_id": qid, "pair_id": pid, "variant": var, "target_class": a["label"], "is_blank": False,
                    "image_path": str(vp), "image_sha256": file_sha256(vp),
                    "prompt": DS_ZOOM_PROMPT_TPL.format(cls=a["label"]),
                })
                dz_test_gt[qid] = {"pair_id": pid, "variant": var, "target_class": a["label"], "is_blank": False, "bbox_norm1000": bb_v}

        # 4 empty PCB controls from s20_front
        s20_gt_bbs = [x["bbox"] for x in s20_anns]
        eb_cnt = 0
        for _ in range(120):
            if eb_cnt >= 4:
                break
            x1 = rng.uniform(s20_roi[0] + 10, s20_roi[2] - 270)
            y1 = rng.uniform(s20_roi[1] + 10, s20_roi[3] - 270)
            if any(min(g[2], x1 + 256) > max(g[0], x1) and min(g[3], y1 + 256) > max(g[1], y1) for g in s20_gt_bbs):
                continue
            cls_b = ("ic", "resistor", "capacitor", "diode")[eb_cnt]
            eb_cnt += 1
            qid = f"DZZ_TE_BLANK_{eb_cnt}_{cls_b}"
            bp = dz_te_dir / f"{qid}.png"
            s20_rgb.crop((int(x1), int(y1), int(x1 + 256), int(y1 + 256))).save(bp)
            dz_test_in.append({
                "query_id": qid, "pair_id": f"DZZ_TE_BLANK_{cls_b}", "variant": "blank", "target_class": cls_b,
                "is_blank": True, "image_path": str(bp), "image_sha256": file_sha256(bp),
                "prompt": DS_ZOOM_PROMPT_TPL.format(cls=cls_b),
            })
            dz_test_gt[qid] = {"pair_id": f"DZZ_TE_BLANK_{cls_b}", "variant": "blank", "target_class": cls_b, "is_blank": True, "bbox_norm1000": None}

    assert test_done == 8 and eb_cnt == 4

    dz_tr_p = R74_CACHE / "corpus" / "ds_zoom256_train.json"
    dz_tr_p.write_text(json.dumps({"schema_version": "r74_ds_zoom256_train_v1", "samples": dz_train_samples}, indent=2), encoding="utf-8")
    dz_te_in_p = R74_CACHE / "corpus" / "ds_zoom256_test_inputs_only.json"
    dz_te_in_p.write_text(json.dumps({"schema_version": "r74_ds_zoom256_test_in_v1", "gt_included": False, "samples": dz_test_in}, indent=2), encoding="utf-8")
    dz_te_gt_p = R74_CACHE / "corpus" / "sealed_ds_zoom256_gt.json"
    dz_te_gt_p.write_text(json.dumps({"schema_version": "r74_ds_zoom256_gt_v1", "gt_by_query": dz_test_gt}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r74_protocol_v1", "round": "phase1_round74",
        "track": "Crop7v2_320px_MergerDeepstack_And_DeepSeek_Zoom256",
        "sealed_holdout_protection": {"forbidden_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}), "sealed_opened": False},
        "artifacts": {
            "crop7_v2_train_720": str(tr_crop_p), "r74_eval_inputs_only": str(ev_in_p), "sealed_r74_diag_gt": str(ev_gt_p),
            "ds_zoom256_train": str(dz_tr_p), "ds_zoom256_test_inputs_only": str(dz_te_in_p), "sealed_ds_zoom256_gt": str(dz_te_gt_p),
        },
    }
    (R74_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"STEP1_R74_OK crop7v2={len(crop_records)} cls={dict(Counter(x['label'] for x in crop_records))} "
        f"dz_tr={len(dz_train_samples)} dz_te={len(dz_test_in)}"
    )


if __name__ == "__main__":
    main()
