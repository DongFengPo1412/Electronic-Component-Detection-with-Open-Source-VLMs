"""Prepare balanced 7-way 224x224 red-box crop corpus + s20 proposals + DeepSeek 4x4 grid corpus for Round 73."""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
R72_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round72-20261213")
R73_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round73-20261213")
R73_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round73-20261213")

SEED = 73
FORBIDDEN_EVAL_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset({"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"})

CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
GRID4X4_PROMPT_TPL = (
    "Locate the center of the {cls} on a 4x4 grid (rows r0..r3 top-to-bottom, cols c0..c3 left-to-right). "
    "Answer strictly one cell like r1c2, or none if absent."
)


def render_redbox_crop(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 224,
    context_scale: float = 2.5,
    min_side: float = 128.0,
    hflip: bool = False,
) -> Image.Image:
    """Render 224x224 context crop around bbox with a crisp 2px red rectangle."""
    img_w, img_h = board_rgb.size
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)
    side = max(float(min_side), context_scale * max(bw, bh))
    sx1 = cx - 0.5 * side
    sy1 = cy - 0.5 * side
    sx2 = sx1 + side
    sy2 = sy1 + side

    side_i = max(2, int(round(side)))
    canvas = Image.new("RGB", (side_i, side_i), PAD_RGB)

    cx1 = max(0, int(math.floor(sx1)))
    cy1 = max(0, int(math.floor(sy1)))
    cx2 = min(img_w, int(math.ceil(sx2)))
    cy2 = min(img_h, int(math.ceil(sy2)))
    if cx2 > cx1 and cy2 > cy1:
        sub = board_rgb.crop((cx1, cy1, cx2, cy2))
        px = int(round(cx1 - sx1))
        py = int(round(cy1 - sy1))
        canvas.paste(sub, (px, py))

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
    draw = ImageDraw.Draw(out)
    draw.rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=2)
    return out


import math  # noqa: E402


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


def sample_hard_negatives(
    roi_box: List[int],
    gt_boxes: List[List[float]],
    n_target: int,
    rng: random.Random,
) -> List[List[float]]:
    rx1, ry1, rx2, ry2 = roi_box
    neg: List[List[float]] = []
    tries = 0
    while len(neg) < n_target and tries < n_target * 80:
        tries += 1
        bw = rng.uniform(35.0, 155.0)
        bh = rng.uniform(35.0, 155.0)
        if rx2 - rx1 <= bw + 20 or ry2 - ry1 <= bh + 20:
            continue
        x1 = rng.uniform(rx1 + 10.0, rx2 - bw - 10.0)
        y1 = rng.uniform(ry1 + 10.0, ry2 - bh - 10.0)
        cand = [round(x1, 2), round(y1, 2), round(x1 + bw, 2), round(y1 + bh, 2)]
        if all(cleanroom_box_iou(cand, g) < 0.15 for g in gt_boxes):
            neg.append(cand)
    return neg


def bbox_to_grid4x4(bb: List[int]) -> str:
    cx = 0.5 * (bb[0] + bb[2])
    cy = 0.5 * (bb[1] + bb[3])
    row = max(0, min(3, int(cy // 250.0)))
    col = max(0, min(3, int(cx // 250.0)))
    return f"r{row}c{col}"


def main() -> None:
    rng = random.Random(SEED)
    R73_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tr_dir = R73_CACHE / "corpus" / "train_crops"
    ev_dir = R73_CACHE / "corpus" / "eval_crops"
    tr_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    by_side = {e["side_id"]: e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"]}
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e["r68_role"] == "train_pool"]
    assert len(train_entries) == 19

    by_class_pool: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    side_meta: Dict[str, Dict[str, Any]] = {}
    bg_candidates: List[Dict[str, Any]] = []

    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_EVAL_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        side_meta[sid] = {"tif_path": tif_p, "board_id": e["board_id"], "family_id": e["family_id"]}
        for a in anns:
            by_class_pool[a["label"]].append({
                "side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"],
                "label": a["label"], "bbox": a["bbox"], "hflip": False,
                "max_side": max(a["bbox"][2] - a["bbox"][0], a["bbox"][3] - a["bbox"][1]),
            })
        for neg_bb in sample_hard_negatives(roi_box, [x["bbox"] for x in anns], 5, rng):
            bg_candidates.append({
                "side_id": sid, "board_id": e["board_id"], "family_id": e["family_id"],
                "label": "background", "bbox": neg_bb, "hflip": False,
            })

    # Balanced 420 train crops
    selected_tr: List[Dict[str, Any]] = []
    # inductor: 28 + 28 flipped = 56
    ind_orig = list(by_class_pool["inductor"])
    assert len(ind_orig) == 28, len(ind_orig)
    selected_tr.extend(ind_orig)
    selected_tr.extend([{**x, "hflip": True} for x in ind_orig])

    # diode: 47 + 9 flipped = 56
    dio_orig = list(by_class_pool["diode"])
    assert len(dio_orig) == 47, len(dio_orig)
    selected_tr.extend(dio_orig)
    dio_flip_pool = list(dio_orig)
    rng.shuffle(dio_flip_pool)
    selected_tr.extend([{**x, "hflip": True} for x in dio_flip_pool[:9]])

    # transistor: 60, ic: 60, resistor: 64
    for cls, k in (("transistor", 60), ("ic", 60), ("resistor", 64)):
        pool = list(by_class_pool[cls])
        rng.shuffle(pool)
        selected_tr.extend(pool[:k])

    # capacitor: 64 stratified half smaller (<96px), half larger (>=96px)
    cap_small = [x for x in by_class_pool["capacitor"] if x["max_side"] < 96.0]
    cap_large = [x for x in by_class_pool["capacitor"] if x["max_side"] >= 96.0]
    rng.shuffle(cap_small)
    rng.shuffle(cap_large)
    selected_tr.extend(cap_small[:32] + cap_large[:32])

    # background: 60
    rng.shuffle(bg_candidates)
    selected_tr.extend(bg_candidates[:60])
    assert len(selected_tr) == 420, len(selected_tr)

    # Render train crops grouped by side_id
    by_sid_tr: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, item in enumerate(selected_tr):
        by_sid_tr.setdefault(item["side_id"], []).append((idx, item))

    train_records: List[Dict[str, Any]] = [None] * len(selected_tr)  # type: ignore
    for sid, items in sorted(by_sid_tr.items()):
        with Image.open(side_meta[sid]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for idx, it in items:
                tag = "hf" if it["hflip"] else "orig"
                out_p = tr_dir / f"tr_{idx:03d}_{sid}_{it['label']}_{tag}.png"
                render_redbox_crop(rgb, it["bbox"], out_size=224, context_scale=2.5, min_side=128.0, hflip=it["hflip"]).save(out_p)
                train_records[idx] = {
                    "crop_id": f"tr_{idx:03d}", "side_id": sid, "board_id": it["board_id"], "family_id": it["family_id"],
                    "label": it["label"], "image_path": str(out_p), "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_PROMPT, "target_text": it["label"],
                }

    tr_crop_path = R73_CACHE / "corpus" / "crop7_train_420.json"
    tr_crop_path.write_text(json.dumps({"schema_version": "r73_crop7_train_420_v1", "seed": SEED, "crops": train_records}, indent=2), encoding="utf-8")

    # --- Render s20_front Proposal Crops (Qwen3 R72 & Qwen2 R71) + Oracle Diagnostic Crops ---
    s20_info = by_side["s20_front"]
    s20_tif = Path(s20_info["tif_path"])
    s20_csv = Path(s20_info["csv_path"])
    s20_roi = compute_board_roi(s20_tif, roi_pad=32, white_thresh=248)["roi_box"]
    s20_anns = load_fics_gt(s20_tif, s20_csv)

    q3_pred_rec = next(json.loads(ln) for ln in (R72_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["arm"] == "qwen3_tableB_240")
    q2_pred_rec = next(json.loads(ln) for ln in (R71_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["arm"] == "qwen2_r71_native_sft")

    q3_props: List[Dict[str, Any]] = []
    q2_props: List[Dict[str, Any]] = []
    diag_inputs: List[Dict[str, Any]] = []
    diag_gt: Dict[str, Any] = {}

    with Image.open(s20_tif) as im:
        s20_rgb = im.convert("RGB")
        for i, p in enumerate(q3_pred_rec["predictions"]):
            cid = f"q3prop_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, p["bbox"]).save(out_p)
            q3_props.append({"crop_id": cid, "prop_index": i, "orig_label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0), "image_path": str(out_p), "image_sha256": file_sha256(out_p)})

        for i, p in enumerate(q2_pred_rec["predictions"]):
            cid = f"q2prop_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, p["bbox"]).save(out_p)
            q2_props.append({"crop_id": cid, "prop_index": i, "orig_label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0), "image_path": str(out_p), "image_sha256": file_sha256(out_p)})

        for a in s20_anns:
            cid = f"s20gt_{a['ann_id']:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, a["bbox"]).save(out_p)
            diag_inputs.append({"crop_id": cid, "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
            diag_gt[cid] = {"label": a["label"], "is_background": False}

        s20_negs = sample_hard_negatives(s20_roi, [x["bbox"] for x in s20_anns], 30, rng)
        assert len(s20_negs) == 30
        for i, nbb in enumerate(s20_negs):
            cid = f"s20bg_{i:03d}"
            out_p = ev_dir / f"{cid}.png"
            render_redbox_crop(s20_rgb, nbb).save(out_p)
            diag_inputs.append({"crop_id": cid, "image_path": str(out_p), "image_sha256": file_sha256(out_p)})
            diag_gt[cid] = {"label": "background", "is_background": True}

    eval_in_path = R73_CACHE / "corpus" / "r73_eval_inputs_only.json"
    eval_in_path.write_text(json.dumps({
        "schema_version": "r73_eval_inputs_only_v1", "gt_included": False,
        "qwen3_s20_proposals": q3_props, "qwen2_s20_proposals": q2_props, "s20_oracle_crop7_diag": diag_inputs,
    }, indent=2), encoding="utf-8")

    sealed_diag_path = R73_CACHE / "corpus" / "sealed_r73_diag_gt.json"
    sealed_diag_path.write_text(json.dumps({"schema_version": "r73_diag_gt_v1", "gt_by_crop": diag_gt}, indent=2), encoding="utf-8")

    # --- DeepSeek 4x4 Center-Grid Corpus (converted cleanly from R72 L3) ---
    l3_tr = json.loads((R72_CACHE / "corpus" / "ds_l3_single_box_train.json").read_text(encoding="utf-8"))["samples"]
    grid_tr = []
    for s in l3_tr:
        t_obj = json.loads(s["target_text"]) if s["target_text"] != "null" else None
        g_tgt = bbox_to_grid4x4(t_obj["bbox_2d"]) if t_obj else "none"
        grid_tr.append({
            "query_id": s["query_id"], "pair_id": s["pair_id"], "variant": s["variant"],
            "target_class": s["target_class"], "is_blank_control": s["is_blank_control"],
            "image_path": s["image_path"], "image_sha256": s["image_sha256"],
            "prompt": GRID4X4_PROMPT_TPL.format(cls=s["target_class"]), "target_text": g_tgt,
        })
    g_tr_path = R73_CACHE / "corpus" / "ds_l3_grid4x4_train.json"
    g_tr_path.write_text(json.dumps({"schema_version": "r73_grid4x4_train_v1", "samples": grid_tr}, indent=2), encoding="utf-8")

    l3_te_in = json.loads((R72_CACHE / "corpus" / "ds_l3_test_inputs_only.json").read_text(encoding="utf-8"))["samples"]
    l3_te_gt = json.loads((R72_CACHE / "corpus" / "sealed_l3_test_gt.json").read_text(encoding="utf-8"))["gt_by_query"]
    grid_te_in = []
    grid_te_gt = {}
    for s in l3_te_in:
        qid = s["query_id"]
        grid_te_in.append({
            "query_id": qid, "pair_id": s["pair_id"], "variant": s["variant"],
            "target_class": s["target_class"], "is_blank_control": s["is_blank_control"],
            "image_path": s["image_path"], "image_sha256": s["image_sha256"],
            "prompt": GRID4X4_PROMPT_TPL.format(cls=s["target_class"]),
        })
        g = l3_te_gt[qid]
        grid_te_gt[qid] = {
            "pair_id": g["pair_id"], "variant": g["variant"], "target_class": g["target_class"],
            "is_blank_control": g["is_blank_control"],
            "expected_cell": "none" if g["is_blank_control"] else bbox_to_grid4x4(g["bbox_norm1000"]),
        }
    g_te_in_path = R73_CACHE / "corpus" / "ds_l3_grid4x4_test_inputs_only.json"
    g_te_in_path.write_text(json.dumps({"schema_version": "r73_grid4x4_test_in_v1", "gt_included": False, "samples": grid_te_in}, indent=2), encoding="utf-8")
    g_te_gt_path = R73_CACHE / "corpus" / "sealed_ds_l3_grid4x4_gt.json"
    g_te_gt_path.write_text(json.dumps({"schema_version": "r73_grid4x4_test_gt_v1", "gt_by_query": grid_te_gt}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r73_protocol_v1", "round": "phase1_round73",
        "track": "Pure_VLM_Zoomed_Crop7_Self_Reclass_And_DeepSeek_4x4Grid",
        "crop7_prompt": CROP7_PROMPT,
        "sealed_holdout_protection": {"forbidden_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}), "sealed_opened": False},
        "artifacts": {
            "crop7_train_420": str(tr_crop_path), "r73_eval_inputs_only": str(eval_in_path),
            "sealed_r73_diag_gt": str(sealed_diag_path), "ds_l3_grid4x4_train": str(g_tr_path),
            "ds_l3_grid4x4_test_inputs_only": str(g_te_in_path), "sealed_ds_l3_grid4x4_gt": str(g_te_gt_path),
        },
    }
    (R73_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"STEP1_R73_OK tr_crops={len(train_records)} tr_cls={dict(Counter(x['label'] for x in train_records))} "
        f"q3_props={len(q3_props)} q2_props={len(q2_props)} diag={len(diag_inputs)} grid_tr={len(grid_tr)} grid_te={len(grid_te_in)}"
    )


if __name__ == "__main__":
    main()
