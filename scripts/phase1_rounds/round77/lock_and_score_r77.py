"""Pre-GT lock, dual-scorer Round 77 official 6-family DSLR_DEV_6FAM evaluation (583 GT)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_match_case, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R75_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round75-20261213")
R76_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round76-20261213")
R77_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213")
R77_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213")
RAW_DIR = R77_CACHE / "raw"
INPUTS_DIR = R77_CACHE / "inputs"

FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")


def render_overlay(
    roi_png_path: Path,
    roi_box: List[int],
    gt_boxes: List[Dict[str, Any]],
    pred_boxes: List[Dict[str, Any]],
    out_png: Path,
    title: str,
) -> None:
    with Image.open(roi_png_path) as im:
        rgb = im.convert("RGB")
    rw, rh = rgb.size
    scale = min(1.0, 1600.0 / max(1, rw))
    dw, dh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    vis = rgb.resize((dw, dh), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(vis)
    rx1, ry1 = roi_box[0], roi_box[1]
    for g in gt_boxes:
        bx1, by1, bx2, by2 = g["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(0, 220, 90), width=2)
    for p in pred_boxes:
        bx1, by1, bx2, by2 = p["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(255, 90, 20), width=2)
    draw.rectangle([4, 4, min(dw - 4, 960), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def apply_stage2_filter(proposals: List[Dict[str, Any]], s2_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    pred_map = {c["crop_id"]: c for c in s2_calls}
    kept: List[Dict[str, Any]] = []
    dropped_bg = parse_fail = relabeled = 0
    for p in proposals:
        c_res = pred_map[p["crop_id"]]
        lbl = c_res["pred_label"]
        if lbl == "background":
            dropped_bg += 1
            continue
        if lbl not in CANONICAL_SIX:
            parse_fail += 1
            continue
        if lbl != p["orig_label"]:
            relabeled += 1
        kept.append({"label": lbl, "bbox": p["bbox"], "score": p.get("score", 1.0), "orig_label": p["orig_label"]})
    post_nms = same_class_nms(kept, iou_thresh=0.50)
    return {
        "input_proposals": len(proposals),
        "dropped_background": dropped_bg,
        "parse_fail": parse_fail,
        "relabeled": relabeled,
        "post_nms": post_nms,
    }


def mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    v = sum((x - m) ** 2 for x in vals) / max(1, n)
    return {"mean": round(m, 4), "std": round(math.sqrt(v), 4)}


def load_verified_frozen_preds(art_dir: Path) -> Dict[str, Dict[str, Any]]:
    lock_doc = json.loads((art_dir / "pre_gt_lock.json").read_text(encoding="utf-8"))
    preds_p = Path(lock_doc["artifacts"]["predictions.jsonl"]["path"])
    assert file_sha256(preds_p) == lock_doc["artifacts"]["predictions.jsonl"]["sha256"]
    out: Dict[str, Dict[str, Any]] = {}
    for ln in preds_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            out[rec["arm"]] = rec
    return out


def main() -> None:
    R77_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R77_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    roi_by_sid = {b["side_id"]: b for b in r70_in["w_roi_6board"]}

    # Verify frozen R75 / R76 s20_front predictions via their pre-GT lock SHA-256
    r75_preds = load_verified_frozen_preds(R75_ARTIFACTS)
    r76_preds = load_verified_frozen_preds(R76_ARTIFACTS)

    # Load all R77 GT-free Stage-1 proposals, Stage-2 inputs, and raw calls BEFORE opening GT
    q3_s2_in = json.loads((INPUTS_DIR / "r77_q3_s2_inputs_only.json").read_text(encoding="utf-8"))
    q2_s2_in = json.loads((INPUTS_DIR / "r77_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    ds_s2_in = json.loads((INPUTS_DIR / "r77_ds_s4_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert q3_s2_in.get("gt_included") is False and q2_s2_in.get("gt_included") is False and ds_s2_in.get("gt_included") is False

    q3_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r77_qwen3_s2_5board_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r77_qwen2_s2_5board_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r77_ds_s4_s2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    all_new_calls: List[Dict[str, Any]] = []
    # Map (family_arm, side_id) -> prediction record
    preds_by_arm_side: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pred_records: List[Dict[str, Any]] = []

    for sid in FRESH_SIDES:
        # Qwen3
        b_q3_calls = [json.loads(ln) for ln in (RAW_DIR / f"r77_qwen3_s1_{sid}_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_new_calls.extend(b_q3_calls)
        q3_s1_props = json.loads((RAW_DIR / f"r77_qwen3_s1_{sid}_proposals.json").read_text(encoding="utf-8"))
        rec_q3_s1 = {
            "schema_version": "r77_pred_record_v1",
            "arm": "qwen3_s1_600",
            "source_round": "phase1_round77",
            "sample_id": sid,
            "board_id": roi_by_sid[sid]["board_id"],
            "model_name": "Qwen3-VL-2B-Instruct",
            "input_proposals": q3_s1_props["counts"]["raw_global"],
            "dropped_background": 0,
            "parse_fail": 0,
            "relabeled": 0,
            "post_nms_count": len(q3_s1_props["post_nms_boxes"]),
            "predictions": q3_s1_props["post_nms_boxes"],
        }
        preds_by_arm_side[("qwen3_s1_600", sid)] = rec_q3_s1
        pred_records.append(rec_q3_s1)

        q3_side_props = [p for p in q3_s2_in["proposals"] if p["side_id"] == sid]
        q3_side_calls = [c for c in q3_s2_calls if c["side_id"] == sid]
        q3_2st = apply_stage2_filter(q3_side_props, q3_side_calls)
        rec_q3_2st = {
            "schema_version": "r77_pred_record_v1",
            "arm": "qwen3_s1_600_crop7v3_pure",
            "source_round": "phase1_round77",
            "sample_id": sid,
            "board_id": roi_by_sid[sid]["board_id"],
            "model_name": "Qwen3-VL-2B-Instruct",
            "input_proposals": q3_2st["input_proposals"],
            "dropped_background": q3_2st["dropped_background"],
            "parse_fail": q3_2st["parse_fail"],
            "relabeled": q3_2st["relabeled"],
            "post_nms_count": len(q3_2st["post_nms"]),
            "predictions": q3_2st["post_nms"],
        }
        preds_by_arm_side[("qwen3_s1_600_crop7v3_pure", sid)] = rec_q3_2st
        pred_records.append(rec_q3_2st)

        # Qwen2
        b_q2_calls = [json.loads(ln) for ln in (RAW_DIR / f"r77_qwen2_s1_{sid}_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_new_calls.extend(b_q2_calls)
        q2_s1_props = json.loads((RAW_DIR / f"r77_qwen2_s1_{sid}_proposals.json").read_text(encoding="utf-8"))
        rec_q2_s1 = {
            "schema_version": "r77_pred_record_v1",
            "arm": "qwen2_s1_600",
            "source_round": "phase1_round77",
            "sample_id": sid,
            "board_id": roi_by_sid[sid]["board_id"],
            "model_name": "Qwen2-VL-2B-Instruct",
            "input_proposals": q2_s1_props["counts"]["raw_global"],
            "dropped_background": 0,
            "parse_fail": 0,
            "relabeled": 0,
            "post_nms_count": len(q2_s1_props["post_nms_boxes"]),
            "predictions": q2_s1_props["post_nms_boxes"],
        }
        preds_by_arm_side[("qwen2_s1_600", sid)] = rec_q2_s1
        pred_records.append(rec_q2_s1)

        q2_side_props = [p for p in q2_s2_in["proposals"] if p["side_id"] == sid]
        q2_side_calls = [c for c in q2_s2_calls if c["side_id"] == sid]
        q2_2st = apply_stage2_filter(q2_side_props, q2_side_calls)
        rec_q2_2st = {
            "schema_version": "r77_pred_record_v1",
            "arm": "qwen2_s1_600_2stage_pure",
            "source_round": "phase1_round77",
            "sample_id": sid,
            "board_id": roi_by_sid[sid]["board_id"],
            "model_name": "Qwen2-VL-2B-Instruct",
            "input_proposals": q2_2st["input_proposals"],
            "dropped_background": q2_2st["dropped_background"],
            "parse_fail": q2_2st["parse_fail"],
            "relabeled": q2_2st["relabeled"],
            "post_nms_count": len(q2_2st["post_nms"]),
            "predictions": q2_2st["post_nms"],
        }
        preds_by_arm_side[("qwen2_s1_600_2stage_pure", sid)] = rec_q2_2st
        pred_records.append(rec_q2_2st)

    # DeepSeek s4_front
    ds_s1_calls = [json.loads(ln) for ln in (RAW_DIR / "r77_ds_s4_s1_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_new_calls.extend(q3_s2_calls + q2_s2_calls + ds_s1_calls + ds_s2_calls)
    ds_s1_props = json.loads((RAW_DIR / "r77_ds_s4_s1_proposals.json").read_text(encoding="utf-8"))
    rec_ds_s1 = {
        "schema_version": "r77_pred_record_v1",
        "arm": "deepseek_sub384_s1",
        "source_round": "phase1_round77",
        "sample_id": "s4_front",
        "board_id": "s4",
        "model_name": "DeepSeek-VL-1.3B-Chat",
        "input_proposals": ds_s1_props["counts"]["raw_global"],
        "dropped_background": 0,
        "parse_fail": 0,
        "relabeled": 0,
        "post_nms_count": len(ds_s1_props["post_nms_boxes"]),
        "predictions": ds_s1_props["post_nms_boxes"],
    }
    ds_2st = apply_stage2_filter(ds_s2_in["proposals"], ds_s2_calls)
    rec_ds_2st = {
        "schema_version": "r77_pred_record_v1",
        "arm": "deepseek_sub384_2stage_pure",
        "source_round": "phase1_round77",
        "sample_id": "s4_front",
        "board_id": "s4",
        "model_name": "DeepSeek-VL-1.3B-Chat",
        "input_proposals": ds_2st["input_proposals"],
        "dropped_background": ds_2st["dropped_background"],
        "parse_fail": ds_2st["parse_fail"],
        "relabeled": ds_2st["relabeled"],
        "post_nms_count": len(ds_2st["post_nms"]),
        "predictions": ds_2st["post_nms"],
    }
    preds_by_arm_side[("deepseek_sub384_s1", "s4_front")] = rec_ds_s1
    preds_by_arm_side[("deepseek_sub384_2stage_pure", "s4_front")] = rec_ds_2st
    pred_records.extend([rec_ds_s1, rec_ds_2st])

    # Include frozen s20_front records into pred_records and lookup map
    for fam_arm, src_rnd, src_dict, src_arm in (
        ("qwen3_s1_600", "phase1_round75", r75_preds, "qwen3_r75_s1_600"),
        ("qwen3_s1_600_crop7v3_pure", "phase1_round76", r76_preds, "qwen3_r76_s1_600_crop7v3_pure"),
        ("qwen2_s1_600", "phase1_round76", r76_preds, "qwen2_r76_s1_600"),
        ("qwen2_s1_600_2stage_pure", "phase1_round76", r76_preds, "qwen2_r76_s1_600_2stage_pure"),
        ("deepseek_sub384_s1", "phase1_round75", r75_preds, "deepseek_r75_sub384_s1"),
        ("deepseek_sub384_2stage_pure", "phase1_round75", r75_preds, "deepseek_r75_sub384_2stage_pure"),
    ):
        rec = dict(src_dict[src_arm])
        rec["arm"] = fam_arm
        rec["source_round"] = src_rnd
        preds_by_arm_side[(fam_arm, "s20_front")] = rec
        pred_records.append(rec)

    calls_out = R77_ARTIFACTS / "calls.jsonl"
    preds_out = R77_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_new_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r77_pre_gt_lock_v1",
        "round": "phase1_round77",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_new_calls_locked": len(all_new_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R77_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock SHA verification
    sealed_r70_gt = json.loads((R70_CACHE / "sealed_gt" / "r70_gt_sealed.json").read_text(encoding="utf-8"))
    w6_raw = sealed_r70_gt["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map[b["side_id"]] = {
            "width": b["image_w"],
            "height": b["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
            "ignore": [],
        }
    assert set(gt_map.keys()) == set(ALL_6_SIDES)
    assert sum(len(gt_map[s]["boxes"]) for s in ALL_6_SIDES) == 583
    assert sum(len(gt_map[s]["boxes"]) for s in FRESH_SIDES) == 472

    def eval_subset(fam_arm: str, sides: Tuple[str, ...], split_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        recs = []
        tot_drop = tot_relab = tot_in = tot_out = 0
        for sid in sides:
            pr = preds_by_arm_side[(fam_arm, sid)]
            tot_in += pr["input_proposals"]
            tot_drop += pr["dropped_background"]
            tot_relab += pr["relabeled"]
            tot_out += pr["post_nms_count"]
            norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
            recs.append(
                {
                    "case_id": sid,
                    "query_kind": "six_class",
                    "predictions_in_scope": norm_preds,
                    "unauthorized_boxes": [],
                    "truncated": False,
                    "duplicate_count": 0,
                }
            )
        sc = score_records_dual(recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {fam_arm}/{split_name}"
        m50 = sc["engine_b_cleanroom"]
        csv_row = {
            "round": "phase1_round77",
            "split": split_name,
            "arm": fam_arm,
            "model_name": preds_by_arm_side[(fam_arm, sides[0])]["model_name"],
            "gt_total": sc["gt_total"],
            "tp": m50["tp"],
            "fp": m50["fp"],
            "fn": m50["fn"],
            "precision": m50["precision"],
            "recall": m50["recall"],
            "f1": m50["f1"],
            "macro_f1_6cls": sc["macro_f1"],
            "iou75_tp": sc["iou75"]["tp"],
            "geom_1to1_tp": sc["geom_1to1_tp"],
            "dual_match_exact": sc["dual_match_exact"],
            "dropped_bg": tot_drop,
            "relabeled": tot_relab,
            "final_preds": tot_out,
        }
        summary_obj = {
            "model_name": csv_row["model_name"],
            "sides": list(sides),
            "gt_total": sc["gt_total"],
            "micro_iou50": m50,
            "macro_f1": sc["macro_f1"],
            "iou75": sc["iou75"],
            "geom_1to1_tp": sc["geom_1to1_tp"],
            "size_buckets": sc["size_buckets"],
            "per_class": sc["per_class"],
            "filter_stats": {"input_proposals": tot_in, "dropped_background": tot_drop, "relabeled": tot_relab, "final_preds": tot_out},
        }
        return csv_row, summary_obj

    results_rows: List[Dict[str, Any]] = []
    matches_rows: List[Dict[str, Any]] = []
    pooled_summary: Dict[str, Any] = {}
    per_board_summary: Dict[str, Dict[str, Any]] = {}
    fam_stats_6board: Dict[str, Any] = {}

    # 1. Per-board + 5-board fresh + 6-board full for Qwen3 & Qwen2
    for fam_arm in ("qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"):
        per_board_summary[fam_arm] = {}
        f1_vals, mf1_vals = [], []
        for sid in ALL_6_SIDES:
            row, sobj = eval_subset(fam_arm, (sid,), sid)
            results_rows.append(row)
            per_board_summary[fam_arm][sid] = sobj
            f1_vals.append(sobj["micro_iou50"]["f1"])
            if sobj["macro_f1"] is not None:
                mf1_vals.append(sobj["macro_f1"])
        fam_stats_6board[fam_arm] = {"micro_f1_6fam": mean_std(f1_vals), "macro_f1_6fam": mean_std(mf1_vals)}

        for split_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)):
            row, sobj = eval_subset(fam_arm, sides, split_n)
            results_rows.append(row)
            pooled_summary[f"{fam_arm}__{split_n}"] = sobj

    # 2. DeepSeek per-board (s4_front, s20_front) + 2-board pooled (163 GT)
    for fam_arm in ("deepseek_sub384_s1", "deepseek_sub384_2stage_pure"):
        per_board_summary[fam_arm] = {}
        for sid in ("s4_front", "s20_front"):
            row, sobj = eval_subset(fam_arm, (sid,), sid)
            results_rows.append(row)
            per_board_summary[fam_arm][sid] = sobj
        row2, sobj2 = eval_subset(fam_arm, ("s4_front", "s20_front"), "2board_s4_s20_163gt")
        results_rows.append(row2)
        pooled_summary[f"{fam_arm}__2board_s4_s20_163gt"] = sobj2

    # Record matches.csv for all 5 fresh boards on 2-stage arms + DeepSeek s4, and render 11 overlays
    overlay_specs = (
        [("qwen3_s1_600_crop7v3_pure", sid) for sid in FRESH_SIDES]
        + [("qwen2_s1_600_2stage_pure", sid) for sid in FRESH_SIDES]
        + [("deepseek_sub384_2stage_pure", "s4_front")]
    )
    for fam_arm, sid in overlay_specs:
        pr = preds_by_arm_side[(fam_arm, sid)]
        norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
        mc = cleanroom_match_case(
            gt_map[sid]["boxes"],
            norm_preds,
            iou_thresh=0.50,
            img_w=gt_map[sid]["width"],
            img_h=gt_map[sid]["height"],
        )
        render_overlay(
            Path(roi_by_sid[sid]["whole_roi_png"]),
            roi_by_sid[sid]["roi_box"],
            gt_map[sid]["boxes"],
            norm_preds,
            overlays_dir / f"{sid}_{fam_arm}_overlay.png",
            f"{sid} | {fam_arm}",
        )
        for gr in mc["gt_rows"]:
            matches_rows.append(
                {
                    "round": "phase1_round77",
                    "arm": fam_arm,
                    "sample_id": sid,
                    "record_type": "GT",
                    "item_id": gr["id"],
                    "label": gr["label"],
                    "size_bucket": gr["size_bucket"],
                    "match_status": gr["match_status"],
                    "matched_iou": gr["matched_iou"],
                }
            )
        for p_r in mc["pred_rows"]:
            matches_rows.append(
                {
                    "round": "phase1_round77",
                    "arm": fam_arm,
                    "sample_id": sid,
                    "record_type": "PRED",
                    "item_id": p_r["pred_index"],
                    "label": p_r["label"],
                    "size_bucket": "",
                    "match_status": p_r["match_status"],
                    "matched_iou": p_r["matched_iou"],
                }
            )

    costs_rows: List[Dict[str, Any]] = []
    for arm_n, mf in (
        ("qwen3_r77_s1_5board", "r77_qwen3_s1_5board_meta.json"),
        ("qwen3_r77_s2_5board", "r77_qwen3_s2_5board_meta.json"),
        ("qwen2_r77_s1_5board", "r77_qwen2_s1_5board_meta.json"),
        ("qwen2_r77_s2_5board", "r77_qwen2_s2_5board_meta.json"),
        ("deepseek_r77_s4_s1", "r77_ds_s4_s1_meta.json"),
        ("deepseek_r77_s4_s2", "r77_ds_s4_s2_meta.json"),
    ):
        im = json.loads((RAW_DIR / mf).read_text(encoding="utf-8"))
        costs_rows.append(
            {
                "round": "phase1_round77",
                "arm": arm_n,
                "train_wall_s": 0.0,
                "infer_calls": im["calls"],
                "infer_gpu_s": im["total_infer_s"],
                "load_s": im["load_s"],
                "infer_peak_vram_mib": im["peak_vram_mib"],
            }
        )

    _write_csv(R77_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R77_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R77_ARTIFACTS / "matches.csv", matches_rows)

    r77_sum = {
        "schema_version": "r77_summary_v1",
        "round": "phase1_round77",
        "zero_new_training": True,
        "all_dual_scorers_exact": True,
        "pooled": pooled_summary,
        "per_board": per_board_summary,
        "family_mean_std_6board": fam_stats_6board,
        "costs": costs_rows,
    }
    (R77_ARTIFACTS / "r77_summary.json").write_text(json.dumps(r77_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Handoff
    lines = [
        "# Phase 1 Round 77 — Official 6-Family Cross-Board Generalization (`DSLR_DEV_6FAM`, 583 GT)",
        "",
        "Zero new training; 100% frozen R74/R75/R76 checkpoints evaluated on 5 unexposed boards (`s1, s2, s3, s4, s30`: 472 GT) + frozen `s20_front` (111 GT).",
        "",
        "## 1. Pooled Multi-Board Table C Comparison",
        "",
        "| Split | Arm | GT | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Geom TP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("qwen3_s1_600__5board_fresh_472gt", "5-Fresh (472 GT)"),
        ("qwen3_s1_600_crop7v3_pure__5board_fresh_472gt", "5-Fresh (472 GT)"),
        ("qwen2_s1_600__5board_fresh_472gt", "5-Fresh (472 GT)"),
        ("qwen2_s1_600_2stage_pure__5board_fresh_472gt", "5-Fresh (472 GT)"),
        ("qwen3_s1_600__6board_dslr_dev_6fam_583gt", "6-Fam All (583 GT)"),
        ("qwen3_s1_600_crop7v3_pure__6board_dslr_dev_6fam_583gt", "6-Fam All (583 GT)"),
        ("qwen2_s1_600__6board_dslr_dev_6fam_583gt", "6-Fam All (583 GT)"),
        ("qwen2_s1_600_2stage_pure__6board_dslr_dev_6fam_583gt", "6-Fam All (583 GT)"),
        ("deepseek_sub384_s1__2board_s4_s20_163gt", "DS 2-Board (163 GT)"),
        ("deepseek_sub384_2stage_pure__2board_s4_s20_163gt", "DS 2-Board (163 GT)"),
    ):
        s = pooled_summary[key]
        m = s["micro_iou50"]
        arm_n = key.split("__")[0]
        lines.append(
            f"| {label} | **{arm_n}** | {s['gt_total']} | **{m['tp']}** | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{s['macro_f1']:.4f}** | {s['geom_1to1_tp']}/{s['gt_total']} |"
        )
    lines.extend(["", "## 2. Across-Family Mean ± Std (All 6 Boards)"])
    for fam_arm, fs in fam_stats_6board.items():
        lines.append(f"- `{fam_arm}`: Micro-F1 = `{fs['micro_f1_6fam']['mean']:.4f} ± {fs['micro_f1_6fam']['std']:.4f}`, Macro-F1 = `{fs['macro_f1_6fam']['mean']:.4f} ± {fs['macro_f1_6fam']['std']:.4f}`")
    (R77_ARTIFACTS / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in results_rows:
        if r["split"] in ("5board_fresh_472gt", "6board_dslr_dev_6fam_583gt", "2board_s4_s20_163gt", "s4_front"):
            print(
                f"RESULT [{r['split']}] {r['arm']}: TP={r['tp']}/{r['gt_total']} FP={r['fp']} "
                f"F1={r['f1']:.4f} MacroF1={r['macro_f1_6cls']} GeomTP={r['geom_1to1_tp']}"
            )
    print("LOCK_AND_SCORE_R77_OK")


if __name__ == "__main__":
    main()
