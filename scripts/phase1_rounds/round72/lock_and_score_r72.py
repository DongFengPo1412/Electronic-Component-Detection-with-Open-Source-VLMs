"""Pre-GT lock, DeepSeek L3 flip-shift evaluation, dual-scorer 3-model Table B benchmark & overlays for R72."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, cleanroom_match_case, file_sha256, score_records_dual
from dslr_lib_r70 import TileSpec, reconstruct_board_from_tile_preds

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
R71_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round71-20261213")
R72_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round72-20261213")
R72_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round72-20261213")
RAW_DIR = R72_CACHE / "raw"


def pearson_r(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-9 or dy <= 1e-9:
        return None
    return round(num / (dx * dy), 4)


def render_overlay(roi_png_path: Path, roi_box: List[int], gt_boxes: List[Dict[str, Any]], pred_boxes: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    with Image.open(roi_png_path) as im:
        rgb = im.convert("RGB")
    rw, rh = rgb.size
    scale = min(1.0, 1600.0 / max(1, rw))
    dw, dh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    vis = rgb.resize((dw, dh), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(vis)
    rx1, ry1 = roi_box[0], roi_box[1]
    for g in gt_boxes:
        bx1, by1, bx2, by2 = g["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(0, 220, 90), width=2)
    for p in pred_boxes:
        bx1, by1, bx2, by2 = p["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(255, 90, 20), width=2)
    draw.rectangle([4, 4, min(dw - 4, 860), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def eval_ds_l3(calls: List[Dict[str, Any]], sealed_l3_gt: Dict[str, Any]) -> Dict[str, Any]:
    gt_map = sealed_l3_gt["gt_by_query"]
    valid_json_parse = 0
    blank_ok = 0
    blank_tot = 0
    real_ious: List[float] = []
    real_cerrs: List[float] = []
    iou50_hits = 0
    iou25_hits = 0
    pairs: Dict[str, Dict[str, Any]] = {}

    for c in calls:
        qid = c["query_id"]
        gt = gt_map[qid]
        p = c["parsed"]
        if p["parse_status"] in ("ok", "null", "regex_recovered"):
            valid_json_parse += 1
        if gt["is_blank_control"]:
            blank_tot += 1
            if p.get("is_null"):
                blank_ok += 1
        else:
            gt_bb = [float(v) for v in gt["bbox_norm1000"]]
            pred_bb = p.get("bbox_2d")
            iou = 0.0
            cerr = None
            pcx = pcy = None
            if pred_bb is not None and len(pred_bb) == 4:
                x1, y1, x2, y2 = [float(v) for v in pred_bb]
                if x2 > x1 and y2 > y1:
                    iou = cleanroom_box_iou(gt_bb, [x1, y1, x2, y2])
                    pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    gcx, gcy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
                    cerr = math.hypot(pcx - gcx, pcy - gcy)
                    real_cerrs.append(cerr)
            real_ious.append(iou)
            if iou >= 0.50:
                iou50_hits += 1
            if iou >= 0.25:
                iou25_hits += 1
            pairs.setdefault(gt["pair_id"], {"target_class": gt["target_class"]})[gt["variant"]] = {
                "gt_bb": gt_bb, "pred_bb": pred_bb, "iou": round(iou, 4),
                "cerr": round(cerr, 2) if cerr is not None else None,
                "pred_center": [pcx, pcy] if pcx is not None else None,
                "gt_center": [0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])],
            }

    cx_orig_list, cx_hflip_inv_list, hx_diffs = [], [], []
    cy_orig_list, cy_vflip_inv_list, vy_diffs = [], [], []
    hflip_half_shift_ok = 0
    vflip_half_shift_ok = 0
    valid_h_pairs = 0
    valid_v_pairs = 0

    for pd in pairs.values():
        o, h, v = pd["orig"], pd["hflip"], pd["vflip"]
        if o["pred_center"] and h["pred_center"]:
            valid_h_pairs += 1
            cxo, cxh = o["pred_center"][0], h["pred_center"][0]
            cx_orig_list.append(cxo)
            cx_hflip_inv_list.append(1000.0 - cxh)
            hx_diffs.append(abs((cxo + cxh) - 1000.0))
            if ((o["gt_center"][0] < 500.0 and cxo < 500.0 and cxh > 500.0) or (o["gt_center"][0] > 500.0 and cxo > 500.0 and cxh < 500.0)):
                hflip_half_shift_ok += 1
        if o["pred_center"] and v["pred_center"]:
            valid_v_pairs += 1
            cyo, cyv = o["pred_center"][1], v["pred_center"][1]
            cy_orig_list.append(cyo)
            cy_vflip_inv_list.append(1000.0 - cyv)
            vy_diffs.append(abs((cyo + cyv) - 1000.0))
            if ((o["gt_center"][1] < 500.0 and cyo < 500.0 and cyv > 500.0) or (o["gt_center"][1] > 500.0 and cyo > 500.0 and cyv < 500.0)):
                vflip_half_shift_ok += 1

    return {
        "schema_version": "r72_ds_l3_eval_v1",
        "total_calls": len(calls),
        "json_parse_rate": f"{valid_json_parse}/{len(calls)}",
        "blank_control_null": f"{blank_ok}/{blank_tot}",
        "real_flip_count": len(real_ious),
        "iou50_hits": f"{iou50_hits}/{len(real_ious)}",
        "iou25_hits": f"{iou25_hits}/{len(real_ious)}",
        "mean_iou": round(sum(real_ious) / max(1, len(real_ious)), 4),
        "mean_center_err_1000px": round(sum(real_cerrs) / max(1, len(real_cerrs)), 2) if real_cerrs else None,
        "flip_coordinate_following": {
            "valid_hflip_pairs": valid_h_pairs,
            "mean_abs_xorig_plus_xhflip_minus_1000": round(sum(hx_diffs) / max(1, len(hx_diffs)), 2) if hx_diffs else None,
            "pearson_r_cx_orig_vs_1000_minus_hflip": pearson_r(cx_orig_list, cx_hflip_inv_list),
            "hflip_correct_half_shift": f"{hflip_half_shift_ok}/{len(pairs)}",
            "valid_vflip_pairs": valid_v_pairs,
            "mean_abs_yorig_plus_yvflip_minus_1000": round(sum(vy_diffs) / max(1, len(vy_diffs)), 2) if vy_diffs else None,
            "pearson_r_cy_orig_vs_1000_minus_vflip": pearson_r(cy_orig_list, cy_vflip_inv_list),
            "vflip_correct_half_shift": f"{vflip_half_shift_ok}/{len(pairs)}",
        },
        "pairs_detail": pairs,
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    R72_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R72_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # 1. GT-Free Reconstruction & Pre-GT Lock
    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    assert r70_in.get("gt_included") is False
    s20_in = r70_in["s20_front_t768"]
    s20_w_roi = next(b for b in r70_in["w_roi_6board"] if b["side_id"] == "s20_front")
    s20_specs = [
        TileSpec(
            tile_index=int(t["tile_index"]), row=int(t["row"]), col=int(t["col"]),
            roi_x1=int(t["roi_x1"]), roi_y1=int(t["roi_y1"]), roi_x2=int(t["roi_x2"]), roi_y2=int(t["roi_y2"]),
            valid_w=int(t["valid_w"]), valid_h=int(t["valid_h"]), tile_size=int(t["tile_size"]),
            own_gx1=float(t["own_gx1"]), own_gy1=float(t["own_gy1"]), own_gx2=float(t["own_gx2"]), own_gy2=float(t["own_gy2"]),
            is_last_col=bool(t["is_last_col"]), is_last_row=bool(t["is_last_row"]),
        )
        for t in s20_in["tiles"]
    ]

    ds_l3_calls = [json.loads(ln) for ln in (RAW_DIR / "r72_ds_l3_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_tB_calls = [json.loads(ln) for ln in (RAW_DIR / "r72_ds_tableB_s20_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q3_tB_calls = [json.loads(ln) for ln in (RAW_DIR / "r72_qwen3_tableB_s20_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    pred_records = []
    for arm_id, m_key, m_name, c_list in (
        ("deepseek_tableB_240", "deepseek", "DeepSeek-VL-1.3B-Chat", ds_tB_calls),
        ("qwen3_tableB_240", "qwen3", "Qwen3-VL-2B-Instruct", q3_tB_calls),
    ):
        t_items = {int(c["tile_index"]): c["parsed"].get("items", []) for c in c_list}
        rec = reconstruct_board_from_tile_preds(s20_specs, t_items, iou_thresh=0.50)
        pred_records.append({
            "schema_version": "r72_pred_record_v1",
            "arm": arm_id, "sample_id": "s20_front", "board_id": "s20", "family_id": s20_in["family_id"],
            "model_key": m_key, "model_name": m_name, "mode": "T",
            "call_count": len(c_list),
            "vis_tokens_total": sum(int(c["vis_tokens"]) for c in c_list),
            "gen_tokens_total": sum(int(c["gen_tokens"]) for c in c_list),
            "trunc_count": sum(1 for c in c_list if c["truncated"]),
            "eos_hit_count": sum(1 for c in c_list if c["eos_hit"]),
            "gpu_s_total": round(sum(float(c["gpu_s"]) for c in c_list), 3),
            "stage_counts": rec["counts"],
            "predictions": rec["post_nms_boxes"],
        })

    calls_out = R72_ARTIFACTS / "calls.jsonl"
    preds_out = R72_ARTIFACTS / "predictions.jsonl"
    all_calls = ds_l3_calls + ds_tB_calls + q3_tB_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r72_pre_gt_lock_v1", "round": "phase1_round72",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R72_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # 2. Score L3 + Dual-Score Table B 240 arms on s20_front
    sealed_l3 = json.loads((R72_CACHE / "corpus" / "sealed_l3_test_gt.json").read_text(encoding="utf-8"))
    ds_l3_eval = eval_ds_l3(ds_l3_calls, sealed_l3)
    (R72_ARTIFACTS / "ds_l3_single_box_eval.json").write_text(json.dumps(ds_l3_eval, indent=2, ensure_ascii=False), encoding="utf-8")

    sealed_r70_gt = json.loads((R70_CACHE / "sealed_gt" / "r70_gt_sealed.json").read_text(encoding="utf-8"))
    assert_not_sealed_board("s20")
    s20_gt = sealed_r70_gt["s20_front_gt"]
    gt_map = {
        "s20_front": {
            "width": s20_gt["image_w"], "height": s20_gt["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in s20_gt["annotations"]],
            "ignore": [],
        }
    }

    results_rows: List[Dict[str, Any]] = []
    matches_rows: List[Dict[str, Any]] = []
    tableB_arms: Dict[str, Any] = {}

    for pr in pred_records:
        arm_id = pr["arm"]
        norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
        sc = score_records_dual(
            [{
                "case_id": "s20_front", "query_kind": "six_class", "predictions_in_scope": norm_preds,
                "unauthorized_boxes": [], "truncated": pr["trunc_count"] > 0,
                "duplicate_count": max(0, pr["stage_counts"]["raw_global"] - pr["stage_counts"]["post_nms"]),
            }],
            gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True,
        )
        assert sc["dual_match_exact"] is True, f"Dual scorer mismatch on {arm_id}"

        m50 = sc["engine_b_cleanroom"]
        mc = cleanroom_match_case(gt_map["s20_front"]["boxes"], norm_preds, iou_thresh=0.50, img_w=s20_gt["image_w"], img_h=s20_gt["image_h"])
        render_overlay(
            Path(s20_w_roi["whole_roi_png"]), s20_in["roi_box"], gt_map["s20_front"]["boxes"],
            norm_preds, overlays_dir / f"s20_front_{arm_id}_overlay.png", f"s20_front | {arm_id}",
        )

        results_rows.append({
            "round": "phase1_round72", "arm": arm_id, "model_name": pr["model_name"], "mode": "T",
            "scope": "s20_front", "gt_total": sc["gt_total"],
            "tp": m50["tp"], "fp": m50["fp"], "fn": m50["fn"],
            "precision": m50["precision"], "recall": m50["recall"], "f1": m50["f1"],
            "macro_f1_6cls": sc["macro_f1"], "iou75_tp": sc["iou75"]["tp"], "iou75_f1": sc["iou75"]["f1"],
            "geom_1to1_tp": sc["geom_1to1_tp"], "dual_match_exact": sc["dual_match_exact"],
            "calls": pr["call_count"], "trunc_count": pr["trunc_count"], "gpu_s_total": pr["gpu_s_total"],
        })
        for gr in mc["gt_rows"]:
            matches_rows.append({
                "round": "phase1_round72", "arm": arm_id, "sample_id": "s20_front", "record_type": "GT",
                "item_id": gr["id"], "label": gr["label"], "size_bucket": gr["size_bucket"],
                "match_status": gr["match_status"], "matched_iou": gr["matched_iou"],
            })
        for p_r in mc["pred_rows"]:
            matches_rows.append({
                "round": "phase1_round72", "arm": arm_id, "sample_id": "s20_front", "record_type": "PRED",
                "item_id": p_r["pred_index"], "label": p_r["label"], "size_bucket": "",
                "match_status": p_r["match_status"], "matched_iou": p_r["matched_iou"],
            })

        tableB_arms[arm_id] = {
            "model_name": pr["model_name"], "gt_total": sc["gt_total"], "micro_iou50": m50,
            "macro_f1": sc["macro_f1"], "iou75": sc["iou75"], "geom_1to1_tp": sc["geom_1to1_tp"],
            "per_class": sc["per_class"], "size_buckets": sc["size_buckets"], "stage_counts": pr["stage_counts"],
            "trunc_count": pr["trunc_count"], "gpu_s_total": pr["gpu_s_total"],
        }

    # Include R71 Qwen2 Table B arm for official 3-model Table B JSON
    r71_sum = json.loads((R71_ARTIFACTS / "r71_summary.json").read_text(encoding="utf-8"))
    q2_r71 = r71_sum["qwen2_s20_front"]["r71_qwen2_native_sft"]
    tableB_arms["qwen2_r71_native_sft"] = {
        "model_name": "Qwen2-VL-2B-Instruct", "gt_total": q2_r71["gt_total"], "micro_iou50": q2_r71["micro_iou50"],
        "macro_f1": q2_r71["macro_f1"], "iou75": q2_r71["iou75"], "geom_1to1_tp": q2_r71["geom_1to1_tp"],
        "per_class": q2_r71["per_class"], "size_buckets": q2_r71["size_buckets"], "stage_counts": q2_r71["stage_counts"],
        "trunc_count": 18, "gpu_s_total": q2_r71["infer_meta"]["total_infer_s"],
    }

    r70_sum = json.loads((R70_ARTIFACTS / "r70_summary.json").read_text(encoding="utf-8"))
    comp_doc = {
        "schema_version": "r72_tableB_3model_s20_comparison_v1",
        "eval_board": "s20_front (unseen physical family, 111 GT, 35 tiles @ 768x768, 576 visual tokens)",
        "shared_training_budget": "240 pure-train tiles (7 families, 1,033 boxes), 2 epochs = 60 optimizer steps, LoRA r=16, seed=71",
        "tableA_base_s20_t768": {
            "Qwen2-VL-2B-Instruct": {"tp": 5, "fp": 68, "fn": 106, "f1": 0.0543},
            "DeepSeek-VL-1.3B-Chat": {"tp": 0, "fp": 0, "fn": 111, "f1": 0.0},
            "Qwen3-VL-2B-Instruct": r70_sum["arms"]["qwen3__T768_compact1024"]["micro_iou50"],
        },
        "tableB_sft_240_s20_t768": tableB_arms,
    }
    (R72_ARTIFACTS / "tableB_3model_s20_comparison.json").write_text(json.dumps(comp_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    costs_rows = []
    for arm_name, tr_p, inf_p in (
        ("ds_l3_single_box", RAW_DIR / "r72_ds_l3_single_box_train_meta.json", RAW_DIR / "r72_ds_l3_infer_meta.json"),
        ("deepseek_tableB_240", RAW_DIR / "r72_deepseek_tableB_240_train_meta.json", RAW_DIR / "r72_ds_tableB_s20_meta.json"),
        ("qwen3_tableB_240", RAW_DIR / "r72_qwen3_tableB_train_meta.json", RAW_DIR / "r72_qwen3_tableB_s20_meta.json"),
    ):
        tm = json.loads(tr_p.read_text(encoding="utf-8"))
        im = json.loads(inf_p.read_text(encoding="utf-8"))
        costs_rows.append({
            "round": "phase1_round72", "arm": arm_name, "train_wall_s": tm["train_wall_s"],
            "train_peak_vram_mib": tm["peak_vram_mib"], "loss_first": tm["loss_first3"][0]["loss"],
            "loss_last": tm["loss_last3"][-1]["loss"], "infer_calls": im["calls"],
            "infer_gpu_s": im["total_infer_s"], "infer_peak_vram_mib": im["peak_vram_mib"],
        })

    _write_csv(R72_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R72_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R72_ARTIFACTS / "matches.csv", matches_rows)

    summary_doc = {
        "schema_version": "r72_summary_v1", "round": "phase1_round72", "all_dual_scorers_exact": True,
        "ds_l3_eval": ds_l3_eval, "tableB_comparison": comp_doc, "costs": costs_rows,
    }
    (R72_ARTIFACTS / "r72_summary.json").write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build handoff.md
    fl = ds_l3_eval["flip_coordinate_following"]
    lines = [
        "# Phase 1 Round 72 — DeepSeek L3 + First Fair 3-Model Table B (240-Tile SFT) Handoff",
        "",
        "## 1. Protocol & Integrity",
        f"- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`{lock_doc['artifacts']['predictions.jsonl']['sha256'][:16]}...`.",
        "- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41 == cleanroom_v1`, 0 discrepancies).",
        "- **Equal-Budget Table B Contract**: Shared 240 pure-train tiles (7 families, 1,033 boxes), 2 epochs (60 optimizer steps), LoRA `r=16, alpha=32`, 576 visual tokens, unseen `s20_front` (111 GT, 35 tiles).",
        "",
        "## 2. Official Table B Equal-Budget 3-Model Comparison (`s20_front`, 111 GT)",
        "",
        "| Model | Checkpoint | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Geom 1-to-1 TP | Weak TP (`ind/dio/tra`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        "| `Qwen2-VL-2B` | R69 Base `T_768` | 5 | 68 | 106 | 0.0685 | 0.0450 | 0.0543 | - | - | - | 0/3, 0/9, 0/2 |",
        "| `DeepSeek-VL-1.3B` | R70 Base `dense10` | 0 | 20 | 83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | - |",
        "| `Qwen3-VL-2B` | R70 Base `Compact1024` | 26 | 195 | 85 | 0.1176 | 0.2342 | 0.1566 | 0.1583 | - | 42 | - |",
    ]
    for arm_id in ("qwen2_r71_native_sft", "deepseek_tableB_240", "qwen3_tableB_240"):
        a = tableB_arms[arm_id]
        m = a["micro_iou50"]
        w_str = ", ".join(f"{c}:{a['per_class'][c]['tp']}/{a['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(
            f"| `{a['model_name']}` | **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['fn']} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"**{m['f1']:.4f}** | **{a['macro_f1']:.4f}** | {a['iou75']['tp']} | **{a['geom_1to1_tp']}** | {w_str} |"
        )
    lines.extend([
        "",
        "## 3. DeepSeek-VL-1.3B-Chat Charter §5.3 L3 Single-Box Flip-Shift (`ds_l3_single_box`)",
        f"- **JSON Parse Rate**: `{ds_l3_eval['json_parse_rate']}` | **Blank `null` Control**: `{ds_l3_eval['blank_control_null']}`",
        f"- **Localization (`24` unseen orig/hflip/vflip)**: `IoU>=0.50`=`{ds_l3_eval['iou50_hits']}`, `IoU>=0.25`=`{ds_l3_eval['iou25_hits']}`, mean IoU=`{ds_l3_eval['mean_iou']}`, mean center err=`{ds_l3_eval['mean_center_err_1000px']}` (`[0,1000]` scale).",
        f"- **Flip Coordinate Following**: `r(cx_orig, 1000-cx_hflip)`=`{fl['pearson_r_cx_orig_vs_1000_minus_hflip']}` (mean err=`{fl['mean_abs_xorig_plus_xhflip_minus_1000']}`, half-shift=`{fl['hflip_correct_half_shift']}`), `r(cy_orig, 1000-cy_vflip)`=`{fl['pearson_r_cy_orig_vs_1000_minus_vflip']}` (mean err=`{fl['mean_abs_yorig_plus_yvflip_minus_1000']}`, half-shift=`{fl['vflip_correct_half_shift']}`).",
        "",
    ])
    (R72_ARTIFACTS / "handoff.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"LOCK_AND_SCORE_R72_OK ds_l3_iou50={ds_l3_eval['iou50_hits']} "
        f"ds_tB_f1={tableB_arms['deepseek_tableB_240']['micro_iou50']['f1']:.4f} "
        f"q3_tB_f1={tableB_arms['qwen3_tableB_240']['micro_iou50']['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
