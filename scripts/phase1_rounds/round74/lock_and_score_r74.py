"""Pre-GT lock, dual-scorer R74 pure 2-stage eval, 320px Crop7-v2 3-model matrix & DeepSeek Zoom256 eval."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, cleanroom_match_case, compute_prf, file_sha256, score_records_dual
from dslr_lib_r70 import same_class_nms

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R73_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round73-20261213")
R74_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213")
R74_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round74-20261213")
RAW_DIR = R74_CACHE / "raw"

CLASSES_7 = CANONICAL_SIX + ("background",)


def pearson_r(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 4) if (dx > 1e-9 and dy > 1e-9) else None


def render_overlay(roi_png_path: Path, roi_box: List[int], gt_boxes: List[Dict[str, Any]], pred_boxes: List[Dict[str, Any]], out_png: Path, title: str) -> None:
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
    draw.rectangle([4, 4, min(dw - 4, 880), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def eval_crop7_diag(calls: List[Dict[str, Any]], gt_by_crop: Dict[str, Any]) -> Dict[str, Any]:
    assert len(calls) == 141
    correct_7 = 0
    parse_fail = 0
    per_cls: Dict[str, Dict[str, int]] = {c: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASSES_7}
    conf: Dict[str, Dict[str, int]] = {c: {} for c in CLASSES_7}
    for call in calls:
        cid = call.get("crop_id") or call["item_id"]
        gt_lbl = gt_by_crop[cid]["label"]
        pr_lbl = call["pred_label"]
        per_cls[gt_lbl]["gt"] += 1
        conf[gt_lbl][pr_lbl] = conf[gt_lbl].get(pr_lbl, 0) + 1
        if pr_lbl not in CLASSES_7:
            parse_fail += 1
            per_cls[gt_lbl]["fn"] += 1
            continue
        per_cls[pr_lbl]["pred"] += 1
        if pr_lbl == gt_lbl:
            correct_7 += 1
            per_cls[gt_lbl]["tp"] += 1
        else:
            per_cls[gt_lbl]["fn"] += 1
            per_cls[gt_lbl]["fp"] += 1

    cls_metrics: Dict[str, Any] = {}
    comp_f1s: List[float] = []
    for c in CLASSES_7:
        d = per_cls[c]
        prf = compute_prf(d["tp"], d["fp"], d["fn"], has_gt=(d["gt"] > 0))
        cls_metrics[c] = {"gt": d["gt"], "pred": d["pred"], **prf}
        if c in CANONICAL_SIX and prf["f1"] is not None:
            comp_f1s.append(prf["f1"])

    return {
        "total_crops": len(calls), "accuracy_7way": round(correct_7 / len(calls), 4),
        "hits_7way": f"{correct_7}/{len(calls)}",
        "component_macro_f1_6cls": round(sum(comp_f1s) / len(comp_f1s), 4),
        "background_specificity": round(per_cls["background"]["tp"] / max(1, per_cls["background"]["gt"]), 4),
        "parse_fail": parse_fail, "per_class": cls_metrics, "confusion": conf,
    }


def eval_zoom256(calls: List[Dict[str, Any]], gt_by_query: Dict[str, Any]) -> Dict[str, Any]:
    parse_ok = blank_ok = blank_tot = iou50 = iou25 = 0
    ious: List[float] = []
    cerrs: List[float] = []
    pairs: Dict[str, Dict[str, Any]] = {}
    for c in calls:
        qid = c["item_id"]
        gt = gt_by_query[qid]
        if c["parse_status"] in ("ok", "null", "regex_recovered"):
            parse_ok += 1
        if gt["is_blank"]:
            blank_tot += 1
            if c.get("is_null"):
                blank_ok += 1
        else:
            gt_bb = [float(v) for v in gt["bbox_norm1000"]]
            pr_bb = c.get("bbox_2d")
            iou = 0.0
            pcx = pcy = cerr = None
            if pr_bb is not None and len(pr_bb) == 4:
                x1, y1, x2, y2 = [float(v) for v in pr_bb]
                if x2 > x1 and y2 > y1:
                    iou = cleanroom_box_iou(gt_bb, [x1, y1, x2, y2])
                    pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    gcx, gcy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
                    cerr = math.hypot(pcx - gcx, pcy - gcy)
                    cerrs.append(cerr)
            ious.append(iou)
            if iou >= 0.50:
                iou50 += 1
            if iou >= 0.25:
                iou25 += 1
            pairs.setdefault(gt["pair_id"], {"target_class": gt["target_class"]})[gt["variant"]] = {
                "gt_bb": gt_bb, "pred_bb": pr_bb, "iou": round(iou, 4),
                "cerr": round(cerr, 2) if cerr is not None else None,
                "pred_center": [pcx, pcy] if pcx is not None else None,
            }

    cxo_l, cxh_inv, hx_d = [], [], []
    cyo_l, cyv_inv, vy_d = [], [], []
    for pd in pairs.values():
        o, h, v = pd["orig"], pd["hflip"], pd["vflip"]
        if o["pred_center"] and h["pred_center"]:
            cxo_l.append(o["pred_center"][0])
            cxh_inv.append(1000.0 - h["pred_center"][0])
            hx_d.append(abs((o["pred_center"][0] + h["pred_center"][0]) - 1000.0))
        if o["pred_center"] and v["pred_center"]:
            cyo_l.append(o["pred_center"][1])
            cyv_inv.append(1000.0 - v["pred_center"][1])
            vy_d.append(abs((o["pred_center"][1] + v["pred_center"][1]) - 1000.0))

    return {
        "total_calls": len(calls), "json_parse_rate": f"{parse_ok}/{len(calls)}",
        "blank_null_control": f"{blank_ok}/{blank_tot}",
        "iou50_hits": f"{iou50}/{len(ious)}", "iou25_hits": f"{iou25}/{len(ious)}",
        "mean_iou": round(sum(ious) / max(1, len(ious)), 4),
        "mean_center_err_1000px": round(sum(cerrs) / max(1, len(cerrs)), 2) if cerrs else None,
        "flip_correlation": {
            "pearson_r_cx_hflip": pearson_r(cxo_l, cxh_inv),
            "mean_abs_xorig_plus_xhflip_minus_1000": round(sum(hx_d) / max(1, len(hx_d)), 2) if hx_d else None,
            "pearson_r_cy_vflip": pearson_r(cyo_l, cyv_inv),
            "mean_abs_yorig_plus_yvflip_minus_1000": round(sum(vy_d) / max(1, len(vy_d)), 2) if vy_d else None,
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
    R74_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R74_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    eval_in = json.loads((R74_CACHE / "corpus" / "r74_eval_inputs_only.json").read_text(encoding="utf-8"))
    assert eval_in.get("gt_included") is False
    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    s20_w_roi = next(b for b in r70_in["w_roi_6board"] if b["side_id"] == "s20_front")

    q3_calls = [json.loads(ln) for ln in (RAW_DIR / "r74_qwen3_crop7_v2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_calls = [json.loads(ln) for ln in (RAW_DIR / "r74_qwen2_crop7_v2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_crop_calls = [json.loads(ln) for ln in (RAW_DIR / "r74_ds_crop7_v2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_zoom_calls = [json.loads(ln) for ln in (RAW_DIR / "r74_ds_zoom256_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    q3_by_id = {c["crop_id"]: c for c in q3_calls if c["suite"] == "qwen3_s20_proposals"}
    q2_by_id = {c["crop_id"]: c for c in q2_calls if c["suite"] == "qwen2_s20_proposals"}

    pred_records = []
    for arm_id, m_key, m_name, props, pred_map in (
        ("qwen3_r74_2stage_pure", "qwen3", "Qwen3-VL-2B-Instruct", eval_in["qwen3_s20_proposals"], q3_by_id),
        ("qwen2_r74_2stage_pure", "qwen2", "Qwen2-VL-2B-Instruct", eval_in["qwen2_s20_proposals"], q2_by_id),
    ):
        kept: List[Dict[str, Any]] = []
        dropped_bg = parse_fail = relabeled = 0
        for p in props:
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
        pred_records.append({
            "schema_version": "r74_pred_record_v1", "arm": arm_id, "sample_id": "s20_front",
            "board_id": "s20", "model_key": m_key, "model_name": m_name,
            "input_proposals": len(props), "dropped_background": dropped_bg,
            "parse_fail": parse_fail, "relabeled": relabeled,
            "post_nms_count": len(post_nms), "predictions": post_nms,
        })

    calls_out = R74_ARTIFACTS / "calls.jsonl"
    preds_out = R74_ARTIFACTS / "predictions.jsonl"
    all_calls = q3_calls + q2_calls + ds_crop_calls + ds_zoom_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r74_pre_gt_lock_v1", "round": "phase1_round74",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R74_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Score against sealed GT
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

    results_rows, matches_rows = [], []
    e2e_summary: Dict[str, Any] = {}
    for pr in pred_records:
        arm_id = pr["arm"]
        norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
        sc = score_records_dual(
            [{"case_id": "s20_front", "query_kind": "six_class", "predictions_in_scope": norm_preds, "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0}],
            gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True,
        )
        assert sc["dual_match_exact"] is True
        m50 = sc["engine_b_cleanroom"]
        mc = cleanroom_match_case(gt_map["s20_front"]["boxes"], norm_preds, iou_thresh=0.50, img_w=s20_gt["image_w"], img_h=s20_gt["image_h"])
        render_overlay(
            Path(s20_w_roi["whole_roi_png"]), r70_in["s20_front_t768"]["roi_box"],
            gt_map["s20_front"]["boxes"], norm_preds,
            overlays_dir / f"s20_front_{arm_id}_overlay.png", f"s20_front | {arm_id}",
        )
        results_rows.append({
            "round": "phase1_round74", "arm": arm_id, "model_name": pr["model_name"], "scope": "s20_front",
            "gt_total": sc["gt_total"], "tp": m50["tp"], "fp": m50["fp"], "fn": m50["fn"],
            "precision": m50["precision"], "recall": m50["recall"], "f1": m50["f1"],
            "macro_f1_6cls": sc["macro_f1"], "iou75_tp": sc["iou75"]["tp"],
            "geom_1to1_tp": sc["geom_1to1_tp"], "dual_match_exact": sc["dual_match_exact"],
            "dropped_bg": pr["dropped_background"], "relabeled": pr["relabeled"],
        })
        for gr in mc["gt_rows"]:
            matches_rows.append({"round": "phase1_round74", "arm": arm_id, "sample_id": "s20_front", "record_type": "GT", "item_id": gr["id"], "label": gr["label"], "size_bucket": gr["size_bucket"], "match_status": gr["match_status"], "matched_iou": gr["matched_iou"]})
        for p_r in mc["pred_rows"]:
            matches_rows.append({"round": "phase1_round74", "arm": arm_id, "sample_id": "s20_front", "record_type": "PRED", "item_id": p_r["pred_index"], "label": p_r["label"], "size_bucket": "", "match_status": p_r["match_status"], "matched_iou": p_r["matched_iou"]})
        e2e_summary[arm_id] = {
            "model_name": pr["model_name"], "gt_total": sc["gt_total"], "micro_iou50": m50,
            "macro_f1": sc["macro_f1"], "iou75": sc["iou75"], "geom_1to1_tp": sc["geom_1to1_tp"],
            "per_class": sc["per_class"], "filter_stats": {
                "input_proposals": pr["input_proposals"], "dropped_background": pr["dropped_background"],
                "parse_fail": pr["parse_fail"], "relabeled": pr["relabeled"], "final_preds": pr["post_nms_count"],
            },
        }

    sealed_diag = json.loads((R74_CACHE / "corpus" / "sealed_r74_diag_gt.json").read_text(encoding="utf-8"))["gt_by_crop"]
    crop7_diag = {
        "qwen3_crop7_v2": eval_crop7_diag([c for c in q3_calls if c["suite"] == "s20_oracle_crop7_diag"], sealed_diag),
        "qwen2_crop7_v2": eval_crop7_diag([c for c in q2_calls if c["suite"] == "s20_oracle_crop7_diag"], sealed_diag),
        "deepseek_crop7_v2": eval_crop7_diag(ds_crop_calls, sealed_diag),
    }
    (R74_ARTIFACTS / "crop7v2_3model_diag_r74.json").write_text(json.dumps({"schema_version": "r74_crop7v2_diag_v1", "models": crop7_diag}, indent=2), encoding="utf-8")

    sealed_zoom = json.loads((R74_CACHE / "corpus" / "sealed_ds_zoom256_gt.json").read_text(encoding="utf-8"))["gt_by_query"]
    zoom_eval = eval_zoom256(ds_zoom_calls, sealed_zoom)
    (R74_ARTIFACTS / "ds_zoom256_eval.json").write_text(json.dumps(zoom_eval, indent=2), encoding="utf-8")

    costs_rows = []
    for arm_n, tr_f, inf_f in (
        ("qwen3_crop7_v2", "r74_qwen3_crop7_v2_train_meta.json", "r74_qwen3_crop7_v2_infer_meta.json"),
        ("qwen2_crop7_v2", "r74_qwen2_crop7_v2_train_meta.json", "r74_qwen2_crop7_v2_infer_meta.json"),
        ("ds_crop7_v2", "r74_ds_crop7_v2_train_meta.json", "r74_ds_crop7_v2_infer_meta.json"),
        ("ds_zoom256_box", "r74_ds_zoom256_box_train_meta.json", "r74_ds_zoom256_infer_meta.json"),
    ):
        tm = json.loads((RAW_DIR / tr_f).read_text(encoding="utf-8"))
        im = json.loads((RAW_DIR / inf_f).read_text(encoding="utf-8"))
        costs_rows.append({
            "round": "phase1_round74", "arm": arm_n, "train_wall_s": tm["train_wall_s"],
            "train_peak_vram_mib": tm["peak_vram_mib"], "loss_first": tm["loss_first3"][0]["loss"],
            "loss_last": tm["loss_last3"][-1]["loss"], "infer_calls": im["calls"],
            "infer_gpu_s": im["total_infer_s"], "infer_peak_vram_mib": im["peak_vram_mib"],
        })

    _write_csv(R74_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R74_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R74_ARTIFACTS / "matches.csv", matches_rows)

    r73_sum = json.loads((R73_ARTIFACTS / "r73_summary.json").read_text(encoding="utf-8"))
    r74_sum = {
        "schema_version": "r74_summary_v1", "round": "phase1_round74", "all_dual_scorers_exact": True,
        "end_to_end_2stage_pure": e2e_summary, "crop7v2_3model_diag": crop7_diag,
        "r73_crop7_baseline": r73_sum["crop7_3model_diag"], "deepseek_zoom256_eval": zoom_eval, "costs": costs_rows,
    }
    (R74_ARTIFACTS / "r74_summary.json").write_text(json.dumps(r74_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Handoff
    lines = [
        "# Phase 1 Round 74 — 320px Crop7-v2 (Qwen3 Visual Merger+DeepStack) & DeepSeek Zoom256 Handoff",
        "",
        "## 1. Pure Single-Model End-to-End Detection on Unseen `s20_front` (111 GT)",
        "",
        "| Model | Config | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        "| `Qwen2-VL-2B` | R73 `2stage_pure` (224px) | 17 | 88 | 94 | 0.1619 | 0.1532 | 0.1574 | 0.2284 | 1/3, 1/9, 2/2 |",
    ]
    for arm_id, prev_l in (
        ("qwen2_r74_2stage_pure", None),
        ("qwen3_r74_2stage_pure", "| `Qwen3-VL-2B` | R73 `2stage_pure` (224px) | 35 | 73 | 76 | 0.3241 | 0.3153 | 0.3196 | 0.3321 | 2/3, 2/9, 1/2 |"),
    ):
        if prev_l:
            lines.append(prev_l)
        e = e2e_summary[arm_id]
        m = e["micro_iou50"]
        w_str = ", ".join(f"{c}:{e['per_class'][c]['tp']}/{e['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(
            f"| `{e['model_name']}` | **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{e['macro_f1']:.4f}** | **{w_str}** |"
        )

    lines.extend(["", "## 2. Diagnostic 7-Way Zoomed-Crop v2 (320px, Realistic Ratios, 141 Unseen Crops)", "", "| Model Arm | 7-Way Acc | 6-Cls Macro-F1 | BG Spec | Cap Rec | Res Rec | Ind Rec | Dio Rec | Tra Rec | IC Rec |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for ak in ("qwen2_crop7_v2", "deepseek_crop7_v2", "qwen3_crop7_v2"):
        d = crop7_diag[ak]
        pc = d["per_class"]
        lines.append(
            f"| `{ak}` | **{d['accuracy_7way']:.2%}** ({d['hits_7way']}) | **{d['component_macro_f1_6cls']:.4f}** | {d['background_specificity']:.2%} | "
            + " | ".join(f"{pc[c]['recall']:.2%}" for c in ("capacitor", "resistor", "inductor", "diode", "transistor", "ic")) + " |"
        )
    fc = zoom_eval["flip_correlation"]
    lines.extend([
        "",
        "## 3. DeepSeek Warm-Started `256×256` Zoomed Single-Box Regression (`ds_zoom256_box`, 28 unseen)",
        f"- **Parse Rate**: `{zoom_eval['json_parse_rate']}` | **Empty `null` Control**: `{zoom_eval['blank_null_control']}`",
        f"- **Localization (`24` unseen jitter/flip)**: `IoU>=0.50`=`{zoom_eval['iou50_hits']}`, `IoU>=0.25`=`{zoom_eval['iou25_hits']}`, mean IoU=`{zoom_eval['mean_iou']}`, mean center err=`{zoom_eval['mean_center_err_1000px']}`.",
        f"- **Flip Correlation**: `r_cx(hflip)`=`{fc['pearson_r_cx_hflip']}`, `r_cy(vflip)`=`{fc['pearson_r_cy_vflip']}`.",
        "",
    ])
    (R74_ARTIFACTS / "handoff.md").write_text("\n".join(lines), encoding="utf-8")

    q3e = e2e_summary["qwen3_r74_2stage_pure"]
    q2e = e2e_summary["qwen2_r74_2stage_pure"]
    print(
        f"LOCK_AND_SCORE_R74_OK q3_2stage_f1={q3e['micro_iou50']['f1']:.4f} (macro={q3e['macro_f1']:.4f}) "
        f"q2_2stage_f1={q2e['micro_iou50']['f1']:.4f} (macro={q2e['macro_f1']:.4f}) "
        f"q3_crop={crop7_diag['qwen3_crop7_v2']['accuracy_7way']:.2%} "
        f"q2_crop={crop7_diag['qwen2_crop7_v2']['accuracy_7way']:.2%} "
        f"ds_crop={crop7_diag['deepseek_crop7_v2']['accuracy_7way']:.2%} "
        f"ds_zoom256_iou50={zoom_eval['iou50_hits']}"
    )


if __name__ == "__main__":
    main()
