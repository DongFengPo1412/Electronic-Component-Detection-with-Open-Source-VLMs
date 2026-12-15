"""Pre-GT lock, dual-scorer pure 2-stage end-to-end eval, 3-model crop7 matrix & DeepSeek 4x4 grid eval for R73."""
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
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_match_case, compute_prf, file_sha256, score_records_dual
from dslr_lib_r70 import same_class_nms

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R71_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round71-20261213")
R72_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round72-20261213")
R73_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round73-20261213")
R73_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round73-20261213")
RAW_DIR = R73_CACHE / "raw"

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
            per_cls[pr_lbl]["fp"] += 1

    cls_metrics: Dict[str, Any] = {}
    comp_f1s: List[float] = []
    for c in CLASSES_7:
        d = per_cls[c]
        prf = compute_prf(d["tp"], d["fp"], d["fn"], has_gt=(d["gt"] > 0))
        cls_metrics[c] = {"gt": d["gt"], "pred": d["pred"], **prf}
        if c in CANONICAL_SIX and prf["f1"] is not None:
            comp_f1s.append(prf["f1"])

    return {
        "total_crops": len(calls),
        "accuracy_7way": round(correct_7 / len(calls), 4),
        "hits_7way": f"{correct_7}/{len(calls)}",
        "component_macro_f1_6cls": round(sum(comp_f1s) / len(comp_f1s), 4),
        "background_specificity": round(per_cls["background"]["tp"] / max(1, per_cls["background"]["gt"]), 4),
        "parse_fail": parse_fail,
        "per_class": cls_metrics,
        "confusion": conf,
    }


def eval_grid4x4(calls: List[Dict[str, Any]], gt_by_query: Dict[str, Any]) -> Dict[str, Any]:
    exact_hits = 0
    manhattan1_hits = 0
    real_tot = 0
    blank_ok = 0
    blank_tot = 0
    pairs: Dict[str, Dict[str, Any]] = {}

    def parse_rc(cell: str):
        if len(cell) == 4 and cell[0] == "r" and cell[2] == "c":
            return int(cell[1]), int(cell[3])
        return None

    for c in calls:
        qid = c["item_id"]
        gt = gt_by_query[qid]
        exp = gt["expected_cell"]
        pred = c["pred_cell"]
        if gt["is_blank_control"]:
            blank_tot += 1
            if pred == "none":
                blank_ok += 1
        else:
            real_tot += 1
            hit = pred == exp
            if hit:
                exact_hits += 1
            prc, erc = parse_rc(pred), parse_rc(exp)
            m1 = False
            if prc and erc and (abs(prc[0] - erc[0]) + abs(prc[1] - erc[1])) <= 1:
                manhattan1_hits += 1
                m1 = True
            pairs.setdefault(gt["pair_id"], {"target_class": gt["target_class"]})[gt["variant"]] = {
                "expected": exp, "pred": pred, "hit": hit, "manhattan1": m1, "rc": prc,
            }

    p3 = h_ok = v_ok = const_c = 0
    c_orig, c_hflip_inv = [], []
    r_orig, r_vflip_inv = [], []
    for pd in pairs.values():
        o, h, v = pd["orig"], pd["hflip"], pd["vflip"]
        if o["hit"] and h["hit"] and v["hit"]:
            p3 += 1
        if o["hit"] and h["hit"]:
            h_ok += 1
        if o["hit"] and v["hit"]:
            v_ok += 1
        if len({o["pred"], h["pred"], v["pred"]}) == 1:
            const_c += 1
        if o["rc"] and h["rc"]:
            c_orig.append(float(o["rc"][1]))
            c_hflip_inv.append(3.0 - float(h["rc"][1]))
        if o["rc"] and v["rc"]:
            r_orig.append(float(o["rc"][0]))
            r_vflip_inv.append(3.0 - float(v["rc"][0]))

    return {
        "total_calls": len(calls),
        "exact_cell_accuracy": round(exact_hits / max(1, real_tot), 4),
        "exact_cell_hits": f"{exact_hits}/{real_tot}",
        "manhattan1_accuracy": round(manhattan1_hits / max(1, real_tot), 4),
        "manhattan1_hits": f"{manhattan1_hits}/{real_tot}",
        "paired_3way_consistent": f"{p3}/{len(pairs)}",
        "paired_hflip_ok": f"{h_ok}/{len(pairs)}",
        "paired_vflip_ok": f"{v_ok}/{len(pairs)}",
        "constant_collapse_pairs": f"{const_c}/{len(pairs)}",
        "blank_control_none": f"{blank_ok}/{blank_tot}",
        "pearson_r_col_hflip": pearson_r(c_orig, c_hflip_inv),
        "pearson_r_row_vflip": pearson_r(r_orig, r_vflip_inv),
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
    R73_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R73_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # 1. GT-Free Reconstruction & Pre-GT Lock
    eval_in = json.loads((R73_CACHE / "corpus" / "r73_eval_inputs_only.json").read_text(encoding="utf-8"))
    assert eval_in.get("gt_included") is False
    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    s20_w_roi = next(b for b in r70_in["w_roi_6board"] if b["side_id"] == "s20_front")

    q3_calls = [json.loads(ln) for ln in (RAW_DIR / "r73_qwen3_crop7_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_calls = [json.loads(ln) for ln in (RAW_DIR / "r73_qwen2_crop7_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_crop_calls = [json.loads(ln) for ln in (RAW_DIR / "r73_ds_crop7_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_grid_calls = [json.loads(ln) for ln in (RAW_DIR / "r73_ds_l3_grid4x4_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    q3_by_id = {c["crop_id"]: c for c in q3_calls if c["suite"] == "qwen3_s20_proposals"}
    q2_by_id = {c["crop_id"]: c for c in q2_calls if c["suite"] == "qwen2_s20_proposals"}

    pred_records = []
    for arm_id, m_key, m_name, props, pred_map in (
        ("qwen3_r73_2stage_pure", "qwen3", "Qwen3-VL-2B-Instruct", eval_in["qwen3_s20_proposals"], q3_by_id),
        ("qwen2_r73_2stage_pure", "qwen2", "Qwen2-VL-2B-Instruct", eval_in["qwen2_s20_proposals"], q2_by_id),
    ):
        kept_raw: List[Dict[str, Any]] = []
        dropped_bg = 0
        parse_fail = 0
        changed_label = 0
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
                changed_label += 1
            kept_raw.append({
                "label": lbl, "bbox": p["bbox"], "score": p.get("score", 1.0),
                "orig_label": p["orig_label"], "crop_id": p["crop_id"],
            })
        post_nms = same_class_nms(kept_raw, iou_thresh=0.50)
        pred_records.append({
            "schema_version": "r73_pred_record_v1", "arm": arm_id, "sample_id": "s20_front",
            "board_id": "s20", "model_key": m_key, "model_name": m_name,
            "input_proposals": len(props), "dropped_background": dropped_bg,
            "parse_fail": parse_fail, "relabeled_count": changed_label,
            "post_nms_count": len(post_nms), "predictions": post_nms,
        })

    calls_out = R73_ARTIFACTS / "calls.jsonl"
    preds_out = R73_ARTIFACTS / "predictions.jsonl"
    all_calls = q3_calls + q2_calls + ds_crop_calls + ds_grid_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r73_pre_gt_lock_v1", "round": "phase1_round73",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R73_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # 2. Score Pure 2-Stage End-to-End Detection + Crop7 3-Model Matrix + DeepSeek 4x4 Grid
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
    e2e_summary: Dict[str, Any] = {}

    for pr in pred_records:
        arm_id = pr["arm"]
        norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
        sc = score_records_dual(
            [{
                "case_id": "s20_front", "query_kind": "six_class", "predictions_in_scope": norm_preds,
                "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0,
            }],
            gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True,
        )
        assert sc["dual_match_exact"] is True, f"Dual scorer mismatch on {arm_id}"
        m50 = sc["engine_b_cleanroom"]
        mc = cleanroom_match_case(gt_map["s20_front"]["boxes"], norm_preds, iou_thresh=0.50, img_w=s20_gt["image_w"], img_h=s20_gt["image_h"])
        render_overlay(
            Path(s20_w_roi["whole_roi_png"]), r70_in["s20_front_t768"]["roi_box"],
            gt_map["s20_front"]["boxes"], norm_preds,
            overlays_dir / f"s20_front_{arm_id}_overlay.png", f"s20_front | {arm_id}",
        )
        results_rows.append({
            "round": "phase1_round73", "arm": arm_id, "model_name": pr["model_name"], "scope": "s20_front",
            "gt_total": sc["gt_total"], "tp": m50["tp"], "fp": m50["fp"], "fn": m50["fn"],
            "precision": m50["precision"], "recall": m50["recall"], "f1": m50["f1"],
            "macro_f1_6cls": sc["macro_f1"], "iou75_tp": sc["iou75"]["tp"],
            "geom_1to1_tp": sc["geom_1to1_tp"], "dual_match_exact": sc["dual_match_exact"],
            "dropped_bg": pr["dropped_background"], "relabeled": pr["relabeled_count"],
        })
        for gr in mc["gt_rows"]:
            matches_rows.append({
                "round": "phase1_round73", "arm": arm_id, "sample_id": "s20_front", "record_type": "GT",
                "item_id": gr["id"], "label": gr["label"], "size_bucket": gr["size_bucket"],
                "match_status": gr["match_status"], "matched_iou": gr["matched_iou"],
            })
        for p_r in mc["pred_rows"]:
            matches_rows.append({
                "round": "phase1_round73", "arm": arm_id, "sample_id": "s20_front", "record_type": "PRED",
                "item_id": p_r["pred_index"], "label": p_r["label"], "size_bucket": "",
                "match_status": p_r["match_status"], "matched_iou": p_r["matched_iou"],
            })
        e2e_summary[arm_id] = {
            "model_name": pr["model_name"], "gt_total": sc["gt_total"], "micro_iou50": m50,
            "macro_f1": sc["macro_f1"], "iou75": sc["iou75"], "geom_1to1_tp": sc["geom_1to1_tp"],
            "per_class": sc["per_class"], "filter_stats": {
                "input_proposals": pr["input_proposals"], "dropped_background": pr["dropped_background"],
                "parse_fail": pr["parse_fail"], "relabeled": pr["relabeled_count"], "final_preds": pr["post_nms_count"],
            },
        }

    # Diagnostic 3-model Crop7 matrix
    sealed_diag = json.loads((R73_CACHE / "corpus" / "sealed_r73_diag_gt.json").read_text(encoding="utf-8"))["gt_by_crop"]
    crop7_diag = {
        "qwen3_crop7": eval_crop7_diag([c for c in q3_calls if c["suite"] == "s20_oracle_crop7_diag"], sealed_diag),
        "qwen2_crop7": eval_crop7_diag([c for c in q2_calls if c["suite"] == "s20_oracle_crop7_diag"], sealed_diag),
        "deepseek_crop7": eval_crop7_diag(ds_crop_calls, sealed_diag),
    }
    (R73_ARTIFACTS / "crop7_3model_diag_r73.json").write_text(json.dumps({"schema_version": "r73_crop7_diag_v1", "models": crop7_diag}, indent=2), encoding="utf-8")

    # DeepSeek 4x4 grid eval
    sealed_grid = json.loads((R73_CACHE / "corpus" / "sealed_ds_l3_grid4x4_gt.json").read_text(encoding="utf-8"))["gt_by_query"]
    grid_eval = eval_grid4x4(ds_grid_calls, sealed_grid)
    (R73_ARTIFACTS / "ds_l3_grid4x4_eval.json").write_text(json.dumps(grid_eval, indent=2), encoding="utf-8")

    costs_rows = []
    for arm_n, tr_f, inf_f in (
        ("qwen3_crop7", "r73_qwen3_crop7_train_meta.json", "r73_qwen3_crop7_infer_meta.json"),
        ("qwen2_crop7", "r73_qwen2_crop7_train_meta.json", "r73_qwen2_crop7_infer_meta.json"),
        ("ds_crop7", "r73_ds_crop7_train_meta.json", "r73_ds_crop7_infer_meta.json"),
        ("ds_l3_grid4x4", "r73_ds_l3_grid4x4_train_meta.json", "r73_ds_l3_grid4x4_infer_meta.json"),
    ):
        tm = json.loads((RAW_DIR / tr_f).read_text(encoding="utf-8"))
        im = json.loads((RAW_DIR / inf_f).read_text(encoding="utf-8"))
        costs_rows.append({
            "round": "phase1_round73", "arm": arm_n, "train_wall_s": tm["train_wall_s"],
            "train_peak_vram_mib": tm["peak_vram_mib"], "loss_first": tm["loss_first3"][0]["loss"],
            "loss_last": tm["loss_last3"][-1]["loss"], "infer_calls": im["calls"],
            "infer_gpu_s": im["total_infer_s"], "infer_peak_vram_mib": im["peak_vram_mib"],
        })

    _write_csv(R73_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R73_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R73_ARTIFACTS / "matches.csv", matches_rows)

    r73_sum = {
        "schema_version": "r73_summary_v1", "round": "phase1_round73", "all_dual_scorers_exact": True,
        "end_to_end_2stage_pure": e2e_summary, "crop7_3model_diag": crop7_diag,
        "deepseek_l3_grid4x4": grid_eval, "costs": costs_rows,
    }
    (R73_ARTIFACTS / "r73_summary.json").write_text(json.dumps(r73_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Handoff markdown
    lines = [
        "# Phase 1 Round 73 — Pure-VLM 2-Stage Self-Reclassification & DeepSeek 4x4 Grid Handoff",
        "",
        "## 1. Pure Single-Model End-to-End Detection on Unseen `s20_front` (111 GT)",
        "",
        "| Model | Config | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        "| `Qwen2-VL-2B` | R71 1-Stage Native SFT | 10 | 136 | 101 | 0.0685 | 0.0901 | 0.0778 | 0.0525 | 0/3, 0/9, 0/2 |",
    ]
    for arm_id, prev_line in (
        ("qwen2_r73_2stage_pure", None),
        ("qwen3_r73_2stage_pure", "| `Qwen3-VL-2B` | R72 1-Stage Table B 240 | 31 | 88 | 80 | 0.2605 | 0.2793 | 0.2696 | 0.1778 | 0/3, 0/9, 0/2 |"),
    ):
        if prev_line:
            lines.append(prev_line)
        e = e2e_summary[arm_id]
        m = e["micro_iou50"]
        w_str = ", ".join(f"{c}:{e['per_class'][c]['tp']}/{e['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(
            f"| `{e['model_name']}` | **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{e['macro_f1']:.4f}** | **{w_str}** |"
        )

    lines.extend([
        "",
        "## 2. Diagnostic 7-Way Zoomed-Crop Classification (`s20_front` 111 GT + 30 Hard-Neg = 141 crops)",
        "",
        "| Model Arm | 7-Way Acc | 6-Cls Macro-F1 | BG Spec | Cap Rec | Res Rec | Ind Rec | Dio Rec | Tra Rec | IC Rec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ak in ("qwen2_crop7", "deepseek_crop7", "qwen3_crop7"):
        d = crop7_diag[ak]
        pc = d["per_class"]
        lines.append(
            f"| `{ak}` | **{d['accuracy_7way']:.2%}** ({d['hits_7way']}) | **{d['component_macro_f1_6cls']:.4f}** | {d['background_specificity']:.2%} | "
            + " | ".join(f"{pc[c]['recall']:.2%}" for c in ("capacitor", "resistor", "inductor", "diode", "transistor", "ic")) + " |"
        )

    lines.extend([
        "",
        "## 3. DeepSeek Warm-Started `4×4` Center-Grid Spatial Probe (`ds_l3_grid4x4`, 28 unseen queries)",
        f"- **Exact Cell Acc**: `{grid_eval['exact_cell_accuracy']:.2%}` (`{grid_eval['exact_cell_hits']}`) | **Manhattan <=1 Acc**: `{grid_eval['manhattan1_accuracy']:.2%}` (`{grid_eval['manhattan1_hits']}`)",
        f"- **3-Way H/V Flip Consistency**: `{grid_eval['paired_3way_consistent']}` (hflip=`{grid_eval['paired_hflip_ok']}`, vflip=`{grid_eval['paired_vflip_ok']}`, const-collapse=`{grid_eval['constant_collapse_pairs']}`, blank=`{grid_eval['blank_control_none']}`)",
        f"- **Flip Coordinate Correlation**: `r_col(hflip)`=`{grid_eval['pearson_r_col_hflip']}`, `r_row(vflip)`=`{grid_eval['pearson_r_row_vflip']}`.",
        "",
    ])
    (R73_ARTIFACTS / "handoff.md").write_text("\n".join(lines), encoding="utf-8")

    q3e = e2e_summary["qwen3_r73_2stage_pure"]
    q2e = e2e_summary["qwen2_r73_2stage_pure"]
    print(
        f"LOCK_AND_SCORE_R73_OK q3_2stage_f1={q3e['micro_iou50']['f1']:.4f} (macro={q3e['macro_f1']:.4f}) "
        f"q2_2stage_f1={q2e['micro_iou50']['f1']:.4f} (macro={q2e['macro_f1']:.4f}) "
        f"ds_crop7={crop7_diag['deepseek_crop7']['accuracy_7way']:.2%} "
        f"ds_grid4x4={grid_eval['exact_cell_hits']} (m1={grid_eval['manhattan1_hits']})"
    )


if __name__ == "__main__":
    main()
