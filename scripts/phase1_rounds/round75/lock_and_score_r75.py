"""Pre-GT lock, dual-scorer R75 evaluation, overlays, CSVs, and handoff for all 4 end-to-end arms on unseen s20_front."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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
R74_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round74-20261213")
R75_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213")
R75_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round75-20261213")
RAW_DIR = R75_CACHE / "raw"
CORPUS_DIR = R75_CACHE / "corpus"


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
    draw.rectangle([4, 4, min(dw - 4, 920), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def apply_stage2_filter(
    proposals: List[Dict[str, Any]],
    s2_calls: List[Dict[str, Any]],
) -> Dict[str, Any]:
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


def main() -> None:
    R75_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R75_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    s20_w_roi = next(b for b in r70_in["w_roi_6board"] if b["side_id"] == "s20_front")

    # Read GT-free Stage-1 proposals + Stage-2 inputs + raw calls BEFORE opening any GT
    ds_s1_props = json.loads((RAW_DIR / "r75_ds_sub384_s1_proposals.json").read_text(encoding="utf-8"))
    q3_s1_props = json.loads((RAW_DIR / "r75_qwen3_s1_600_proposals.json").read_text(encoding="utf-8"))

    ds_s2_in = json.loads((CORPUS_DIR / "r75_ds_stage2_inputs_only.json").read_text(encoding="utf-8"))
    q3_s2_in = json.loads((CORPUS_DIR / "r75_q3_stage2_inputs_only.json").read_text(encoding="utf-8"))
    assert ds_s2_in.get("gt_included") is False and q3_s2_in.get("gt_included") is False

    ds_s1_calls = [json.loads(ln) for ln in (RAW_DIR / "r75_ds_sub384_s1_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r75_ds_sub384_s2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q3_s1_calls = [json.loads(ln) for ln in (RAW_DIR / "r75_qwen3_s1_600_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q3_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r75_qwen3_s1_600_s2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    ds_2stage = apply_stage2_filter(ds_s2_in["proposals"], ds_s2_calls)
    q3_2stage = apply_stage2_filter(q3_s2_in["proposals"], q3_s2_calls)

    pred_records = [
        {
            "schema_version": "r75_pred_record_v1",
            "arm": "deepseek_r75_sub384_s1",
            "sample_id": "s20_front",
            "board_id": "s20",
            "model_key": "deepseek",
            "model_name": "DeepSeek-VL-1.3B-Chat",
            "input_proposals": ds_s1_props["counts"]["raw_global"],
            "dropped_background": 0,
            "parse_fail": 0,
            "relabeled": 0,
            "post_nms_count": len(ds_s1_props["post_nms_boxes"]),
            "predictions": ds_s1_props["post_nms_boxes"],
        },
        {
            "schema_version": "r75_pred_record_v1",
            "arm": "deepseek_r75_sub384_2stage_pure",
            "sample_id": "s20_front",
            "board_id": "s20",
            "model_key": "deepseek",
            "model_name": "DeepSeek-VL-1.3B-Chat",
            "input_proposals": ds_2stage["input_proposals"],
            "dropped_background": ds_2stage["dropped_background"],
            "parse_fail": ds_2stage["parse_fail"],
            "relabeled": ds_2stage["relabeled"],
            "post_nms_count": len(ds_2stage["post_nms"]),
            "predictions": ds_2stage["post_nms"],
        },
        {
            "schema_version": "r75_pred_record_v1",
            "arm": "qwen3_r75_s1_600",
            "sample_id": "s20_front",
            "board_id": "s20",
            "model_key": "qwen3",
            "model_name": "Qwen3-VL-2B-Instruct",
            "input_proposals": q3_s1_props["counts"]["raw_global"],
            "dropped_background": 0,
            "parse_fail": 0,
            "relabeled": 0,
            "post_nms_count": len(q3_s1_props["post_nms_boxes"]),
            "predictions": q3_s1_props["post_nms_boxes"],
        },
        {
            "schema_version": "r75_pred_record_v1",
            "arm": "qwen3_r75_s1_600_2stage_pure",
            "sample_id": "s20_front",
            "board_id": "s20",
            "model_key": "qwen3",
            "model_name": "Qwen3-VL-2B-Instruct",
            "input_proposals": q3_2stage["input_proposals"],
            "dropped_background": q3_2stage["dropped_background"],
            "parse_fail": q3_2stage["parse_fail"],
            "relabeled": q3_2stage["relabeled"],
            "post_nms_count": len(q3_2stage["post_nms"]),
            "predictions": q3_2stage["post_nms"],
        },
    ]

    calls_out = R75_ARTIFACTS / "calls.jsonl"
    preds_out = R75_ARTIFACTS / "predictions.jsonl"
    all_calls = ds_s1_calls + ds_s2_calls + q3_s1_calls + q3_s2_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r75_pre_gt_lock_v1",
        "round": "phase1_round75",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R75_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed s20_front GT strictly AFTER pre-GT lock verification
    sealed_r70_gt = json.loads((R70_CACHE / "sealed_gt" / "r70_gt_sealed.json").read_text(encoding="utf-8"))
    assert_not_sealed_board("s20")
    s20_gt = sealed_r70_gt["s20_front_gt"]
    gt_map = {
        "s20_front": {
            "width": s20_gt["image_w"],
            "height": s20_gt["image_h"],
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
            [
                {
                    "case_id": "s20_front",
                    "query_kind": "six_class",
                    "predictions_in_scope": norm_preds,
                    "unauthorized_boxes": [],
                    "truncated": False,
                    "duplicate_count": 0,
                }
            ],
            gt_map,
            query_kind="six_class",
            iou_thresh=0.50,
            enforce_img_bounds=True,
        )
        assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {arm_id}"
        m50 = sc["engine_b_cleanroom"]
        mc = cleanroom_match_case(
            gt_map["s20_front"]["boxes"],
            norm_preds,
            iou_thresh=0.50,
            img_w=s20_gt["image_w"],
            img_h=s20_gt["image_h"],
        )
        render_overlay(
            Path(s20_w_roi["whole_roi_png"]),
            r70_in["s20_front_t768"]["roi_box"],
            gt_map["s20_front"]["boxes"],
            norm_preds,
            overlays_dir / f"s20_front_{arm_id}_overlay.png",
            f"s20_front | {arm_id}",
        )
        results_rows.append(
            {
                "round": "phase1_round75",
                "arm": arm_id,
                "model_name": pr["model_name"],
                "scope": "s20_front",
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
                "dropped_bg": pr["dropped_background"],
                "relabeled": pr["relabeled"],
                "final_preds": pr["post_nms_count"],
            }
        )
        for gr in mc["gt_rows"]:
            matches_rows.append(
                {
                    "round": "phase1_round75",
                    "arm": arm_id,
                    "sample_id": "s20_front",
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
                    "round": "phase1_round75",
                    "arm": arm_id,
                    "sample_id": "s20_front",
                    "record_type": "PRED",
                    "item_id": p_r["pred_index"],
                    "label": p_r["label"],
                    "size_bucket": "",
                    "match_status": p_r["match_status"],
                    "matched_iou": p_r["matched_iou"],
                }
            )
        e2e_summary[arm_id] = {
            "model_name": pr["model_name"],
            "gt_total": sc["gt_total"],
            "micro_iou50": m50,
            "macro_f1": sc["macro_f1"],
            "iou75": sc["iou75"],
            "geom_1to1_tp": sc["geom_1to1_tp"],
            "size_buckets": sc["size_buckets"],
            "per_class": sc["per_class"],
            "filter_stats": {
                "input_proposals": pr["input_proposals"],
                "dropped_background": pr["dropped_background"],
                "parse_fail": pr["parse_fail"],
                "relabeled": pr["relabeled"],
                "final_preds": pr["post_nms_count"],
            },
        }

    # Collect compute/cost table
    costs_rows: List[Dict[str, Any]] = []
    for arm_n, tr_f, inf_f in (
        ("deepseek_r75_sub384_s1", "r75_ds_sub384_s1_train_meta.json", "r75_ds_sub384_s1_infer_meta.json"),
        ("deepseek_r75_sub384_s2", None, "r75_ds_sub384_s2_infer_meta.json"),
        ("qwen3_r75_s1_600", "r75_qwen3_s1_600_train_meta.json", "r75_qwen3_s1_600_infer_meta.json"),
        ("qwen3_r75_s1_600_s2", None, "r75_qwen3_s1_600_s2_infer_meta.json"),
    ):
        tm = json.loads((RAW_DIR / tr_f).read_text(encoding="utf-8")) if tr_f else None
        im = json.loads((RAW_DIR / inf_f).read_text(encoding="utf-8"))
        costs_rows.append(
            {
                "round": "phase1_round75",
                "arm": arm_n,
                "train_wall_s": tm["train_wall_s"] if tm else 0.0,
                "train_peak_vram_mib": tm["peak_vram_mib"] if tm else 0.0,
                "loss_first": tm["loss_first3"][0]["loss"] if tm else "",
                "loss_last": tm["loss_last3"][-1]["loss"] if tm else "",
                "infer_calls": im["calls"],
                "infer_gpu_s": im["total_infer_s"],
                "infer_peak_vram_mib": im["peak_vram_mib"],
            }
        )

    _write_csv(R75_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R75_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R75_ARTIFACTS / "matches.csv", matches_rows)

    r74_sum = json.loads((R74_ARTIFACTS / "r74_summary.json").read_text(encoding="utf-8"))
    r75_sum = {
        "schema_version": "r75_summary_v1",
        "round": "phase1_round75",
        "all_dual_scorers_exact": True,
        "end_to_end": e2e_summary,
        "r74_baseline": r74_sum["end_to_end_2stage_pure"],
        "costs": costs_rows,
    }
    (R75_ARTIFACTS / "r75_summary.json").write_text(json.dumps(r75_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise Handoff
    lines = [
        "# Phase 1 Round 75 — DeepSeek sub384 + Qwen3 600-Tile S1 Handoff",
        "",
        "## End-to-End Detection on Unseen `s20_front` (111 GT)",
        "",
        "| Model | Arm | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Geom TP | Weak TP (`ind/dio/tra`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        "| `Qwen3-VL-2B` | R74 `2stage_pure` (240t S1) | 41 | 69 | 70 | 0.3727 | 0.3694 | 0.3710 | 0.3077 | — | ind:2/3, dio:2/9, tra:0/2 |",
        "| `Qwen2-VL-2B` | R74 `2stage_pure` (240t S1) | 22 | 80 | 89 | 0.2157 | 0.1982 | 0.2066 | 0.2610 | — | ind:1/3, dio:1/9, tra:1/2 |",
    ]
    for arm_id in ("deepseek_r75_sub384_s1", "deepseek_r75_sub384_2stage_pure", "qwen3_r75_s1_600", "qwen3_r75_s1_600_2stage_pure"):
        e = e2e_summary[arm_id]
        m = e["micro_iou50"]
        w_str = ", ".join(f"{c[:3]}:{e['per_class'][c]['tp']}/{e['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(
            f"| `{e['model_name']}` | **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{e['macro_f1']:.4f}** | "
            f"{e['geom_1to1_tp']}/111 | {w_str} |"
        )
    (R75_ARTIFACTS / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in results_rows:
        print(
            f"RESULT {r['arm']}: TP={r['tp']}/111 FP={r['fp']} FN={r['fn']} "
            f"F1={r['f1']:.4f} MacroF1={r['macro_f1_6cls']:.4f} GeomTP={r['geom_1to1_tp']}"
        )
    print("LOCK_AND_SCORE_R75_OK")


if __name__ == "__main__":
    main()
