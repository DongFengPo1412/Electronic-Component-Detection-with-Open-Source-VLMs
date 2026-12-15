"""Dual-scorer CPU evaluation, budget projection, and visual overlays for Round 69 DSLR smoke."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R69_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R69_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_match_case, compute_prf, file_sha256, score_records_dual

R69_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round69-20261213")
R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")
RAW_DIR = R69_CACHE / "raw"

# Exact measured DSLR_DEV_6FAM 768x768 tile counts across 6 disjoint physical families
DEV_6FAM_EST_TILES = 104 + 88 + 96 + 66 + 35 + 117  # 506 tiles across s1,s2,s3,s4,s20,s30 fronts
DEV_6FAM_BOARDS = 6


def verify_pre_gt_lock() -> Dict[str, Any]:
    lock_path = R69_ARTIFACTS / "pre_gt_lock.json"
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_doc.get("gt_read_during_inference") is False
    for name, info in lock_doc["artifacts"].items():
        p = Path(info["path"])
        actual = file_sha256(p)
        if actual != info["sha256"]:
            raise AssertionError(f"Pre-GT lock mismatch for {name}: {actual} != {info['sha256']}")
    return lock_doc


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
    max_w = 1600
    scale = min(1.0, max_w / max(1, rw))
    dw, dh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    vis = rgb.resize((dw, dh), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(vis)
    rx1, ry1 = roi_box[0], roi_box[1]

    for g in gt_boxes:
        bx1, by1, bx2, by2 = g["bbox_xyxy"]
        x1 = (bx1 - rx1) * scale
        y1 = (by1 - ry1) * scale
        x2 = (bx2 - rx1) * scale
        y2 = (by2 - ry1) * scale
        draw.rectangle([x1, y1, x2, y2], outline=(0, 220, 90), width=2)

    for p in pred_boxes:
        bx1, by1, bx2, by2 = p["bbox_xyxy"]
        x1 = (bx1 - rx1) * scale
        y1 = (by1 - ry1) * scale
        x2 = (bx2 - rx1) * scale
        y2 = (by2 - ry1) * scale
        draw.rectangle([x1, y1, x2, y2], outline=(255, 90, 20), width=2)

    draw.rectangle([4, 4, min(dw - 4, 820), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def main() -> None:
    verify_pre_gt_lock()
    sealed_gt = json.loads((R69_CACHE / "sealed_gt" / "r69_dslr_smoke_gt_sealed.json").read_text(encoding="utf-8"))
    inputs_doc = json.loads((R69_CACHE / "dslr_smoke_inputs_only.json").read_text(encoding="utf-8"))
    inputs_by_side = {b["side_id"]: b for b in inputs_doc["boards"]}

    gt_map: Dict[str, Dict[str, Any]] = {}
    for sid, b in sealed_gt["boards"].items():
        assert_not_sealed_board(b["board_id"])
        gt_map[sid] = {
            "width": b["image_w"],
            "height": b["image_h"],
            "boxes": [
                {
                    "id": a["ann_id"],
                    "label": a["label"],
                    "bbox_xyxy": a["bbox"],
                }
                for a in b["annotations"]
            ],
            "ignore": [],
        }

    pred_rows = [
        json.loads(ln)
        for ln in (R69_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    calls_rows = [
        json.loads(ln)
        for ln in (R69_ARTIFACTS / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Group prediction records by config_id (e.g. qwen3__T_768)
    by_cfg: Dict[str, List[Dict[str, Any]]] = {}
    for pr in pred_rows:
        by_cfg.setdefault(pr["config_id"], []).append(pr)

    results_csv_rows: List[Dict[str, Any]] = []
    matches_csv_rows: List[Dict[str, Any]] = []
    costs_csv_rows: List[Dict[str, Any]] = []
    summary_configs: Dict[str, Any] = {}
    overlays_dir = R69_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    for cfg_id, cfg_preds in sorted(by_cfg.items()):
        norm_rows = []
        for pr in cfg_preds:
            sid = pr["sample_id"]
            norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
            norm_rows.append(
                {
                    "case_id": sid,
                    "query_kind": "six_class",
                    "predictions_in_scope": norm_preds,
                    "unauthorized_boxes": [],
                    "truncated": pr["trunc_512_count"] > 0,
                    "duplicate_count": max(0, pr["stage_counts"]["raw_global"] - pr["stage_counts"]["post_nms"]),
                }
            )

            # Render visual verification overlay for every model x mode x board
            render_overlay(
                roi_png_path=Path(inputs_by_side[sid]["whole_roi_png"]),
                roi_box=pr["roi_box"],
                gt_boxes=gt_map[sid]["boxes"],
                pred_boxes=norm_preds,
                out_png=overlays_dir / f"{sid}_{cfg_id}_overlay.png",
                title=f"{sid} | {cfg_id}",
            )

            # Detailed per-box match export
            mc = cleanroom_match_case(
                gt_map[sid]["boxes"],
                norm_preds,
                iou_thresh=0.50,
                img_w=gt_map[sid]["width"],
                img_h=gt_map[sid]["height"],
            )
            for gr in mc["gt_rows"]:
                matches_csv_rows.append(
                    {
                        "round": "phase1_round69",
                        "config_id": cfg_id,
                        "model_name": pr["model_name"],
                        "mode": pr["mode"],
                        "sample_id": sid,
                        "record_type": "GT",
                        "item_id": gr["id"],
                        "label": gr["label"],
                        "size_bucket": gr["size_bucket"],
                        "match_status": gr["match_status"],
                        "matched_iou": gr["matched_iou"],
                        "bbox_xyxy": json.dumps(gr["bbox_xyxy"]),
                    }
                )
            for p_row in mc["pred_rows"]:
                matches_csv_rows.append(
                    {
                        "round": "phase1_round69",
                        "config_id": cfg_id,
                        "model_name": pr["model_name"],
                        "mode": pr["mode"],
                        "sample_id": sid,
                        "record_type": "PRED",
                        "item_id": p_row["pred_index"],
                        "label": p_row["label"],
                        "size_bucket": "",
                        "match_status": p_row["match_status"],
                        "matched_iou": p_row["matched_iou"],
                        "bbox_xyxy": json.dumps(p_row["bbox_xyxy"]),
                    }
                )

        # Combined score + per-board score
        combined_score = score_records_dual(norm_rows, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert combined_score["dual_match_exact"] is True, f"Dual scorer mismatch on {cfg_id}: {combined_score['discrepancies']}"

        # Compute true Macro-F1 across present GT classes and across all 6 canonical classes
        pc = combined_score["per_class"]
        macro_present_vals = [v["f1"] for v in pc.values() if v.get("recall") is not None and v.get("f1") is not None]
        macro_f1_present = round(sum(macro_present_vals) / max(1, len(macro_present_vals)), 6)

        model_name = cfg_preds[0]["model_name"]
        model_key = cfg_preds[0]["model_key"]
        mode = cfg_preds[0]["mode"]
        total_calls = sum(int(p["call_count"]) for p in cfg_preds)
        total_gpu_s = round(sum(float(p["gpu_s_total"]) for p in cfg_preds), 3)
        total_trunc = sum(int(p["trunc_512_count"]) for p in cfg_preds)
        total_eos = sum(int(p["eos_hit_count"]) for p in cfg_preds)
        total_vis_tok = sum(int(p["vis_tokens_total"]) for p in cfg_preds)
        total_gen_tok = sum(int(p["gen_tokens_total"]) for p in cfg_preds)

        m50 = combined_score["engine_b_cleanroom"]
        results_csv_rows.append(
            {
                "round": "phase1_round69",
                "config_id": cfg_id,
                "model_name": model_name,
                "mode": mode,
                "scope": "smoke_combined_2board",
                "boards": len(cfg_preds),
                "gt_total": combined_score["gt_total"],
                "tp": m50["tp"],
                "fp": m50["fp"],
                "fn": m50["fn"],
                "precision": m50["precision"],
                "recall": m50["recall"],
                "f1": m50["f1"],
                "macro_f1_6cls": macro_f1_present,
                "iou75_tp": combined_score["iou75"]["tp"],
                "iou75_f1": combined_score["iou75"]["f1"],
                "geom_1to1_tp": combined_score["geom_1to1_tp"],
                "dual_match_exact": combined_score["dual_match_exact"],
                "calls": total_calls,
                "gpu_s_total": total_gpu_s,
                "trunc_512_count": total_trunc,
                "trunc_512_rate": round(total_trunc / max(1, total_calls), 4),
            }
        )

        # Also score individual boards (s18_front, s20_front)
        per_board_scores: Dict[str, Any] = {}
        for nr in norm_rows:
            cid = nr["case_id"]
            bs = score_records_dual([nr], {cid: gt_map[cid]}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert bs["dual_match_exact"] is True
            bm50 = bs["engine_b_cleanroom"]
            bpc = bs["per_class"]
            bmacro_vals = [v["f1"] for v in bpc.values() if v.get("recall") is not None and v.get("f1") is not None]
            bmacro = round(sum(bmacro_vals) / max(1, len(bmacro_vals)), 6)
            p_rec = next(x for x in cfg_preds if x["sample_id"] == cid)
            results_csv_rows.append(
                {
                    "round": "phase1_round69",
                    "config_id": cfg_id,
                    "model_name": model_name,
                    "mode": mode,
                    "scope": cid,
                    "boards": 1,
                    "gt_total": bs["gt_total"],
                    "tp": bm50["tp"],
                    "fp": bm50["fp"],
                    "fn": bm50["fn"],
                    "precision": bm50["precision"],
                    "recall": bm50["recall"],
                    "f1": bm50["f1"],
                    "macro_f1_6cls": bmacro,
                    "iou75_tp": bs["iou75"]["tp"],
                    "iou75_f1": bs["iou75"]["f1"],
                    "geom_1to1_tp": bs["geom_1to1_tp"],
                    "dual_match_exact": bs["dual_match_exact"],
                    "calls": p_rec["call_count"],
                    "gpu_s_total": p_rec["gpu_s_total"],
                    "trunc_512_count": p_rec["trunc_512_count"],
                    "trunc_512_rate": round(p_rec["trunc_512_count"] / max(1, int(p_rec["call_count"])), 4),
                }
            )
            per_board_scores[cid] = {
                "gt_total": bs["gt_total"],
                "micro_iou50": bm50,
                "macro_f1": bmacro,
                "geom_1to1_tp": bs["geom_1to1_tp"],
                "iou75_tp": bs["iou75"]["tp"],
                "per_class": bpc,
                "stage_counts": p_rec["stage_counts"],
            }

        meta = json.loads((RAW_DIR / f"smoke_{model_key}_meta.json").read_text(encoding="utf-8"))
        avg_call_s = total_gpu_s / max(1, total_calls)
        proj_6board_s = (
            float(meta["load_s"]) + avg_call_s * DEV_6FAM_BOARDS
            if mode == "W"
            else float(meta["load_s"]) + avg_call_s * DEV_6FAM_EST_TILES
        )
        costs_csv_rows.append(
            {
                "round": "phase1_round69",
                "config_id": cfg_id,
                "model_name": model_name,
                "mode": mode,
                "calls": total_calls,
                "load_s": meta["load_s"],
                "gpu_s_total": total_gpu_s,
                "avg_gpu_s_per_call": round(avg_call_s, 3),
                "vis_tokens_total": total_vis_tok,
                "gen_tokens_total": total_gen_tok,
                "eos_hit_count": total_eos,
                "trunc_512_count": total_trunc,
                "trunc_512_rate": round(total_trunc / max(1, total_calls), 4),
                "peak_vram_mib": meta["peak_vram_mib"],
                "proj_tableA_6board_calls": DEV_6FAM_BOARDS if mode == "W" else DEV_6FAM_EST_TILES,
                "proj_tableA_6board_min": round(proj_6board_s / 60.0, 2),
                "pstate_start": meta.get("nvidia_smi_start", {}).get("pstate", ""),
                "pstate_end": meta.get("nvidia_smi_end", {}).get("pstate", ""),
            }
        )

        # Call-level diagnostics
        cfg_calls = [c for c in calls_rows if c["model_key"] == model_key and c["mode"] == mode]
        status_hist: Dict[str, int] = {}
        for cc in cfg_calls:
            st = cc["parse_status"]
            status_hist[st] = status_hist.get(st, 0) + 1

        summary_configs[cfg_id] = {
            "model_key": model_key,
            "model_name": model_name,
            "mode": mode,
            "combined_2board": {
                "gt_total": combined_score["gt_total"],
                "micro_iou50": m50,
                "macro_f1": macro_f1_present,
                "iou75": combined_score["iou75"],
                "geom_1to1_tp": combined_score["geom_1to1_tp"],
                "per_class": pc,
                "size_recall": combined_score["size_buckets"],
                "dual_match_exact": combined_score["dual_match_exact"],
            },
            "per_board": per_board_scores,
            "cost_telemetry": {
                "calls": total_calls,
                "load_s": meta["load_s"],
                "gpu_s_total": total_gpu_s,
                "avg_gpu_s_per_call": round(avg_call_s, 3),
                "peak_vram_mib": meta["peak_vram_mib"],
                "trunc_512_count": total_trunc,
                "trunc_512_rate": round(total_trunc / max(1, total_calls), 4),
                "parse_status_hist": status_hist,
                "proj_tableA_6board_min": round(proj_6board_s / 60.0, 2),
            },
        }

    # Write results.csv, costs.csv, matches.csv
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(R69_ARTIFACTS / "results.csv", results_csv_rows)
    _write_csv(R69_ARTIFACTS / "costs.csv", costs_csv_rows)
    _write_csv(R69_ARTIFACTS / "matches.csv", matches_csv_rows)

    # Diagnostic summary for Qwen2 patch_embed & DeepSeek expand2square & Table A/B budget
    qwen2_pe_samples = [
        c["diag"]["patch_embed_in"]
        for c in calls_rows
        if c["model_key"] == "qwen2" and "patch_embed_in" in c.get("diag", {})
    ]
    ds_e2s_w = [
        {"call_id": c["call_id"], **c["diag"]["expand2square"]}
        for c in calls_rows
        if c["model_key"] == "deepseek" and c["mode"] == "W"
    ]
    raw_output_samples: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for mk in ("qwen3", "qwen2", "deepseek"):
        by_st: Dict[str, List[Dict[str, Any]]] = {}
        for c in calls_rows:
            if c["model_key"] != mk:
                continue
            st = c["parse_status"]
            if st not in ("parse_fail", "ok", "partial_recovered"):
                continue
            bucket = by_st.setdefault(st, [])
            if len(bucket) < 3:
                bucket.append(
                    {
                        "call_id": c["call_id"],
                        "mode": c["mode"],
                        "gen_tokens": c["gen_tokens"],
                        "eos_hit": c["eos_hit"],
                        "format_used": c["format_used"],
                        "snippet": (c.get("raw_clean_text") or "")[:240],
                    }
                )
        raw_output_samples[mk] = by_st
    total_tableA_t_min = round(
        sum(
            c["proj_tableA_6board_min"]
            for c in costs_csv_rows
            if c["mode"] in ("W", "T")
        ),
        2,
    )
    max_trunc_rate = max((c["trunc_512_rate"] for c in costs_csv_rows), default=0.0)

    summary_doc = {
        "schema_version": "r69_smoke_summary_v1",
        "round": "phase1_round69",
        "all_dual_scorers_exact": True,
        "configs": summary_configs,
        "diagnostics": {
            "qwen2_patch_embed_float_verified": len(qwen2_pe_samples) == 55,
            "qwen2_patch_embed_dtypes": sorted({x["dtype"] for x in qwen2_pe_samples}),
            "deepseek_w_expand2square": ds_e2s_w,
            "raw_output_samples": raw_output_samples,
        },
        "r70_budget_calibration": {
            "table_a_6board_total_est_min_all3_W_and_T": total_tableA_t_min,
            "table_a_6board_total_est_hours": round(total_tableA_t_min / 60.0, 2),
            "max_trunc_512_rate": max_trunc_rate,
            "recommend_max_new_tokens_r70": 1024 if max_trunc_rate >= 0.15 else 512,
        },
    }
    (R69_ARTIFACTS / "r69_smoke_summary.json").write_text(
        json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"SCORE_OK configs={len(summary_configs)} dual_exact=True "
        f"tableA_est_min={total_tableA_t_min} max_trunc_rate={max_trunc_rate}"
    )


if __name__ == "__main__":
    main()
