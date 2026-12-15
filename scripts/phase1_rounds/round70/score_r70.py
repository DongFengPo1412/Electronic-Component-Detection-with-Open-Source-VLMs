"""Dual-scorer evaluation, DeepSeek L1/L2 boundary analysis, and T_768 calibration for Round 70."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_match_case, file_sha256, score_records_dual
from dslr_lib_r70 import TileSpec, tile_owns_center

R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")
R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
RAW_DIR = R70_CACHE / "raw"

DEV_6FAM_EST_TILES = 506
DEV_6FAM_BOARDS = 6


def verify_pre_gt_lock() -> Dict[str, Any]:
    lock_doc = json.loads((R70_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    assert lock_doc.get("gt_read_during_inference") is False
    for name, info in lock_doc["artifacts"].items():
        actual = file_sha256(Path(info["path"]))
        if actual != info["sha256"]:
            raise AssertionError(f"Pre-GT lock mismatch for {name}: {actual} != {info['sha256']}")
    return lock_doc


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    verify_pre_gt_lock()
    sealed_gt = json.loads((R70_CACHE / "sealed_gt" / "r70_gt_sealed.json").read_text(encoding="utf-8"))
    inputs_doc = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    pred_rows = [json.loads(ln) for ln in (R70_ARTIFACTS / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    calls_rows = [json.loads(ln) for ln in (R70_ARTIFACTS / "calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    r69_summary = json.loads((R69_ARTIFACTS / "r69_smoke_summary.json").read_text(encoding="utf-8"))

    # Build GT maps
    gt_map_6board: Dict[str, Dict[str, Any]] = {}
    for sid, b in sealed_gt["w_roi_6board"].items():
        assert_not_sealed_board(b["board_id"])
        gt_map_6board[sid] = {
            "width": b["image_w"],
            "height": b["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
            "ignore": [],
        }

    # Build dense10 subset GT map (boxes owned by the 10 dense tiles of s20_front)
    s20_info = inputs_doc["s20_front_t768"]
    dense10_set = set(s20_info["dense10_tile_indices"])
    dense10_specs = [
        TileSpec(
            tile_index=int(t["tile_index"]), row=int(t["row"]), col=int(t["col"]),
            roi_x1=int(t["roi_x1"]), roi_y1=int(t["roi_y1"]), roi_x2=int(t["roi_x2"]), roi_y2=int(t["roi_y2"]),
            valid_w=int(t["valid_w"]), valid_h=int(t["valid_h"]), tile_size=int(t["tile_size"]),
            own_gx1=float(t["own_gx1"]), own_gy1=float(t["own_gy1"]), own_gx2=float(t["own_gx2"]), own_gy2=float(t["own_gy2"]),
            is_last_col=bool(t["is_last_col"]), is_last_row=bool(t["is_last_row"]),
        )
        for t in s20_info["tiles"] if int(t["tile_index"]) in dense10_set
    ]
    dense10_gt_boxes = []
    for g in gt_map_6board["s20_front"]["boxes"]:
        x1, y1, x2, y2 = g["bbox_xyxy"]
        cgx, cgy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if any(tile_owns_center(ts, cgx, cgy) for ts in dense10_specs):
            dense10_gt_boxes.append(g)
    gt_map_all = {
        **gt_map_6board,
        "s20_front_dense10": {
            "width": gt_map_6board["s20_front"]["width"],
            "height": gt_map_6board["s20_front"]["height"],
            "boxes": dense10_gt_boxes,
            "ignore": [],
        },
    }

    results_csv_rows: List[Dict[str, Any]] = []
    matches_csv_rows: List[Dict[str, Any]] = []
    costs_csv_rows: List[Dict[str, Any]] = []
    arm_summaries: Dict[str, Any] = {}

    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for pr in pred_rows:
        by_arm.setdefault(pr["arm"], []).append(pr)

    for arm_id, arm_preds in sorted(by_arm.items()):
        workstream = arm_preds[0]["workstream"]
        model_name = arm_preds[0]["model_name"]
        model_key = arm_preds[0]["model_key"]
        mode = arm_preds[0]["mode"]

        norm_rows = []
        local_gt_map = {}
        for pr in arm_preds:
            sid = pr["sample_id"]
            local_gt_map[sid] = gt_map_all[sid]
            norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]]
            norm_rows.append(
                {
                    "case_id": sid,
                    "query_kind": "six_class",
                    "predictions_in_scope": norm_preds,
                    "unauthorized_boxes": [],
                    "truncated": pr["trunc_count"] > 0,
                    "duplicate_count": max(0, pr["stage_counts"]["raw_global"] - pr["stage_counts"]["post_nms"]),
                }
            )
            mc = cleanroom_match_case(
                gt_map_all[sid]["boxes"], norm_preds, iou_thresh=0.50,
                img_w=gt_map_all[sid]["width"], img_h=gt_map_all[sid]["height"],
            )
            for gr in mc["gt_rows"]:
                matches_csv_rows.append({
                    "round": "phase1_round70", "arm": arm_id, "workstream": workstream, "sample_id": sid,
                    "record_type": "GT", "item_id": gr["id"], "label": gr["label"],
                    "size_bucket": gr["size_bucket"], "match_status": gr["match_status"], "matched_iou": gr["matched_iou"],
                })
            for p_row in mc["pred_rows"]:
                matches_csv_rows.append({
                    "round": "phase1_round70", "arm": arm_id, "workstream": workstream, "sample_id": sid,
                    "record_type": "PRED", "item_id": p_row["pred_index"], "label": p_row["label"],
                    "size_bucket": "", "match_status": p_row["match_status"], "matched_iou": p_row["matched_iou"],
                })

        sc = score_records_dual(norm_rows, local_gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True, f"Dual scorer mismatch on {arm_id}: {sc['discrepancies']}"

        m50 = sc["engine_b_cleanroom"]
        pc = sc["per_class"]
        macro_vals = [v["f1"] for v in pc.values() if v.get("recall") is not None and v.get("f1") is not None]
        macro_f1 = round(sum(macro_vals) / max(1, len(macro_vals)), 6)

        arm_calls = [c for c in calls_rows if c["arm"] == arm_id]
        total_calls = len(arm_calls)
        total_gpu_s = round(sum(float(c["gpu_s"]) for c in arm_calls), 3)
        total_trunc = sum(1 for c in arm_calls if c["truncated"])
        total_eos = sum(1 for c in arm_calls if c["eos_hit"])
        total_vis = sum(int(c["vis_tokens"]) for c in arm_calls)
        total_gen = sum(int(c["gen_tokens"]) for c in arm_calls)
        status_hist = dict(Counter(c["parsed"].get("parse_status", "unknown") for c in arm_calls))
        avg_gpu_s = round(total_gpu_s / max(1, total_calls), 3)

        scope_label = "dev_6fam_combined" if workstream == "tableA_w_roi_6board" else arm_preds[0]["sample_id"]
        results_csv_rows.append({
            "round": "phase1_round70", "arm": arm_id, "workstream": workstream, "model_name": model_name,
            "mode": mode, "scope": scope_label, "boards": len(arm_preds), "gt_total": sc["gt_total"],
            "tp": m50["tp"], "fp": m50["fp"], "fn": m50["fn"],
            "precision": m50["precision"], "recall": m50["recall"], "f1": m50["f1"],
            "macro_f1_6cls": macro_f1, "iou75_tp": sc["iou75"]["tp"], "iou75_f1": sc["iou75"]["f1"],
            "geom_1to1_tp": sc["geom_1to1_tp"], "dual_match_exact": sc["dual_match_exact"],
            "calls": total_calls, "gpu_s_total": total_gpu_s, "trunc_count": total_trunc,
            "trunc_rate": round(total_trunc / max(1, total_calls), 4),
        })

        per_board: Dict[str, Any] = {}
        if len(norm_rows) > 1:
            for nr in norm_rows:
                cid = nr["case_id"]
                bs = score_records_dual([nr], {cid: gt_map_all[cid]}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
                assert bs["dual_match_exact"] is True
                bm50 = bs["engine_b_cleanroom"]
                results_csv_rows.append({
                    "round": "phase1_round70", "arm": arm_id, "workstream": workstream, "model_name": model_name,
                    "mode": mode, "scope": cid, "boards": 1, "gt_total": bs["gt_total"],
                    "tp": bm50["tp"], "fp": bm50["fp"], "fn": bm50["fn"],
                    "precision": bm50["precision"], "recall": bm50["recall"], "f1": bm50["f1"],
                    "macro_f1_6cls": bs["macro_f1"], "iou75_tp": bs["iou75"]["tp"], "iou75_f1": bs["iou75"]["f1"],
                    "geom_1to1_tp": bs["geom_1to1_tp"], "dual_match_exact": bs["dual_match_exact"],
                    "calls": 1, "gpu_s_total": next(x["gpu_s_total"] for x in arm_preds if x["sample_id"] == cid),
                    "trunc_count": next(x["trunc_count"] for x in arm_preds if x["sample_id"] == cid),
                    "trunc_rate": 1.0 if next(x["trunc_count"] for x in arm_preds if x["sample_id"] == cid) > 0 else 0.0,
                })
                per_board[cid] = {
                    "gt_total": bs["gt_total"], "micro_iou50": bm50, "macro_f1": bs["macro_f1"], "geom_1to1_tp": bs["geom_1to1_tp"]
                }

        meta = json.loads((RAW_DIR / f"r70_{model_key}_meta.json").read_text(encoding="utf-8"))
        proj_506_min = round((float(meta["load_s"]) + avg_gpu_s * DEV_6FAM_EST_TILES) / 60.0, 2) if mode == "T" else None
        costs_csv_rows.append({
            "round": "phase1_round70", "arm": arm_id, "workstream": workstream, "model_name": model_name,
            "mode": mode, "calls": total_calls, "gpu_s_total": total_gpu_s, "avg_gpu_s_per_call": avg_gpu_s,
            "vis_tokens_avg": round(total_vis / max(1, total_calls), 1),
            "gen_tokens_avg": round(total_gen / max(1, total_calls), 1),
            "eos_hit_count": total_eos, "trunc_count": total_trunc, "trunc_rate": round(total_trunc / max(1, total_calls), 4),
            "peak_vram_mib": meta["peak_vram_mib"], "proj_506_tiles_min": proj_506_min,
        })

        arm_summaries[arm_id] = {
            "workstream": workstream, "model_key": model_key, "model_name": model_name, "mode": mode,
            "gt_total": sc["gt_total"], "micro_iou50": m50, "macro_f1": macro_f1, "iou75": sc["iou75"],
            "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": pc, "size_buckets": sc["size_buckets"],
            "per_board": per_board,
            "cost": {
                "calls": total_calls, "gpu_s_total": total_gpu_s, "avg_gpu_s_per_call": avg_gpu_s,
                "vis_tokens_avg": round(total_vis / max(1, total_calls), 1),
                "gen_tokens_avg": round(total_gen / max(1, total_calls), 1),
                "trunc_count": total_trunc, "trunc_rate": round(total_trunc / max(1, total_calls), 4),
                "parse_status_hist": status_hist, "peak_vram_mib": meta["peak_vram_mib"],
                "proj_506_tiles_min": proj_506_min,
            },
        }

    # --- Evaluate DeepSeek L1 Presence & L2 Quadrant Boundary Probes ---
    l1_calls = [c for c in calls_rows if c["workstream"] == "deepseek_l1_presence"]
    l1_gt = sealed_gt["deepseek_l1_presence"]
    l1_real_tp = l1_real_tn = l1_real_fp = l1_real_fn = 0
    l1_blank_tn = l1_blank_fp = l1_invalid = 0
    l1_by_cls: Dict[str, Dict[str, int]] = {}
    l1_ans_hist: Counter[str] = Counter()

    for c in l1_calls:
        gt = l1_gt[c["call_id"]]
        ans = c["parsed"].get("answer", "invalid")
        l1_ans_hist[ans] += 1
        exp = gt["expected"]
        cls = gt["target_class"]
        cb = l1_by_cls.setdefault(cls, {"pos_total": 0, "pos_hit": 0, "neg_total": 0, "neg_hit": 0, "blank_ok": 0})
        if ans == "invalid":
            l1_invalid += 1
        if gt["is_blank_control"]:
            if ans == "no":
                l1_blank_tn += 1
                cb["blank_ok"] += 1
            else:
                l1_blank_fp += 1
        else:
            if exp == "yes":
                cb["pos_total"] += 1
                if ans == "yes":
                    l1_real_tp += 1
                    cb["pos_hit"] += 1
                else:
                    l1_real_fn += 1
            else:
                cb["neg_total"] += 1
                if ans == "no":
                    l1_real_tn += 1
                    cb["neg_hit"] += 1
                else:
                    l1_real_fp += 1

    l1_pos_rec = round(l1_real_tp / max(1, l1_real_tp + l1_real_fn), 4)
    l1_neg_spec = round(l1_real_tn / max(1, l1_real_tn + l1_real_fp), 4)
    l1_bal_acc = round(0.5 * (l1_pos_rec + l1_neg_spec), 4)

    l2_calls = [c for c in calls_rows if c["workstream"] == "deepseek_l2_quadrant"]
    l2_gt = sealed_gt["deepseek_l2_quadrant"]
    l2_real_ok = l2_real_total = 0
    l2_blank_none = l2_blank_total = 0
    l2_ans_hist: Counter[str] = Counter()
    l2_pairs_map: Dict[str, Dict[str, Any]] = {}

    for c in l2_calls:
        gt = l2_gt[c["call_id"]]
        ans = c["parsed"].get("answer", "invalid")
        l2_ans_hist[ans] += 1
        exp = gt["expected_quadrant"]
        if gt["is_blank_control"]:
            l2_blank_total += 1
            if ans == "none":
                l2_blank_none += 1
        else:
            l2_real_total += 1
            hit = (ans == exp)
            if hit:
                l2_real_ok += 1
            pid = gt["pair_id"]
            l2_pairs_map.setdefault(pid, {"target_class": gt["target_class"]})[gt["variant"]] = {
                "expected": exp, "pred": ans, "hit": hit
            }

    l2_3way_consistent = 0
    l2_hflip_pair_ok = 0
    l2_vflip_pair_ok = 0
    l2_constant_collapse_pairs = 0
    for pid, pdata in l2_pairs_map.items():
        o, h, v = pdata["orig"], pdata["hflip"], pdata["vflip"]
        if o["hit"] and h["hit"] and v["hit"]:
            l2_3way_consistent += 1
        if o["hit"] and h["hit"]:
            l2_hflip_pair_ok += 1
        if o["hit"] and v["hit"]:
            l2_vflip_pair_ok += 1
        if len({o["pred"], h["pred"], v["pred"]}) == 1:
            l2_constant_collapse_pairs += 1

    # Add L1/L2 GPU costs to costs.csv
    ds_meta = json.loads((RAW_DIR / "r70_deepseek_meta.json").read_text(encoding="utf-8"))
    for ws_id, sub_calls in (("deepseek__L1_presence", l1_calls), ("deepseek__L2_quadrant", l2_calls)):
        n_c = len(sub_calls)
        g_s = round(sum(float(x["gpu_s"]) for x in sub_calls), 3)
        costs_csv_rows.append({
            "round": "phase1_round70", "arm": ws_id, "workstream": sub_calls[0]["workstream"],
            "model_name": "DeepSeek-VL-1.3B-Chat", "mode": sub_calls[0]["mode"], "calls": n_c,
            "gpu_s_total": g_s, "avg_gpu_s_per_call": round(g_s / max(1, n_c), 3),
            "vis_tokens_avg": round(sum(int(x["vis_tokens"]) for x in sub_calls) / max(1, n_c), 1),
            "gen_tokens_avg": round(sum(int(x["gen_tokens"]) for x in sub_calls) / max(1, n_c), 1),
            "eos_hit_count": sum(1 for x in sub_calls if x["eos_hit"]),
            "trunc_count": sum(1 for x in sub_calls if x["truncated"]),
            "trunc_rate": round(sum(1 for x in sub_calls if x["truncated"]) / max(1, n_c), 4),
            "peak_vram_mib": ds_meta["peak_vram_mib"], "proj_506_tiles_min": None,
        })

    deepseek_probe_doc = {
        "schema_version": "r70_deepseek_boundary_probe_v1",
        "dense10_prompt_sensitivity": {
            "arm_1shot_json": arm_summaries["deepseek__dense10_1shot_json"],
            "arm_ref_det": arm_summaries["deepseek__dense10_ref_det"],
            "raw_snippets_1shot_json": [
                {"call_id": c["call_id"], "st": c["parsed"]["parse_status"], "txt": (c["raw_clean_text"] or "")[:180]}
                for c in calls_rows if c["arm"] == "deepseek__dense10_1shot_json"
            ][:3],
            "raw_snippets_ref_det": [
                {"call_id": c["call_id"], "st": c["parsed"]["parse_status"], "txt": (c["raw_clean_text"] or "")[:180]}
                for c in calls_rows if c["arm"] == "deepseek__dense10_ref_det"
            ][:3],
        },
        "l1_presence": {
            "total_calls": len(l1_calls),
            "real_tile_accuracy": round((l1_real_tp + l1_real_tn) / max(1, len(l1_calls) - 4), 4),
            "real_tile_pos_recall": l1_pos_rec,
            "real_tile_neg_specificity": l1_neg_spec,
            "real_tile_balanced_acc": l1_bal_acc,
            "confusion_real": {"tp": l1_real_tp, "fp": l1_real_fp, "tn": l1_real_tn, "fn": l1_real_fn},
            "blank_control_pass": f"{l1_blank_tn}/4",
            "invalid_answers": l1_invalid,
            "answer_hist": dict(l1_ans_hist),
            "per_class": l1_by_cls,
        },
        "l2_quadrant_shift_flip": {
            "total_calls": len(l2_calls),
            "real_or_flip_accuracy": round(l2_real_ok / max(1, l2_real_total), 4),
            "real_or_flip_hits": f"{l2_real_ok}/{l2_real_total}",
            "blank_control_none": f"{l2_blank_none}/{l2_blank_total}",
            "paired_3way_consistent": f"{l2_3way_consistent}/{len(l2_pairs_map)}",
            "paired_hflip_ok": f"{l2_hflip_pair_ok}/{len(l2_pairs_map)}",
            "paired_vflip_ok": f"{l2_vflip_pair_ok}/{len(l2_pairs_map)}",
            "constant_collapse_pairs": f"{l2_constant_collapse_pairs}/{len(l2_pairs_map)}",
            "answer_hist": dict(l2_ans_hist),
            "pairs_detail": l2_pairs_map,
        },
    }
    (R70_ARTIFACTS / "deepseek_boundary_probe.json").write_text(
        json.dumps(deepseek_probe_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Calibration comparison vs R69 on s20_front
    r69_q3_s20 = r69_summary["configs"]["qwen3__T_768"]["per_board"]["s20_front"]
    r69_q2_s20 = r69_summary["configs"]["qwen2__T_768"]["per_board"]["s20_front"]
    r70_q3_s20 = arm_summaries["qwen3__T768_compact1024"]
    r70_q2_s20 = arm_summaries["qwen2__T768_576tok_json"]

    qwen2_pe = [c["diag"]["patch_embed_in"] for c in calls_rows if c["model_key"] == "qwen2" and "patch_embed_in" in c.get("diag", {})]
    summary_doc = {
        "schema_version": "r70_summary_v1",
        "round": "phase1_round70",
        "all_dual_scorers_exact": True,
        "arms": arm_summaries,
        "s20_calibration_deltas": {
            "qwen3_compact1024_vs_r69": {
                "r69_f1": r69_q3_s20["micro_iou50"]["f1"],
                "r70_f1": r70_q3_s20["micro_iou50"]["f1"],
                "r69_tp_fp_fn": [r69_q3_s20["micro_iou50"]["tp"], r69_q3_s20["micro_iou50"]["fp"], r69_q3_s20["micro_iou50"]["fn"]],
                "r70_tp_fp_fn": [r70_q3_s20["micro_iou50"]["tp"], r70_q3_s20["micro_iou50"]["fp"], r70_q3_s20["micro_iou50"]["fn"]],
                "r70_trunc_rate": r70_q3_s20["cost"]["trunc_rate"],
                "r70_avg_gpu_s": r70_q3_s20["cost"]["avg_gpu_s_per_call"],
                "proj_506_tiles_min": r70_q3_s20["cost"]["proj_506_tiles_min"],
            },
            "qwen2_576tok_json_vs_r69": {
                "r69_f1": r69_q2_s20["micro_iou50"]["f1"],
                "r70_f1": r70_q2_s20["micro_iou50"]["f1"],
                "r69_tp_fp_fn": [r69_q2_s20["micro_iou50"]["tp"], r69_q2_s20["micro_iou50"]["fp"], r69_q2_s20["micro_iou50"]["fn"]],
                "r70_tp_fp_fn": [r70_q2_s20["micro_iou50"]["tp"], r70_q2_s20["micro_iou50"]["fp"], r70_q2_s20["micro_iou50"]["fn"]],
                "r69_avg_gpu_s": r69_summary["configs"]["qwen2__T_768"]["cost_telemetry"]["avg_gpu_s_per_call"],
                "r70_avg_gpu_s": r70_q2_s20["cost"]["avg_gpu_s_per_call"],
                "r69_peak_vram_mib": r69_summary["configs"]["qwen2__T_768"]["cost_telemetry"]["peak_vram_mib"],
                "r70_peak_vram_mib": r70_q2_s20["cost"]["peak_vram_mib"],
                "proj_506_tiles_min": r70_q2_s20["cost"]["proj_506_tiles_min"],
            },
        },
        "diagnostics": {
            "qwen2_patch_embed_float_verified": len(qwen2_pe) == 41,
            "qwen2_patch_embed_dtypes": sorted({x["dtype"] for x in qwen2_pe}),
        },
        "deepseek_boundary_probe": deepseek_probe_doc,
    }
    (R70_ARTIFACTS / "r70_summary.json").write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    _write_csv(R70_ARTIFACTS / "results.csv", results_csv_rows)
    _write_csv(R70_ARTIFACTS / "costs.csv", costs_csv_rows)
    _write_csv(R70_ARTIFACTS / "matches.csv", matches_csv_rows)

    print(
        f"SCORE_R70_OK arms={len(arm_summaries)} dual_exact=True "
        f"L1_bal_acc={l1_bal_acc} L2_acc={l2_real_ok}/{l2_real_total} L2_3way={l2_3way_consistent}/{len(l2_pairs_map)}"
    )


if __name__ == "__main__":
    main()
