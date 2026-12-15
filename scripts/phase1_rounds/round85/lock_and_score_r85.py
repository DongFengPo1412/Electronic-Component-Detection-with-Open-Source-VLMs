"""Round 85 Pre-GT Lock & Full Evaluation:
1. Track A: Symmetric Qwen2 4-View Rotation-TTA (2,200 views across 550 ctx18 proposals, 583 GT).
2. Track B: Pure-Qwen3 Dual-Scale (v4 448px + v5 504px) Equal-Weight 8-View Fusion (607 R83 proposals, 583 GT).
3. Track C: Upgraded 60-Query Natural Language Instruction Benchmark (R78 protocol) using R84/R85 boards.
Strict pre-GT SHA-256 lock BEFORE reading r70_gt_sealed.json or sealed_r78_nl_eval_60_gt.json.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768, project_board_preds_to_tile_filtered  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score, _read_jsonl, _write_csv  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R78_CORPUS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus")
R78_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round78-20261213\r78_summary.json")
R81_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213\phase1_round81_score_report.json")
R84_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213")
R84_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs")

R85_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213")
R85_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213")
RAW_DIR = R85_CACHE / "raw"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
CONF_TAUS = (0.0, 0.30, 0.50, 0.70, 0.85)


def main() -> None:
    R85_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    proto = json.loads((R85_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))

    # Verify frozen inputs & prior locked calls
    for k in ("q2_550_proposals", "q2_550_orig_calls", "r84_v4_rot4_calls", "r84_v5_rot4_calls", "r78_nl_60_queries"):
        info = proto["frozen_inputs"][k]
        assert file_sha256(Path(info["path"])) == info["sha256"]

    q2_props = json.loads(Path(proto["frozen_inputs"]["q2_550_proposals"]["path"]).read_text(encoding="utf-8"))["proposals"]
    q2_orig_rows = _read_jsonl(Path(proto["frozen_inputs"]["q2_550_orig_calls"]["path"]))
    q2_rot3_p = RAW_DIR / "r85_q2_rot3_calls.jsonl"
    q2_rot3_rows = _read_jsonl(q2_rot3_p)
    assert len(q2_orig_rows) == 550 and len(q2_rot3_rows) == 1650
    for r in q2_orig_rows:
        r.setdefault("view", "orig")
        r.setdefault("view_id", f"{r['crop_id']}__orig")
    q2_4v_rows = q2_orig_rows + q2_rot3_rows
    q2_rot4_map = _aggregate_rot4(q2_4v_rows)
    assert len(q2_rot4_map) == 550

    # Pure-Qwen3 Dual-Scale (v4 + v5) equal-weight 8-view probability fusion (0.5 * v4_mean + 0.5 * v5_mean)
    q3_props_doc = json.loads((R84_INPUTS / "r84_607_v5_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert q3_props_doc.get("gt_included") is False
    q3_props = q3_props_doc["proposals"]
    v4_rows = _read_jsonl(Path(proto["frozen_inputs"]["r84_v4_rot4_calls"]["path"]))
    v5_rows = _read_jsonl(Path(proto["frozen_inputs"]["r84_v5_rot4_calls"]["path"]))
    v4_agg = _aggregate_rot4(v4_rows)
    v5_agg = _aggregate_rot4(v5_rows)
    q3_dualscale_map: Dict[str, Dict[str, Any]] = {}
    for p in q3_props:
        cid = p["crop_id"]
        mean_p7 = {k: 0.5 * float(v4_agg[cid]["probs_7"][k]) + 0.5 * float(v5_agg[cid]["probs_7"][k]) for k in VALID_7}
        pred_lbl = max(VALID_7, key=lambda k: mean_p7[k])
        q3_dualscale_map[cid] = {
            "crop_id": cid,
            "pred_label": pred_lbl,
            "p_pred_7": round(mean_p7[pred_lbl], 6),
            "p_fg_7": round(1.0 - mean_p7["background"], 6),
            "probs_7": {k: round(v, 6) for k, v in mean_p7.items()},
        }

    built_arms = {
        "qwen2_r85_rot4_tta": _build_arm_recs("qwen2_r85_rot4_tta", q2_props, q2_rot4_map, min_conf=0.0),
        "qwen3_r85_v4v5_dualscale": _build_arm_recs("qwen3_r85_v4v5_dualscale", q3_props, q3_dualscale_map, min_conf=0.0),
    }

    # Also load locked R84 v4_rot4_tta predictions for Track C NL projection
    r84_lock = json.loads((R84_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    r84_preds_p = Path(r84_lock["artifacts"]["predictions.jsonl"]["path"])
    assert file_sha256(r84_preds_p) == r84_lock["artifacts"]["predictions.jsonl"]["sha256"]
    r84_v4_by_side: Dict[str, List[Dict[str, Any]]] = {}
    for rec in _read_jsonl(r84_preds_p):
        if rec["arm"] == "qwen3_r84_v4_rot4_tta":
            r84_v4_by_side[rec["sample_id"]] = rec["predictions"]

    # Build GT-free NL projections on all 60 R78 queries
    nl_doc = json.loads(Path(proto["frozen_inputs"]["r78_nl_60_queries"]["path"]).read_text(encoding="utf-8"))
    queries = nl_doc["queries"]
    nl_source_boards = {
        "qwen3_r84_v4_rot4_nl_cpu": r84_v4_by_side,
        "qwen3_r85_v4v5_dualscale_nl_cpu": {sid: built_arms["qwen3_r85_v4v5_dualscale"][sid]["predictions"] for sid in ALL_6_SIDES},
        "qwen2_r85_rot4_nl_cpu": {sid: built_arms["qwen2_r85_rot4_tta"][sid]["predictions"] for sid in ALL_6_SIDES},
    }
    nl_preds_records: List[Dict[str, Any]] = []
    nl_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for nl_arm, board_map in nl_source_boards.items():
        for q in queries:
            tspec = TileSpec(**q["tile_spec"])
            px_preds = project_board_preds_to_tile_filtered(board_map[q["side_id"]], tspec, q["allowed_classes"], q["region_half"])
            rec = {"arm": nl_arm, "query_id": q["query_id"], "tile_key": q["tile_key"], "query_type": q["query_type"], "parse_status": "cpu_filter", "predictions": px_preds}
            nl_preds_records.append(rec)
            nl_by_arm[nl_arm][q["query_id"]] = rec

    calls_out = R85_ARTIFACTS / "calls.jsonl"
    preds_out = R85_ARTIFACTS / "predictions.jsonl"
    nl_preds_out = R85_ARTIFACTS / "nl_predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in q2_rot3_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for arm_id in ("qwen2_r85_rot4_tta", "qwen3_r85_v4v5_dualscale"):
            for sid in ALL_6_SIDES:
                f.write(json.dumps(built_arms[arm_id][sid], ensure_ascii=False) + "\n")
    with nl_preds_out.open("w", encoding="utf-8") as f:
        for row in nl_preds_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_files = {"r85_q2_rot3_calls.jsonl": q2_rot3_p, "calls.jsonl": calls_out, "predictions.jsonl": preds_out, "nl_predictions.jsonl": nl_preds_out}
    lock_doc = {
        "schema_version": "r85_pre_gt_lock_v1",
        "round": "phase1_round85",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_new_calls_locked": len(q2_rot3_rows),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in lock_files.items()},
    }
    (R85_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock verification
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map[b["side_id"]] = {"width": b["image_w"], "height": b["image_h"], "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]], "ignore": []}

    results_rows: List[Dict[str, Any]] = []
    splits_summary: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}

    arm_inputs = {
        "qwen2_r85_rot4_tta": (q2_props, q2_rot4_map),
        "qwen3_r85_v4v5_dualscale": (q3_props, q3_dualscale_map),
    }
    for arm_id in ("qwen2_r85_rot4_tta", "qwen3_r85_v4v5_dualscale"):
        splits_summary[arm_id] = {}
        for split_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(built_arms[arm_id], gt_map, sides, f"{arm_id}/{split_n}")
            ap = evaluate_coco_ap(built_arms[arm_id], gt_map, sides, score_key="score")
            sc["coco_ap"] = ap
            splits_summary[arm_id][split_n] = sc
            m = sc["micro_iou50"]
            results_rows.append(
                {
                    "round": "phase1_round85", "split": split_n, "arm": arm_id, "gt_total": sc["gt_total"],
                    "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "precision": m["precision"], "recall": m["recall"],
                    "f1": m["f1"], "macro_f1_6cls": sc["macro_f1"], "micro_ap50": ap["micro_AP50"], "macro_map50": ap["macro_mAP50"],
                    "macro_map50_95": ap["macro_mAP50_95"], "dual_match_exact": sc["dual_match_exact"],
                }
            )
        ece_stats[arm_id] = evaluate_ece_10bin(built_arms[arm_id], gt_map, ALL_6_SIDES)
        props_a, cmap_a = arm_inputs[arm_id]
        sweep_rows = []
        for tau in CONF_TAUS:
            bt = _build_arm_recs(f"{arm_id}_t{tau:.2f}", props_a, cmap_a, min_conf=tau)
            st = _dual_score(bt, gt_map, ALL_6_SIDES, f"{arm_id}_t{tau:.2f}")
            m = st["micro_iou50"]
            sweep_rows.append({"tau": tau, "preds": st["counts"]["final_preds"], "tp": m["tp"], "fp": m["fp"], "precision": m["precision"], "recall": m["recall"], "micro_f1": m["f1"], "macro_f1": st["macro_f1"]})
        conf_sweep[arm_id] = sweep_rows

    # Score Track C Upgraded 60-Query NL Benchmark
    sealed_nl = json.loads((R78_CORPUS / "sealed_r78_nl_eval_60_gt.json").read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    nl_summary: Dict[str, Any] = {}
    qtypes = ("all_6class", "single_present", "absent_null", "exclusion", "bilingual_zh_multi", "region_half")
    for nl_arm in nl_source_boards:
        amap = nl_by_arm[nl_arm]
        recs_all = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in amap[q["query_id"]]["predictions"]], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in queries]
        sc_all = score_records_dual(recs_all, nl_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc_all["dual_match_exact"] is True
        q1_sig = {q["tile_key"]: box_sig(amap[q["query_id"]]["predictions"]) for q in queries if q["query_type"] == "all_6class"}
        unauth_leaks = non_base_preds = switched = non_base_n = 0
        for q in queries:
            if q["query_type"] == "all_6class":
                continue
            non_base_n += 1
            pq = amap[q["query_id"]]["predictions"]
            if box_sig(pq) != q1_sig[q["tile_key"]]:
                switched += 1
            non_base_preds += len(pq)
            allowed = set(q["allowed_classes"])
            out_gts = sealed_nl[q["query_id"]]["out_of_scope_gt"]
            for p in pq:
                if (p["label"] not in allowed) or (not in_region_768(p["bbox"], q["region_half"])) or any(cleanroom_box_iou(p["bbox"], og["bbox_xyxy"]) >= 0.50 for og in out_gts):
                    unauth_leaks += 1
        by_qt: Dict[str, Any] = {}
        for qt in qtypes:
            sub_qs = [q for q in queries if q["query_type"] == qt]
            if qt == "absent_null":
                te = sum(1 for q in sub_qs if len(amap[q["query_id"]]["predictions"]) == 0)
                by_qt[qt] = {"queries": len(sub_qs), "gt_total": 0, "true_empty_hits": te, "true_empty_rate": round(te / len(sub_qs), 4), "fp": sum(len(amap[q["query_id"]]["predictions"]) for q in sub_qs)}
            else:
                sub_recs = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in amap[q["query_id"]]["predictions"]], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in sub_qs]
                sc_qt = score_records_dual(sub_recs, {q["query_id"]: nl_gt_map[q["query_id"]] for q in sub_qs}, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
                assert sc_qt["dual_match_exact"] is True
                by_qt[qt] = {"queries": len(sub_qs), "gt_total": sc_qt["gt_total"], **sc_qt["engine_b_cleanroom"]}
        m_all = sc_all["engine_b_cleanroom"]
        nl_summary[nl_arm] = {
            "overall": m_all, "unauth_leaks": unauth_leaks, "switch_rate": round(switched / max(1, non_base_n), 4),
            "by_query_type": by_qt, "dual_match_exact": True,
        }
        results_rows.append(
            {
                "round": "phase1_round85", "split": "nl_eval_60q_251gt", "arm": nl_arm, "gt_total": 251,
                "tp": m_all["tp"], "fp": m_all["fp"], "fn": m_all["fn"], "precision": m_all["precision"], "recall": m_all["recall"],
                "f1": m_all["f1"], "macro_f1_6cls": None, "micro_ap50": None, "macro_map50": None, "macro_map50_95": None, "dual_match_exact": True,
            }
        )

    q2_meta = json.loads((RAW_DIR / "r85_q2_rot3_meta.json").read_text(encoding="utf-8"))
    costs_rows = [{"phase": "r85_q2_rot3_infer", "calls": 1650, "wall_s": q2_meta["total_infer_s"], "peak_vram_mib": q2_meta["peak_vram_mib"]}]
    _write_csv(R85_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R85_ARTIFACTS / "costs.csv", costs_rows)

    r81_rep = json.loads(R81_REPORT.read_text(encoding="utf-8"))
    r78_sum = json.loads(R78_SUMMARY.read_text(encoding="utf-8"))
    report = {
        "schema_version": "r85_score_report_v1",
        "round": "phase1_round85",
        "all_dual_scorers_exact": True,
        "splits": splits_summary,
        "ece_10bin": ece_stats,
        "confidence_sweep": conf_sweep,
        "nl_60q_upgraded": nl_summary,
        "r81_q2_1v_baseline": r81_rep["splits"]["qwen2_r81_crop7v4"]["6board_dslr_dev_6fam_583gt"],
        "r78_nl_baselines": {k: {"overall": r78_sum["arms"][k]["overall"], "unauth_leaks": r78_sum["arms"][k]["unauth_leaks"], "absent_null": r78_sum["arms"][k]["by_query_type"]["absent_null"]} for k in ("qwen3_r76_2stage_cpu_filter", "qwen2_r76_2stage_cpu_filter")},
        "costs": costs_rows,
    }
    (R85_ARTIFACTS / "phase1_round85_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    q2_6 = splits_summary["qwen2_r85_rot4_tta"]["6board_dslr_dev_6fam_583gt"]
    q2_1v = r81_rep["splits"]["qwen2_r81_crop7v4"]["6board_dslr_dev_6fam_583gt"]
    ds_6 = splits_summary["qwen3_r85_v4v5_dualscale"]["6board_dslr_dev_6fam_583gt"]
    lines = [
        "# Phase 1 Round 85 — Symmetric Qwen2 Rot4-TTA, Pure-Qwen3 Dual-Scale (`v4+v5`) Fusion & Upgraded 60-Query NL",
        "",
        "## 1. Symmetric 6-Family Benchmark (`DSLR_DEV_6FAM`, 583 GT)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 | ECE | Weak TP (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| R81 Qwen2 `crop7_v4` (1-view) | {q2_1v['micro_iou50']['tp']} | {q2_1v['micro_iou50']['fp']} | {q2_1v['micro_iou50']['f1']:.4f} | {q2_1v['macro_f1']:.4f} | {r81_rep['coco_ap']['qwen2_r81_crop7v4']['score_p_pred_7']['micro_AP50']:.4f} | {r81_rep['coco_ap']['qwen2_r81_crop7v4']['score_p_pred_7']['macro_mAP50_95']:.4f} | {r81_rep['ece_10bin']['qwen2_r81_crop7v4']['ece_10bin']:.4f} | ind:{q2_1v['per_class']['inductor']['tp']}/18, dio:{q2_1v['per_class']['diode']['tp']}/20, tra:{q2_1v['per_class']['transistor']['tp']}/6 |",
        f"| **R85 Qwen2 `rot4_tta` (4-view)** | **{q2_6['micro_iou50']['tp']}** | {q2_6['micro_iou50']['fp']} | **{q2_6['micro_iou50']['f1']:.4f}** | **{q2_6['macro_f1']:.4f}** | **{q2_6['coco_ap']['micro_AP50']:.4f}** | **{q2_6['coco_ap']['macro_mAP50_95']:.4f}** | {ece_stats['qwen2_r85_rot4_tta']['ece_10bin']:.4f} | **ind:{q2_6['per_class']['inductor']['tp']}/18, dio:{q2_6['per_class']['diode']['tp']}/20, tra:{q2_6['per_class']['transistor']['tp']}/6** |",
        f"| **R85 Qwen3 `v4+v5` Dual-Scale (8-view)** | **{ds_6['micro_iou50']['tp']}** | {ds_6['micro_iou50']['fp']} | **{ds_6['micro_iou50']['f1']:.4f}** | **{ds_6['macro_f1']:.4f}** | **{ds_6['coco_ap']['micro_AP50']:.4f}** | **{ds_6['coco_ap']['macro_mAP50_95']:.4f}** | {ece_stats['qwen3_r85_v4v5_dualscale']['ece_10bin']:.4f} | **ind:{ds_6['per_class']['inductor']['tp']}/18, dio:{ds_6['per_class']['diode']['tp']}/20, tra:{ds_6['per_class']['transistor']['tp']}/6** |",
        "",
        "## 2. Upgraded 60-Query Natural Language Instruction Benchmark (251 In-Scope GT)",
        "",
        "| Arm | TP/251 | FP | Micro-F1 | Unauth Leaks | Absent Empty |",
        "|---|---:|---:|---:|---:|---:|",
        f"| R78 Qwen3 `cpu_filter` | {r78_sum['arms']['qwen3_r76_2stage_cpu_filter']['overall']['tp']} | {r78_sum['arms']['qwen3_r76_2stage_cpu_filter']['overall']['fp']} | {r78_sum['arms']['qwen3_r76_2stage_cpu_filter']['overall']['f1']:.4f} | {r78_sum['arms']['qwen3_r76_2stage_cpu_filter']['unauth_leaks']} | {r78_sum['arms']['qwen3_r76_2stage_cpu_filter']['by_query_type']['absent_null']['true_empty_hits']}/12 |",
    ]
    for nl_arm in nl_source_boards:
        ns = nl_summary[nl_arm]
        lines.append(f"| **{nl_arm}** | **{ns['overall']['tp']}** | {ns['overall']['fp']} | **{ns['overall']['f1']:.4f}** | {ns['unauth_leaks']} | {ns['by_query_type']['absent_null']['true_empty_hits']}/12 |")
    (R85_ARTIFACTS / "phase1_round85_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"R85_Q2_ROT4: TP={q2_6['micro_iou50']['tp']}/583 FP={q2_6['micro_iou50']['fp']} MicroF1={q2_6['micro_iou50']['f1']:.4f} MacroF1={q2_6['macro_f1']:.4f} AP50={q2_6['coco_ap']['micro_AP50']:.4f}")
    print(f"R85_Q3_DUAL: TP={ds_6['micro_iou50']['tp']}/583 FP={ds_6['micro_iou50']['fp']} MicroF1={ds_6['micro_iou50']['f1']:.4f} MacroF1={ds_6['macro_f1']:.4f} AP50={ds_6['coco_ap']['micro_AP50']:.4f} ECE={ece_stats['qwen3_r85_v4v5_dualscale']['ece_10bin']:.4f}")
    for nl_arm, ns in nl_summary.items():
        print(f"R85_NL {nl_arm:32s}: TP={ns['overall']['tp']}/251 FP={ns['overall']['fp']} F1={ns['overall']['f1']:.4f} leaks={ns['unauth_leaks']} abs={ns['by_query_type']['absent_null']['true_empty_hits']}/12")
    print("LOCK_AND_SCORE_R85_OK")


if __name__ == "__main__":
    main()
