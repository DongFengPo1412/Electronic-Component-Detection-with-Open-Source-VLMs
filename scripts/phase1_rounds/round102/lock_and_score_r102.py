"""Round 102 Step 4: Pre-GT Lock & Dual-Scorer Evaluation on NL60 (60 Queries / 251 In-Scope GT)
for Symmetric Qwen2-VL-2B Warm-Start Direct Natural-Language Re-Inference:
- New arms:
  1. qwen2_r102_nl_s1_v2             (Direct warm-start NL S1 only)
  2. qwen2_r102_nl_2stage_v7_pure    (Direct S1 + Crop7-v7 Rot4 without scope filter)
  3. qwen2_r102_nl_2stage_v7_scoped  (Direct S1 + Crop7-v7 Rot4 restricted to query scope)
  4. qwen2_r102_nl_2stage_v6v7_pure  (Direct S1 + 0.5*v6 + 0.5*v7 8-view without scope filter)
  5. qwen2_r102_nl_2stage_v6v7_scoped(Direct S1 + 0.5*v6 + 0.5*v7 8-view restricted to query scope)
- Re-verified references from R78:
  - ref_r78_qwen2_s1_nl (0.1479)
  - ref_r78_deepseek_s1_nl (0.0055)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec, same_class_nms  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768, norm_boxes_to_tile_px  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4  # noqa: E402
from lock_and_score_r87 import _apply_fpic_or_nl_stage2, _blend_rot4  # noqa: E402

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R78_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\sealed_r78_nl_eval_60_gt.json")
R78_Q2_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\raw\r78_qwen2_r76_s1_calls.jsonl")
R78_DS_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\raw\r78_deepseek_r75_calls.jsonl")

R102_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round102-20261213")
R102_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round102-20261213")
RAW_DIR = R102_CACHE / "raw"
INPUTS_DIR = R102_CACHE / "inputs"


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _s1_map_from_calls(queries: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_qid = {r["query_id"]: r for r in rows}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for q in queries:
        qid = q["query_id"]
        tspec = TileSpec(**q["tile_spec"])
        px_b = norm_boxes_to_tile_px(by_qid[qid]["parsed"]["items"], tspec)
        out[qid] = same_class_nms(
            [{"label": b["label"], "bbox": b["bbox"], "score": float(b.get("score", 1.0))} for b in px_b],
            iou_thresh=0.50,
        )
    return out


def _score_nl_arm(
    arm_id: str,
    cmap: Dict[str, List[Dict[str, Any]]],
    nl_queries: List[Dict[str, Any]],
    nl_gt_map: Dict[str, Dict[str, Any]],
    sealed_nl: Dict[str, Any],
    parse_ok_count: int,
) -> Dict[str, Any]:
    recs = [
        {
            "case_id": q["query_id"],
            "query_kind": "nl_instruction",
            "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])],
            "unauthorized_boxes": [],
            "truncated": False,
            "duplicate_count": 0,
        }
        for q in nl_queries
    ]
    sc = score_records_dual(recs, nl_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
    assert sc["dual_match_exact"] is True, f"Dual scorer mismatch on {arm_id}"

    by_qt: Dict[str, Any] = {}
    for qt in ("all_6class", "single_present", "absent_null", "exclusion", "bilingual_zh_multi", "region_half"):
        qt_qs = [q for q in nl_queries if q["query_type"] == qt]
        if qt == "absent_null":
            te = sum(1 for q in qt_qs if len(cmap.get(q["query_id"], [])) == 0)
            fp_abs = sum(len(cmap.get(q["query_id"], [])) for q in qt_qs)
            by_qt[qt] = {"queries": len(qt_qs), "gt_total": 0, "true_empty_hits": te, "true_empty_rate": round(te / len(qt_qs), 4), "fp": fp_abs}
        else:
            q_recs = [
                {
                    "case_id": q["query_id"],
                    "query_kind": "nl_instruction",
                    "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])],
                    "unauthorized_boxes": [],
                    "truncated": False,
                    "duplicate_count": 0,
                }
                for q in qt_qs
            ]
            q_sc = score_records_dual(
                q_recs, {q["query_id"]: nl_gt_map[q["query_id"]] for q in qt_qs}, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True
            )
            assert q_sc["dual_match_exact"] is True
            by_qt[qt] = {"queries": len(qt_qs), "gt_total": q_sc["gt_total"], **q_sc["engine_b_cleanroom"]}

    q1_sig = {q["tile_key"]: box_sig(cmap.get(q["query_id"], [])) for q in nl_queries if q["query_type"] == "all_6class"}
    unauth_leaks = non_base_preds = switched = non_base_n = 0
    for q in nl_queries:
        if q["query_type"] == "all_6class":
            continue
        non_base_n += 1
        pq = cmap.get(q["query_id"], [])
        if box_sig(pq) != q1_sig[q["tile_key"]]:
            switched += 1
        non_base_preds += len(pq)
        allowed = set(q["allowed_classes"])
        out_gts = sealed_nl[q["query_id"]]["out_of_scope_gt"]
        for p in pq:
            if (p["label"] not in allowed) or (not in_region_768(p["bbox"], q["region_half"])) or any(
                cleanroom_box_iou(p["bbox"], og["bbox_xyxy"]) >= 0.50 for og in out_gts
            ):
                unauth_leaks += 1

    m = sc["engine_b_cleanroom"]
    return {
        "overall": m,
        "by_query_type": by_qt,
        "unauth_leaks": unauth_leaks,
        "unauth_leak_rate": round(unauth_leaks / max(1, non_base_preds), 4),
        "switch_rate": round(switched / max(1, non_base_n), 4),
        "absent_empty": f"{by_qt['absent_null']['true_empty_hits']}/12",
        "parse_ok": f"{parse_ok_count}/60",
    }


def main() -> None:
    R102_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R102_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    ev_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False and len(ev_doc["queries"]) == 60
    nl_queries = ev_doc["queries"]
    for q in nl_queries:
        assert_not_sealed_board(q["board_id"])

    s1_p = RAW_DIR / "r102_q2_nl_s1_v2_calls.jsonl"
    v7_p = RAW_DIR / "r102_q2_nl60_s2_v7_rot4_calls.jsonl"
    v6_p = RAW_DIR / "r102_q2_nl60_s2_v6_rot4_calls.jsonl"
    s2_in_p = INPUTS_DIR / "r102_q2_nl60_s2_rot4_inputs_only.json"

    s1_rows = _read_jsonl(s1_p)
    v7_rows = _read_jsonl(v7_p)
    v6_rows = _read_jsonl(v6_p)
    s2_in = json.loads(s2_in_p.read_text(encoding="utf-8"))
    assert len(s1_rows) == 60 and s2_in.get("gt_included") is False
    nl_props = s2_in["proposals"]
    nl_cids = [p["crop_id"] for p in nl_props]
    assert len(v7_rows) == len(nl_props) * 4 and len(v6_rows) == len(nl_props) * 4

    s1_map = _s1_map_from_calls(nl_queries, s1_rows)
    agg_v7 = _aggregate_rot4(v7_rows) if v7_rows else {}
    agg_v6 = _aggregate_rot4(v6_rows) if v6_rows else {}
    agg_v6v7 = _blend_rot4([(agg_v6, 0.5), (agg_v7, 0.5)], nl_cids) if nl_cids else {}

    allowed_by_qid = {q["query_id"]: set(q["allowed_classes"]) for q in nl_queries}
    region_by_qid = {q["query_id"]: q["region_half"] for q in nl_queries}

    arms_maps: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "qwen2_r102_nl_s1_v2": s1_map,
        "qwen2_r102_nl_2stage_v7_pure": _apply_fpic_or_nl_stage2(nl_props, agg_v7, "query_id") if nl_props else {},
        "qwen2_r102_nl_2stage_v7_scoped": _apply_fpic_or_nl_stage2(nl_props, agg_v7, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid) if nl_props else {},
        "qwen2_r102_nl_2stage_v6v7_pure": _apply_fpic_or_nl_stage2(nl_props, agg_v6v7, "query_id") if nl_props else {},
        "qwen2_r102_nl_2stage_v6v7_scoped": _apply_fpic_or_nl_stage2(nl_props, agg_v6v7, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid) if nl_props else {},
    }

    r78_q2_rows = _read_jsonl(R78_Q2_CALLS)
    r78_ds_rows = _read_jsonl(R78_DS_CALLS)
    ref_maps: Dict[str, tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]] = {
        "ref_r78_qwen2_s1_nl": (_s1_map_from_calls(nl_queries, r78_q2_rows), r78_q2_rows),
        "ref_r78_deepseek_s1_nl": (_s1_map_from_calls(nl_queries, r78_ds_rows), r78_ds_rows),
    }

    lock_files: Dict[str, Path] = {s1_p.name: s1_p, v7_p.name: v7_p, v6_p.name: v6_p}
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, cmap in arms_maps.items():
        rows = [{"arm": aid, "track": "nl60", "query_id": q["query_id"], "query_type": q["query_type"], "predictions": cmap.get(q["query_id"], [])} for q in nl_queries]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_new_calls = s1_rows + v7_rows + v6_rows
    calls_out = R102_ARTIFACTS / "calls.jsonl"
    preds_out = R102_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r102_pre_gt_lock_v1",
        "round": "phase1_round102",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R102_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open Sealed NL60 GT strictly AFTER lock ==============
    sealed_nl = json.loads(R78_SEALED_GT.read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    parse_ok_new = sum(1 for r in s1_rows if r["parsed"]["parse_status"] in ("ok", "explicit_empty", "extracted"))

    results_rows: List[Dict[str, Any]] = []
    nl_summary: Dict[str, Any] = {}
    for aid, cmap in arms_maps.items():
        res = _score_nl_arm(aid, cmap, nl_queries, nl_gt_map, sealed_nl, parse_ok_new)
        nl_summary[aid] = res
        results_rows.append({"round": "phase1_round102", "track": "nl60_qwen2_direct", "split": "nl_60q_251gt", "arm": aid, "gt_total": 251, **res["overall"], "unauth_leaks": res["unauth_leaks"], "absent_empty": res["absent_empty"], "dual_match_exact": True})

    refs_matched: Dict[str, Any] = {}
    for rid, (rmap, rrows) in ref_maps.items():
        pok = sum(1 for r in rrows if r["parsed"]["parse_status"] in ("ok", "explicit_empty", "extracted"))
        refs_matched[rid] = _score_nl_arm(rid, rmap, nl_queries, nl_gt_map, sealed_nl, pok)

    assert abs(refs_matched["ref_r78_qwen2_s1_nl"]["overall"]["f1"] - 0.1479) <= 1e-4, f"Expected R78 Qwen2 ref ~0.1479, got {refs_matched['ref_r78_qwen2_s1_nl']['overall']['f1']}"

    def _mcost(name: str, phase: str) -> Dict[str, Any]:
        m = json.loads((RAW_DIR / name).read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost("r102_q2_nl_s1_v2_train_meta.json", "qwen2_train_nl_s1_v2_120steps"),
        _mcost("r102_q2_nl_s1_v2_meta.json", "qwen2_infer_nl60_s1_v2"),
        _mcost("r102_q2_nl60_s2_v7_meta.json", "qwen2_infer_nl60_s2_v7_rot4"),
        _mcost("r102_q2_nl60_s2_v6_meta.json", "qwen2_infer_nl60_s2_v6_rot4"),
    ]
    _write_csv(R102_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R102_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r102_score_report_v1",
        "round": "phase1_round102",
        "all_dual_scorers_exact": True,
        "nl60": nl_summary,
        "refs_matched": refs_matched,
        "s1_proposals_emitted": len(nl_props),
        "costs": costs_rows,
    }
    (R102_ARTIFACTS / "phase1_round102_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 102 — `Qwen2-VL-2B` Warm-Start Direct `NL60` Re-Inference (60 Queries / 251 GT)",
        "",
        "| Arm | Mode | Micro-F1 | TP/FP/FN | 6-Cls | Single | Excl | ZH-Multi | Region | Absent | Leaks | Switch |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for aid, res, mode in [
        ("R78 qwen2_r76_s1_600_nl (ref)", refs_matched["ref_r78_qwen2_s1_nl"], "true_vlm_reinfer"),
        ("R78 deepseek_r75_sub384_nl (ref)", refs_matched["ref_r78_deepseek_s1_nl"], "true_vlm_reinfer"),
    ] + [(aid, nl_summary[aid], "true_vlm_reinfer" if aid.endswith("s1_v2") else "true_vlm_reinfer+S2") for aid in arms_maps]:
        ov = res["overall"]
        bq = res["by_query_type"]
        lines.append(
            f"| `{aid}` | {mode} | **{ov['f1']:.4f}** | {ov['tp']}/{ov['fp']}/{ov['fn']} | "
            f"{bq['all_6class']['f1']:.4f} | {bq['single_present']['f1']:.4f} | {bq['exclusion']['f1']:.4f} | "
            f"{bq['bilingual_zh_multi']['f1']:.4f} | {bq['region_half']['f1']:.4f} | {res['absent_empty']} | "
            f"{res['unauth_leaks']} | {res['switch_rate']:.2f} |"
        )
    (R102_ARTIFACTS / "phase1_round102_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    s1v = nl_summary["qwen2_r102_nl_s1_v2"]
    v7s = nl_summary["qwen2_r102_nl_2stage_v7_scoped"]
    v67s = nl_summary["qwen2_r102_nl_2stage_v6v7_scoped"]
    (R102_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **qwen2_r102_nl_s1_v2**: Micro-F1={s1v['overall']['f1']:.4f}, leaks={s1v['unauth_leaks']}, absent={s1v['absent_empty']}",
            f"- **qwen2_r102_nl_2stage_v7_scoped**: Micro-F1={v7s['overall']['f1']:.4f}, leaks={v7s['unauth_leaks']}, absent={v7s['absent_empty']}",
            f"- **qwen2_r102_nl_2stage_v6v7_scoped**: Micro-F1={v67s['overall']['f1']:.4f}, leaks={v67s['unauth_leaks']}, absent={v67s['absent_empty']}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R102_NL60 s1={s1v['overall']['f1']:.4f} v7_scoped={v7s['overall']['f1']:.4f} v6v7_scoped={v67s['overall']['f1']:.4f}")
    print("LOCK_AND_SCORE_R102_OK all_dual_scorers_exact=True")


if __name__ == "__main__":
    main()
