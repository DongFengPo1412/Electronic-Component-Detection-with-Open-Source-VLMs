"""Pre-GT lock & 7-arm dual-scorer evaluation for Round 78 Natural-Language Instruction Benchmark (60 queries)."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, cleanroom_match_case, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec, normalize_component_label, same_class_nms  # noqa: E402

R77_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213")
R78_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213")
R78_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round78-20261213")
RAW_DIR = R78_CACHE / "raw"
CORPUS_DIR = R78_CACHE / "corpus"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def norm_boxes_to_tile_px(items: Sequence[Dict[str, Any]], tspec: TileSpec) -> List[Dict[str, Any]]:
    raw_boxes: List[Dict[str, Any]] = []
    for it in items:
        lbl = normalize_component_label(it.get("label"))
        if lbl not in CANONICAL_SIX:
            continue
        nb = it.get("norm_box")
        if not nb or len(nb) != 4:
            continue
        nx1, ny1, nx2, ny2 = [float(v) for v in nb]
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        tx1 = (max(0.0, min(1000.0, nx1)) / 1000.0) * 768.0
        ty1 = (max(0.0, min(1000.0, ny1)) / 1000.0) * 768.0
        tx2 = (max(0.0, min(1000.0, nx2)) / 1000.0) * 768.0
        ty2 = (max(0.0, min(1000.0, ny2)) / 1000.0) * 768.0
        cx, cy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
        if cx < 0.0 or cy < 0.0 or cx >= tspec.valid_w or cy >= tspec.valid_h:
            continue
        tx1c = max(0.0, min(float(tspec.valid_w), tx1))
        ty1c = max(0.0, min(float(tspec.valid_h), ty1))
        tx2c = max(0.0, min(float(tspec.valid_w), tx2))
        ty2c = max(0.0, min(float(tspec.valid_h), ty2))
        if tx2c <= tx1c + 1.0 or ty2c <= ty1c + 1.0:
            continue
        raw_boxes.append({"label": lbl, "bbox": [round(tx1c, 3), round(ty1c, 3), round(tx2c, 3), round(ty2c, 3)], "score": float(it.get("score", 1.0))})
    return same_class_nms(raw_boxes, iou_thresh=0.50)


def in_region_768(bb: Sequence[float], reg: Optional[str]) -> bool:
    if reg is None:
        return True
    cx = 0.5 * (bb[0] + bb[2])
    cy = 0.5 * (bb[1] + bb[3])
    if reg == "left":
        return cx < 384.0
    if reg == "right":
        return cx >= 384.0
    if reg == "top":
        return cy < 384.0
    if reg == "bottom":
        return cy >= 384.0
    return True


def project_board_preds_to_tile_filtered(
    board_preds: Sequence[Dict[str, Any]],
    tspec: TileSpec,
    allowed_classes: Sequence[str],
    region_half: Optional[str],
) -> List[Dict[str, Any]]:
    allowed = set(allowed_classes)
    out: List[Dict[str, Any]] = []
    for p in board_preds:
        lbl = p["label"]
        if lbl not in allowed:
            continue
        gx1, gy1, gx2, gy2 = [float(v) for v in p["bbox"]]
        ix1, iy1 = max(gx1, float(tspec.roi_x1)), max(gy1, float(tspec.roi_y1))
        ix2, iy2 = min(gx2, float(tspec.roi_x2)), min(gy2, float(tspec.roi_y2))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        frac = ((ix2 - ix1) * (iy2 - iy1)) / max(1e-6, (gx2 - gx1) * (gy2 - gy1))
        if frac < 0.70:
            continue
        lx = [round(ix1 - tspec.roi_x1, 3), round(iy1 - tspec.roi_y1, 3), round(ix2 - tspec.roi_x1, 3), round(iy2 - tspec.roi_y1, 3)]
        if not in_region_768(lx, region_half):
            continue
        out.append({"label": lbl, "bbox": lx, "score": float(p.get("score", 1.0))})
    return out


def box_sig(preds: Sequence[Dict[str, Any]]) -> Tuple[Tuple[str, int, int, int, int], ...]:
    return tuple(sorted((p["label"], round(p["bbox"][0] / 8), round(p["bbox"][1] / 8), round(p["bbox"][2] / 8), round(p["bbox"][3] / 8)) for p in preds))


def main() -> None:
    R78_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    ev_doc = json.loads((CORPUS_DIR / "r78_nl_eval_60_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    queries = ev_doc["queries"]
    q_by_id = {q["query_id"]: q for q in queries}

    # Verify frozen R77 board-level predictions via pre-GT lock SHA-256
    r77_lock = json.loads((R77_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    r77_preds_p = Path(r77_lock["artifacts"]["predictions.jsonl"]["path"])
    assert file_sha256(r77_preds_p) == r77_lock["artifacts"]["predictions.jsonl"]["sha256"]
    r77_by_arm_sid: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for ln in r77_preds_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            r77_by_arm_sid[(rec["arm"], rec["sample_id"])] = rec["predictions"]

    vlm_call_files = (
        ("qwen3_base_zeroshot_nl", "Qwen3-VL-2B (Base Zero-Shot)", "r78_qwen3_base_calls.jsonl"),
        ("qwen3_r75_s1_600_nl", "Qwen3-VL-2B (R75 Fixed-Prompt S1)", "r78_qwen3_r75_s1_calls.jsonl"),
        ("qwen3_r78_nl_inst", "Qwen3-VL-2B (R78 NL-Instruction-Tuned)", "r78_qwen3_nl_inst_calls.jsonl"),
        ("qwen2_r76_s1_600_nl", "Qwen2-VL-2B (R76 Fixed-Prompt S1)", "r78_qwen2_r76_s1_calls.jsonl"),
        ("deepseek_r75_sub384_nl", "DeepSeek-VL-1.3B (R75 Fixed-Prompt sub384)", "r78_deepseek_r75_calls.jsonl"),
    )

    all_calls: List[Dict[str, Any]] = []
    pred_records: List[Dict[str, Any]] = []
    arm_meta: Dict[str, Dict[str, str]] = {}

    for arm_id, m_label, fname in vlm_call_files:
        arm_meta[arm_id] = {"label": m_label, "mode": "true_vlm_reinfer"}
        calls = [json.loads(ln) for ln in (RAW_DIR / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(calls) == 60, f"Expected 60 calls in {fname}, got {len(calls)}"
        all_calls.extend(calls)
        by_qid = {c["query_id"]: c for c in calls}
        for q in queries:
            qid = q["query_id"]
            c = by_qid[qid]
            tspec = TileSpec(**q["tile_spec"])
            px_preds = norm_boxes_to_tile_px(c["parsed"]["items"], tspec)
            pred_records.append(
                {
                    "arm": arm_id,
                    "query_id": qid,
                    "tile_key": q["tile_key"],
                    "query_type": q["query_type"],
                    "parse_status": c["parsed"]["parse_status"],
                    "predictions": px_preds,
                }
            )

    for arm_id, m_label, r77_arm in (
        ("qwen3_r76_2stage_cpu_filter", "Qwen3-VL-2B (R76 2-Stage + CPU Filter)", "qwen3_s1_600_crop7v3_pure"),
        ("qwen2_r76_2stage_cpu_filter", "Qwen2-VL-2B (R76 2-Stage + CPU Filter)", "qwen2_s1_600_2stage_pure"),
    ):
        arm_meta[arm_id] = {"label": m_label, "mode": "cpu_filter_control"}
        for q in queries:
            tspec = TileSpec(**q["tile_spec"])
            px_preds = project_board_preds_to_tile_filtered(
                r77_by_arm_sid[(r77_arm, q["side_id"])], tspec, q["allowed_classes"], q["region_half"]
            )
            pred_records.append(
                {
                    "arm": arm_id,
                    "query_id": q["query_id"],
                    "tile_key": q["tile_key"],
                    "query_type": q["query_type"],
                    "parse_status": "cpu_filter",
                    "predictions": px_preds,
                }
            )

    calls_out = R78_ARTIFACTS / "calls.jsonl"
    preds_out = R78_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r78_pre_gt_lock_v1",
        "round": "phase1_round78",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R78_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed 60-query GT strictly AFTER pre-GT lock verification
    sealed_gt = json.loads((CORPUS_DIR / "sealed_r78_nl_eval_60_gt.json").read_text(encoding="utf-8"))["gt_by_query"]
    gt_map = {
        qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []}
        for qid, g in sealed_gt.items()
    }

    preds_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for pr in pred_records:
        preds_by_arm[pr["arm"]][pr["query_id"]] = pr

    arm_order = [
        "qwen3_base_zeroshot_nl",
        "qwen3_r75_s1_600_nl",
        "qwen3_r78_nl_inst",
        "qwen2_r76_s1_600_nl",
        "deepseek_r75_sub384_nl",
        "qwen3_r76_2stage_cpu_filter",
        "qwen2_r76_2stage_cpu_filter",
    ]
    qtypes = ("all_6class", "single_present", "absent_null", "exclusion", "bilingual_zh_multi", "region_half")

    results_rows: List[Dict[str, Any]] = []
    summary_arms: Dict[str, Any] = {}

    for arm_id in arm_order:
        amap = preds_by_arm[arm_id]
        # Overall score across all 60 queries
        recs_all = [
            {
                "case_id": qid,
                "query_kind": "nl_instruction",
                "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in amap[qid]["predictions"]],
                "unauthorized_boxes": [],
                "truncated": False,
                "duplicate_count": 0,
            }
            for qid in q_by_id
        ]
        sc_all = score_records_dual(recs_all, gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc_all["dual_match_exact"] is True, f"Dual-scorer mismatch on {arm_id}"

        # Compute unauthorized out-of-scope leaks & instruction-switching rate
        unauth_leaks = 0
        non_base_preds_total = 0
        q1_sig_by_tile = {
            q["tile_key"]: box_sig(amap[q["query_id"]]["predictions"])
            for q in queries
            if q["query_type"] == "all_6class"
        }
        switched = 0
        non_base_n = 0
        parse_ok = sum(1 for pr in amap.values() if pr["parse_status"] in ("ok", "explicit_empty", "partial_recovered", "cpu_filter"))

        for q in queries:
            qid = q["query_id"]
            if q["query_type"] == "all_6class":
                continue
            non_base_n += 1
            preds_q = amap[qid]["predictions"]
            if box_sig(preds_q) != q1_sig_by_tile[q["tile_key"]]:
                switched += 1
            non_base_preds_total += len(preds_q)
            allowed = set(q["allowed_classes"])
            out_gts = sealed_gt[qid]["out_of_scope_gt"]
            for p in preds_q:
                cls_viol = p["label"] not in allowed
                reg_viol = not in_region_768(p["bbox"], q["region_half"])
                gt_leak = any(cleanroom_box_iou(p["bbox"], og["bbox_xyxy"]) >= 0.50 for og in out_gts)
                if cls_viol or reg_viol or gt_leak:
                    unauth_leaks += 1

        # Per query type metrics
        by_qt: Dict[str, Any] = {}
        for qt in qtypes:
            sub_qs = [q for q in queries if q["query_type"] == qt]
            sub_recs = [
                {
                    "case_id": q["query_id"],
                    "query_kind": "nl_instruction",
                    "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in amap[q["query_id"]]["predictions"]],
                    "unauthorized_boxes": [],
                    "truncated": False,
                    "duplicate_count": 0,
                }
                for q in sub_qs
            ]
            if qt == "absent_null":
                true_empty = sum(1 for q in sub_qs if len(amap[q["query_id"]]["predictions"]) == 0)
                fp_abs = sum(len(amap[q["query_id"]]["predictions"]) for q in sub_qs)
                by_qt[qt] = {"queries": len(sub_qs), "gt_total": 0, "true_empty_hits": true_empty, "true_empty_rate": round(true_empty / len(sub_qs), 4), "fp": fp_abs}
            else:
                sub_gt_map = {q["query_id"]: gt_map[q["query_id"]] for q in sub_qs}
                sc_qt = score_records_dual(sub_recs, sub_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
                assert sc_qt["dual_match_exact"] is True, f"Dual-scorer mismatch on {arm_id}/{qt}"
                m = sc_qt["engine_b_cleanroom"]
                by_qt[qt] = {"queries": len(sub_qs), "gt_total": sc_qt["gt_total"], **m}

        m_all = sc_all["engine_b_cleanroom"]
        switch_rate = round(switched / max(1, non_base_n), 4)
        leak_rate = round(unauth_leaks / max(1, non_base_preds_total), 4)
        row = {
            "round": "phase1_round78",
            "arm": arm_id,
            "mode": arm_meta[arm_id]["mode"],
            "queries": 60,
            "gt_in_scope": sc_all["gt_total"],
            "tp": m_all["tp"],
            "fp": m_all["fp"],
            "fn": m_all["fn"],
            "precision": m_all["precision"],
            "recall": m_all["recall"],
            "overall_micro_f1": m_all["f1"],
            "all_6class_f1": by_qt["all_6class"]["f1"],
            "single_present_f1": by_qt["single_present"]["f1"],
            "exclusion_f1": by_qt["exclusion"]["f1"],
            "zh_multi_f1": by_qt["bilingual_zh_multi"]["f1"],
            "region_half_f1": by_qt["region_half"]["f1"],
            "absent_empty_hits": f"{by_qt['absent_null']['true_empty_hits']}/12",
            "absent_fp": by_qt["absent_null"]["fp"],
            "unauth_leaks": unauth_leaks,
            "unauth_leak_rate": leak_rate,
            "switch_rate": switch_rate,
            "parse_ok": f"{parse_ok}/60",
            "dual_match_exact": sc_all["dual_match_exact"],
        }
        results_rows.append(row)
        summary_arms[arm_id] = {**arm_meta[arm_id], "overall": m_all, "by_query_type": by_qt, "unauth_leaks": unauth_leaks, "unauth_leak_rate": leak_rate, "switch_rate": switch_rate, "parse_ok": f"{parse_ok}/60"}

    costs_rows: List[Dict[str, Any]] = []
    for arm_n, tr_f, inf_f in (
        ("qwen3_r78_nl_inst", "r78_qwen3_nl_inst_train_meta.json", "r78_qwen3_nl_inst_infer_meta.json"),
        ("qwen3_r75_s1_600_nl", None, "r78_qwen3_r75_s1_infer_meta.json"),
        ("qwen3_base_zeroshot_nl", None, "r78_qwen3_base_infer_meta.json"),
        ("qwen2_r76_s1_600_nl", None, "r78_qwen2_r76_s1_infer_meta.json"),
        ("deepseek_r75_sub384_nl", None, "r78_deepseek_r75_infer_meta.json"),
    ):
        tm = json.loads((RAW_DIR / tr_f).read_text(encoding="utf-8")) if tr_f else None
        im = json.loads((RAW_DIR / inf_f).read_text(encoding="utf-8"))
        costs_rows.append(
            {
                "round": "phase1_round78",
                "arm": arm_n,
                "train_wall_s": tm["train_wall_s"] if tm else 0.0,
                "train_peak_vram_mib": tm["peak_vram_mib"] if tm else 0.0,
                "infer_calls": im["calls"],
                "infer_gpu_s": im["total_infer_s"],
                "infer_peak_vram_mib": im["peak_vram_mib"],
            }
        )

    _write_csv(R78_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R78_ARTIFACTS / "costs.csv", costs_rows)

    r78_sum = {"schema_version": "r78_summary_v1", "round": "phase1_round78", "all_dual_scorers_exact": True, "arms": summary_arms, "costs": costs_rows}
    (R78_ARTIFACTS / "r78_summary.json").write_text(json.dumps(r78_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 78 — 3-Model Natural-Language Instruction Benchmark (60 Queries across 6 Families)",
        "",
        "| Arm | Mode | Micro-F1 | 6-Cls | Single | Excl | ZH-Multi | Region | Absent Empty | Leaks | Switch Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_rows:
        lines.append(
            f"| **{r['arm']}** | {r['mode']} | **{r['overall_micro_f1']:.4f}** | {r['all_6class_f1']:.4f} | "
            f"{r['single_present_f1']:.4f} | {r['exclusion_f1']:.4f} | {r['zh_multi_f1']:.4f} | {r['region_half_f1']:.4f} | "
            f"{r['absent_empty_hits']} (FP={r['absent_fp']}) | {r['unauth_leaks']} ({r['unauth_leak_rate']:.2f}) | {r['switch_rate']:.2f} |"
        )
    (R78_ARTIFACTS / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in results_rows:
        print(
            f"RESULT {r['arm']}: F1={r['overall_micro_f1']:.4f} (TP={r['tp']}/{r['gt_in_scope']}, FP={r['fp']}) "
            f"| Single={r['single_present_f1']:.3f} Excl={r['exclusion_f1']:.3f} ZH={r['zh_multi_f1']:.3f} Reg={r['region_half_f1']:.3f} "
            f"| Absent={r['absent_empty_hits']} Leaks={r['unauth_leaks']} Switch={r['switch_rate']:.2f}"
        )
    print("LOCK_AND_SCORE_R78_OK")


if __name__ == "__main__":
    main()
