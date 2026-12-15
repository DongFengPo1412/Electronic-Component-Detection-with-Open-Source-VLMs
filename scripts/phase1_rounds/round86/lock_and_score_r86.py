"""Round 86 Pre-GT Lock & Unified 3-Track Dual-Scorer Evaluation:
1. Track A: Mobile Degradation Robustness (90 images, 5 conditions, 176 GT/cond) vs R79 baselines.
2. Track B: Zero-Shot Cross-Domain FPIC12 (12 windows, 189 GT) vs R82 baseline.
3. Track C: Direct 2-Stage VLM NL Re-Inference (60 queries, 251 GT) vs R78 direct S1 & R85 CPU-filter.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4  # noqa: E402

R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R78_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\sealed_r78_nl_eval_60_gt.json")
R79_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\sealed_r79_robust_90_gt.json")

R78_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round78-20261213\r78_summary.json")
R79_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round79-20261213\r79_summary.json")
R82_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round82-20261213\phase1_round82_score_report.json")

R86_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213")
R86_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round86-20261213")
INPUTS_DIR = R86_CACHE / "inputs"
RAW_DIR = R86_CACHE / "raw"

CONDITIONS = ("clean", "blur_sigma1_5", "jpeg_q25", "lowlight_glare", "perspective_tilt")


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


def _apply_stage2_map(
    proposals: List[Dict[str, Any]],
    calls_map: Dict[str, Dict[str, Any]],
    case_key: str,
    allowed_by_case: Dict[str, set] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in proposals:
        c = calls_map[p["crop_id"]]
        lbl = c["pred_label"]
        if lbl not in CANONICAL_SIX:
            continue
        cid_case = p[case_key]
        if allowed_by_case is not None and lbl not in allowed_by_case[cid_case]:
            continue
        grouped[cid_case].append(
            {"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"]}
        )
    return {k: same_class_nms(v, iou_thresh=0.50) for k, v in grouped.items()}


def main() -> None:
    R86_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    proto = json.loads((R86_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))

    rob_cases = json.loads(Path(proto["frozen_inputs"]["rob90_inputs"]["path"]).read_text(encoding="utf-8"))["cases"]
    fpic_wins = json.loads(Path(proto["frozen_inputs"]["fpic12_inputs"]["path"]).read_text(encoding="utf-8"))["windows"]
    nl_queries = json.loads(Path(proto["frozen_inputs"]["nl60_queries"]["path"]).read_text(encoding="utf-8"))["queries"]

    rob_s2_props = json.loads((INPUTS_DIR / "r86_rob90_rot4_inputs_only.json").read_text(encoding="utf-8"))["proposals"]
    fpic_s2_props = json.loads((INPUTS_DIR / "r86_fpic12_rot4_inputs_only.json").read_text(encoding="utf-8"))["proposals"]
    nl_s2_props = json.loads((INPUTS_DIR / "r86_nl60_rot4_inputs_only.json").read_text(encoding="utf-8"))["proposals"]

    rob_s1_p = RAW_DIR / "r86_rob90_s1_calls.jsonl"
    fpic_s1_p = RAW_DIR / "r86_fpic12_s1_calls.jsonl"
    rob_s2_p = RAW_DIR / "r86_rob90_s2_rot4_calls.jsonl"
    fpic_s2_p = RAW_DIR / "r86_fpic12_s2_rot4_calls.jsonl"
    nl_s2_p = RAW_DIR / "r86_nl60_s2_rot4_calls.jsonl"

    rob_s1_rows = _read_jsonl(rob_s1_p)
    fpic_s1_rows = _read_jsonl(fpic_s1_p)
    rob_s2_rows = _read_jsonl(rob_s2_p)
    fpic_s2_rows = _read_jsonl(fpic_s2_p)
    nl_s2_rows = _read_jsonl(nl_s2_p)
    assert len(rob_s1_rows) == 90 and len(fpic_s1_rows) == 12

    # Build all arm maps strictly GT-free
    rob_s1_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in rob_s2_props:
        rob_s1_map[p["case_id"]].append({"label": p["orig_label"], "bbox": p["bbox"], "score": 1.0})
    rob_s1_map = {k: same_class_nms(v, iou_thresh=0.50) for k, v in rob_s1_map.items()}
    rob_v4_1v_map = _apply_stage2_map(rob_s2_props, {r["crop_id"]: r for r in rob_s2_rows if r["view"] == "orig"}, "case_id")
    rob_v4_rot4_map = _apply_stage2_map(rob_s2_props, _aggregate_rot4(rob_s2_rows), "case_id")

    fpic_v4_1v_map = _apply_stage2_map(fpic_s2_props, {r["crop_id"]: r for r in fpic_s2_rows if r["view"] == "orig"}, "case_id")
    fpic_v4_rot4_map = _apply_stage2_map(fpic_s2_props, _aggregate_rot4(fpic_s2_rows), "case_id")

    nl_rot4_agg = _aggregate_rot4(nl_s2_rows)
    allowed_by_qid = {q["query_id"]: set(q["allowed_classes"]) for q in nl_queries}
    nl_pure_map = _apply_stage2_map(nl_s2_props, nl_rot4_agg, "query_id", allowed_by_case=None)
    nl_scoped_map = _apply_stage2_map(nl_s2_props, nl_rot4_agg, "query_id", allowed_by_case=allowed_by_qid)

    pred_records: List[Dict[str, Any]] = []
    for arm_id, m in (("qwen3_r86_rob_nf4_s1", rob_s1_map), ("qwen3_r86_rob_nf4_v4_1v", rob_v4_1v_map), ("qwen3_r86_rob_nf4_v4_rot4", rob_v4_rot4_map)):
        for c in rob_cases:
            pred_records.append({"arm": arm_id, "track": "rob90", "case_id": c["case_id"], "condition": c["condition"], "predictions": m.get(c["case_id"], [])})
    for arm_id, m in (("qwen3_r86_fpic12_nf4_v4_1v", fpic_v4_1v_map), ("qwen3_r86_fpic12_nf4_v4_rot4", fpic_v4_rot4_map)):
        for w in fpic_wins:
            pred_records.append({"arm": arm_id, "track": "fpic12", "case_id": w["case_id"], "subset": w["subset"], "predictions": m.get(w["case_id"], [])})
    for arm_id, m in (("qwen3_r86_nl_2stage_pure", nl_pure_map), ("qwen3_r86_nl_2stage_scoped", nl_scoped_map)):
        for q in nl_queries:
            pred_records.append({"arm": arm_id, "track": "nl60", "case_id": q["query_id"], "query_type": q["query_type"], "predictions": m.get(q["query_id"], [])})

    calls_out = R86_ARTIFACTS / "calls.jsonl"
    preds_out = R86_ARTIFACTS / "predictions.jsonl"
    all_calls = rob_s1_rows + fpic_s1_rows + rob_s2_rows + fpic_s2_rows + nl_s2_rows
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_files = {
        "r86_rob90_s1_calls.jsonl": rob_s1_p, "r86_fpic12_s1_calls.jsonl": fpic_s1_p,
        "r86_rob90_s2_rot4_calls.jsonl": rob_s2_p, "r86_fpic12_s2_rot4_calls.jsonl": fpic_s2_p,
        "r86_nl60_s2_rot4_calls.jsonl": nl_s2_p, "calls.jsonl": calls_out, "predictions.jsonl": preds_out,
    }
    lock_doc = {
        "schema_version": "r86_pre_gt_lock_v1", "round": "phase1_round86",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False, "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in lock_files.items()},
    }
    (R86_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock verification
    results_rows: List[Dict[str, Any]] = []

    # Track A: Rob90
    rob_gt_raw = json.loads(R79_SEALED_GT.read_text(encoding="utf-8"))["gt_by_case"]
    rob_gt_map = {cid: {"width": 768, "height": 768, "boxes": g["boxes"], "ignore": []} for cid, g in rob_gt_raw.items()}
    rob_summary: Dict[str, Any] = {}
    for arm_id, cmap in (("qwen3_r86_rob_nf4_s1", rob_s1_map), ("qwen3_r86_rob_nf4_v4_1v", rob_v4_1v_map), ("qwen3_r86_rob_nf4_v4_rot4", rob_v4_rot4_map)):
        rob_summary[arm_id] = {}
        clean_f1 = None
        for cond in CONDITIONS:
            cids = [c["case_id"] for c in rob_cases if c["condition"] == cond]
            recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
            sc = score_records_dual(recs, {cid: rob_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            m = sc["engine_b_cleanroom"]
            if cond == "clean":
                clean_f1 = m["f1"]
            ret = round(m["f1"] / clean_f1, 4) if (clean_f1 and clean_f1 > 0) else 0.0
            rob_summary[arm_id][cond] = {**m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "retention_vs_clean": ret}
            results_rows.append({"round": "phase1_round86", "track": "rob90", "split": cond, "arm": arm_id, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # Track B: FPIC12
    fpic_raw = {**json.loads(R5_GT.read_text(encoding="utf-8")), **json.loads(R6_GT.read_text(encoding="utf-8"))}
    fpic_all_ids = tuple(w["case_id"] for w in fpic_wins)
    nat6_ids = tuple(w["case_id"] for w in fpic_wins if w["subset"] == "nat6")
    ext6_ids = tuple(w["case_id"] for w in fpic_wins if w["subset"] == "extra6")
    fpic_gt_map = {}
    for cid in fpic_all_ids:
        en = fpic_raw[cid]
        assert en["family"] not in FORBIDDEN_SEALED_BOARDS
        fpic_gt_map[cid] = {"width": 768, "height": 768, "boxes": [{"id": b.get("id", i + 1), "label": b["label"], "bbox_xyxy": b["bbox_xyxy"]} for i, b in enumerate(en["boxes"])], "ignore": en.get("ignore", [])}

    fpic_summary: Dict[str, Any] = {}
    for arm_id, cmap in (("qwen3_r86_fpic12_nf4_v4_1v", fpic_v4_1v_map), ("qwen3_r86_fpic12_nf4_v4_rot4", fpic_v4_rot4_map)):
        fpic_summary[arm_id] = {}
        side_recs = {cid: {"predictions": cmap.get(cid, [])} for cid in fpic_all_ids}
        for sp_n, cids in (("fpic12_189gt", fpic_all_ids), ("nat6", nat6_ids), ("extra6", ext6_ids)):
            recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
            sc = score_records_dual(recs, {cid: fpic_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            ap = evaluate_coco_ap(side_recs, fpic_gt_map, cids, score_key="score")
            m = sc["micro_iou50"] if "micro_iou50" in sc else sc["engine_b_cleanroom"]
            fpic_summary[arm_id][sp_n] = {"micro_iou50": m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": sc["per_class"], "coco_ap": ap}
            results_rows.append({"round": "phase1_round86", "track": "fpic12", "split": sp_n, "arm": arm_id, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # Track C: NL60
    sealed_nl = json.loads(R78_SEALED_GT.read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    nl_summary: Dict[str, Any] = {}
    q1_preds_ref = None
    for arm_id, cmap in (("qwen3_r86_nl_2stage_pure", nl_pure_map), ("qwen3_r86_nl_2stage_scoped", nl_scoped_map)):
        recs = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in nl_queries]
        sc = score_records_dual(recs, nl_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True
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
                if (p["label"] not in allowed) or (not in_region_768(p["bbox"], q["region_half"])) or any(cleanroom_box_iou(p["bbox"], og["bbox_xyxy"]) >= 0.50 for og in out_gts):
                    unauth_leaks += 1
        abs_qs = [q for q in nl_queries if q["query_type"] == "absent_null"]
        te = sum(1 for q in abs_qs if len(cmap.get(q["query_id"], [])) == 0)
        m = sc["engine_b_cleanroom"]
        nl_summary[arm_id] = {"overall": m, "unauth_leaks": unauth_leaks, "switch_rate": round(switched / max(1, non_base_n), 4), "absent_empty": f"{te}/12"}
        results_rows.append({"round": "phase1_round86", "track": "nl60", "split": "nl_60q_251gt", "arm": arm_id, "gt_total": 251, **m, "macro_f1_6cls": None, "dual_match_exact": True})

    s1_meta = json.loads((RAW_DIR / "r86_s1_rob90_fpic12_meta.json").read_text(encoding="utf-8"))
    s2_meta = json.loads((RAW_DIR / "r86_s2_all_rot4_meta.json").read_text(encoding="utf-8"))
    costs_rows = [
        {"phase": "rob90_s1_nf4", "calls": 90, "wall_s": s1_meta["rob_infer_s"], "peak_vram_mib": s1_meta["peak_vram_mib"]},
        {"phase": "rob90_s2_rot4", "calls": s2_meta["rob90_calls"], "wall_s": s2_meta["rob90_infer_s"], "peak_vram_mib": s2_meta["peak_vram_mib"]},
        {"phase": "fpic12_s1_nf4", "calls": 12, "wall_s": s1_meta["fpic_infer_s"], "peak_vram_mib": s1_meta["peak_vram_mib"]},
        {"phase": "fpic12_s2_rot4", "calls": s2_meta["fpic12_calls"], "wall_s": s2_meta["fpic12_infer_s"], "peak_vram_mib": s2_meta["peak_vram_mib"]},
        {"phase": "nl60_s2_rot4", "calls": s2_meta["nl60_calls"], "wall_s": s2_meta["nl60_infer_s"], "peak_vram_mib": s2_meta["peak_vram_mib"]},
    ]
    _write_csv(R86_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R86_ARTIFACTS / "costs.csv", costs_rows)

    r78_sum = json.loads(R78_SUMMARY.read_text(encoding="utf-8"))
    r79_sum = json.loads(R79_SUMMARY.read_text(encoding="utf-8"))
    r82_rep = json.loads(R82_REPORT.read_text(encoding="utf-8"))

    report = {
        "schema_version": "r86_score_report_v1",
        "round": "phase1_round86",
        "all_dual_scorers_exact": True,
        "track_a_rob90": rob_summary,
        "track_b_fpic12": fpic_summary,
        "track_c_nl60": nl_summary,
        "baselines": {
            "r79_rob_q3": r79_sum["robustness"]["qwen3_s1_600_crop7v3_pure"],
            "r82_fpic12_q3": r82_rep["splits"]["qwen3_r82_fpic12_cross"]["fpic12_189gt"],
            "r78_nl_inst": r78_sum["arms"]["qwen3_r78_nl_inst"],
        },
        "costs": costs_rows,
    }
    (R86_ARTIFACTS / "phase1_round86_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    r79_b = r79_sum["robustness"]["qwen3_s1_600_crop7v3_pure"]
    r86_rob = rob_summary["qwen3_r86_rob_nf4_v4_rot4"]
    fp_r4 = fpic_summary["qwen3_r86_fpic12_nf4_v4_rot4"]["fpic12_189gt"]
    fp_r82 = r82_rep["splits"]["qwen3_r82_fpic12_cross"]["fpic12_189gt"]
    lines = [
        "# Phase 1 Round 86 — Unified Final-Candidate Stress Verification (`NF4-LLM+BF16-Vis S1-b4 + Crop7-v4 Rot4-TTA`)",
        "",
        "## 1. Track A: Mobile Degradation Robustness (`90` unseen tiles, `176 GT/cond`)",
        "",
        "| Arm | Clean | Blur (s=1.5) | JPEG-q25 | LowLight+Glare | Perspective |",
        "|---|---:|---:|---:|---:|---:|",
        f"| R79 `qwen3_s1_600 + crop7_v3` | {r79_b['clean']['f1']:.4f} | {r79_b['blur_sigma1_5']['f1']:.4f} ({r79_b['blur_sigma1_5']['retention_vs_clean']:.2f}x) | {r79_b['jpeg_q25']['f1']:.4f} ({r79_b['jpeg_q25']['retention_vs_clean']:.2f}x) | {r79_b['lowlight_glare']['f1']:.4f} ({r79_b['lowlight_glare']['retention_vs_clean']:.2f}x) | {r79_b['perspective_tilt']['f1']:.4f} ({r79_b['perspective_tilt']['retention_vs_clean']:.2f}x) |",
        f"| **R86 `NF4-b4 + Crop7-v4 Rot4`** | **{r86_rob['clean']['f1']:.4f}** | **{r86_rob['blur_sigma1_5']['f1']:.4f} ({r86_rob['blur_sigma1_5']['retention_vs_clean']:.2f}x)** | **{r86_rob['jpeg_q25']['f1']:.4f} ({r86_rob['jpeg_q25']['retention_vs_clean']:.2f}x)** | **{r86_rob['lowlight_glare']['f1']:.4f} ({r86_rob['lowlight_glare']['retention_vs_clean']:.2f}x)** | **{r86_rob['perspective_tilt']['f1']:.4f} ({r86_rob['perspective_tilt']['retention_vs_clean']:.2f}x)** |",
        "",
        "## 2. Track B: Zero-Shot Cross-Domain `FPIC12` (`189` GT, 0 FPIC train)",
        "",
        "| Arm | TP/189 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| R82 BF16 S1 + `v4 1v` | {fp_r82['micro_iou50']['tp']} | {fp_r82['micro_iou50']['fp']} | {fp_r82['micro_iou50']['f1']:.4f} | {fp_r82['macro_f1']:.4f} | {fp_r82['coco_ap']['micro_AP50']:.4f} | ind:{fp_r82['per_class']['inductor']['tp']}/3, dio:{fp_r82['per_class']['diode']['tp']}/6, tra:{fp_r82['per_class']['transistor']['tp']}/8 |",
        f"| **R86 `NF4-b4 + Crop7-v4 Rot4`** | **{fp_r4['micro_iou50']['tp']}** | {fp_r4['micro_iou50']['fp']} | **{fp_r4['micro_iou50']['f1']:.4f}** | **{fp_r4['macro_f1']:.4f}** | **{fp_r4['coco_ap']['micro_AP50']:.4f}** | **ind:{fp_r4['per_class']['inductor']['tp']}/3, dio:{fp_r4['per_class']['diode']['tp']}/6, tra:{fp_r4['per_class']['transistor']['tp']}/8** |",
        "",
        "## 3. Track C: Direct 2-Stage VLM NL Re-Inference (`60` Queries, `251` GT)",
        "",
        "| Arm | TP/251 | FP | Micro-F1 | Unauth Leaks | Absent Empty |",
        "|---|---:|---:|---:|---:|---:|",
        f"| R78 Direct S1 `nl_inst` | {r78_sum['arms']['qwen3_r78_nl_inst']['overall']['tp']} | {r78_sum['arms']['qwen3_r78_nl_inst']['overall']['fp']} | {r78_sum['arms']['qwen3_r78_nl_inst']['overall']['f1']:.4f} | {r78_sum['arms']['qwen3_r78_nl_inst']['unauth_leaks']} | 12/12 |",
        f"| **R86 Direct S1 + Stage-2 (`pure`)** | **{nl_summary['qwen3_r86_nl_2stage_pure']['overall']['tp']}** | {nl_summary['qwen3_r86_nl_2stage_pure']['overall']['fp']} | **{nl_summary['qwen3_r86_nl_2stage_pure']['overall']['f1']:.4f}** | {nl_summary['qwen3_r86_nl_2stage_pure']['unauth_leaks']} | {nl_summary['qwen3_r86_nl_2stage_pure']['absent_empty']} |",
        f"| **R86 Direct S1 + Stage-2 (`scoped`)** | **{nl_summary['qwen3_r86_nl_2stage_scoped']['overall']['tp']}** | {nl_summary['qwen3_r86_nl_2stage_scoped']['overall']['fp']} | **{nl_summary['qwen3_r86_nl_2stage_scoped']['overall']['f1']:.4f}** | {nl_summary['qwen3_r86_nl_2stage_scoped']['unauth_leaks']} | {nl_summary['qwen3_r86_nl_2stage_scoped']['absent_empty']} |",
    ]
    (R86_ARTIFACTS / "phase1_round86_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"R86_ROB clean={r86_rob['clean']['f1']:.4f} blur={r86_rob['blur_sigma1_5']['f1']:.4f} jpeg={r86_rob['jpeg_q25']['f1']:.4f} lowlight={r86_rob['lowlight_glare']['f1']:.4f} persp={r86_rob['perspective_tilt']['f1']:.4f}")
    print(f"R86_FPIC12 TP={fp_r4['micro_iou50']['tp']}/189 FP={fp_r4['micro_iou50']['fp']} MicroF1={fp_r4['micro_iou50']['f1']:.4f} MacroF1={fp_r4['macro_f1']:.4f} AP50={fp_r4['coco_ap']['micro_AP50']:.4f}")
    print(f"R86_NL_PURE F1={nl_summary['qwen3_r86_nl_2stage_pure']['overall']['f1']:.4f} leaks={nl_summary['qwen3_r86_nl_2stage_pure']['unauth_leaks']} | SCOPED F1={nl_summary['qwen3_r86_nl_2stage_scoped']['overall']['f1']:.4f} leaks={nl_summary['qwen3_r86_nl_2stage_scoped']['unauth_leaks']}")
    print("LOCK_AND_SCORE_R86_OK")


if __name__ == "__main__":
    main()
