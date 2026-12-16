"""Round 98 Step 4a: Pre-GT Lock & Dual-Scorer Evaluation across all 3 generalization suites:
  1) FPIC12 (189 GT, zero FPIC training): v8_wide Rot4 & v6+v8_wide 8v vs R89 v6
  2) NL60 (251 GT): Qwen3 v8_wide & v6+v8_wide (Direct Pure, Direct Scoped, Path F CPU) + Qwen2 R96 (Union_v7, Union_v467 CPU)
  3) Rob90 (5 conditions x 176 GT): v8_wide Rot4 & v6+v8_wide 8v vs R89 v6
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
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R86_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\scripts")
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R86_SCRIPTS, R87_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS  # noqa: E402
from dual_scorers_r68 import cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768, project_board_preds_to_tile_filtered  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4  # noqa: E402
from lock_and_score_r86 import _apply_stage2_map  # noqa: E402
from lock_and_score_r87 import _apply_fpic_or_nl_stage2, _blend_rot4  # noqa: E402

R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R78_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\sealed_r78_nl_eval_60_gt.json")
R79_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\sealed_r79_robust_90_gt.json")

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R86_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\inputs\r86_rob90_rot4_inputs_only.json")
R87_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_fpic12_bf16_rot4_inputs_only.json")
R87_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_nl60_v2_rot4_inputs_only.json")

R89_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213\raw")
R96_U7_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213\preds\qwen2_r96_union_v7_rot4.jsonl")
R96_U467_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213\preds\qwen2_r96_union_v4v6v7_12v.jsonl")
R97_6FAM_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213\preds\qwen3_r97_v6s101_v8wide_8v.jsonl")

R98_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round98-20261213")
R98_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213")
RAW_DIR = R98_CACHE / "raw"

CONDITIONS = ("clean", "blur_sigma1_5", "jpeg_q25", "lowlight_glare", "perspective_tilt")


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_6side(p: Path) -> Dict[str, List[Dict[str, Any]]]:
    out = {r["sample_id"]: r["predictions"] for r in _read_jsonl(p)}
    assert len(out) == 6
    return out


def _weak_str(pc: Dict[str, Any]) -> str:
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    R98_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R98_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Build GT-free predictions & Pre-GT Lock ==============
    rob_cases = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))["cases"]
    rob_props = json.loads(R86_ROB_IN.read_text(encoding="utf-8"))["proposals"]
    rob_v8_p = RAW_DIR / "r98_v8_rob90_rot4_calls.jsonl"
    rob_v8_rows = _read_jsonl(rob_v8_p)
    assert len(rob_v8_rows) == 2992
    rob_v6_agg = _aggregate_rot4(_read_jsonl(R89_RAW / "r89_v6_rob90_rot4_calls.jsonl"))
    rob_v8_agg = _aggregate_rot4(rob_v8_rows)
    rob_v6v8_agg = _blend_rot4([(rob_v6_agg, 0.5), (rob_v8_agg, 0.5)], [p["crop_id"] for p in rob_props])
    rob_arms = {
        "qwen3_r98_v8_wide_rob90": _apply_stage2_map(rob_props, rob_v8_agg, "case_id"),
        "qwen3_r98_v6_v8wide_rob90_8v": _apply_stage2_map(rob_props, rob_v6v8_agg, "case_id"),
        "ref_r89_v6_rob90": _apply_stage2_map(rob_props, rob_v6_agg, "case_id"),
    }

    fpic_wins = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]
    fpic_props = json.loads(R87_FPIC_IN.read_text(encoding="utf-8"))["proposals"]
    fpic_v8_p = RAW_DIR / "r98_v8_fpic12_rot4_calls.jsonl"
    fpic_v8_rows = _read_jsonl(fpic_v8_p)
    assert len(fpic_v8_rows) == 644
    fpic_v6_agg = _aggregate_rot4(_read_jsonl(R89_RAW / "r89_v6_fpic12_bf16_rot4_calls.jsonl"))
    fpic_v8_agg = _aggregate_rot4(fpic_v8_rows)
    fpic_v6v8_agg = _blend_rot4([(fpic_v6_agg, 0.5), (fpic_v8_agg, 0.5)], [p["crop_id"] for p in fpic_props])
    fpic_arms = {
        "qwen3_r98_v8_wide_fpic12": _apply_fpic_or_nl_stage2(fpic_props, fpic_v8_agg, "case_id"),
        "qwen3_r98_v6_v8wide_fpic12_8v": _apply_fpic_or_nl_stage2(fpic_props, fpic_v6v8_agg, "case_id"),
        "ref_r89_v6_fpic12": _apply_fpic_or_nl_stage2(fpic_props, fpic_v6_agg, "case_id"),
    }

    nl_queries = json.loads(R78_NL_IN.read_text(encoding="utf-8"))["queries"]
    nl_props = json.loads(R87_NL_IN.read_text(encoding="utf-8"))["proposals"]
    nl_v8_p = RAW_DIR / "r98_v8_nl60_rot4_calls.jsonl"
    nl_v8_rows = _read_jsonl(nl_v8_p)
    assert len(nl_v8_rows) == 884
    nl_v6_agg = _aggregate_rot4(_read_jsonl(R89_RAW / "r89_v6_nl60_v2_rot4_calls.jsonl"))
    nl_v8_agg = _aggregate_rot4(nl_v8_rows)
    nl_v6v8_agg = _blend_rot4([(nl_v6_agg, 0.5), (nl_v8_agg, 0.5)], [p["crop_id"] for p in nl_props])
    allowed_by_qid = {q["query_id"]: set(q["allowed_classes"]) for q in nl_queries}
    region_by_qid = {q["query_id"]: q["region_half"] for q in nl_queries}

    def _cpu_nl(by_side: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
        m: Dict[str, List[Dict[str, Any]]] = {}
        for q in nl_queries:
            proj = project_board_preds_to_tile_filtered(by_side[q["side_id"]], TileSpec(**q["tile_spec"]), allowed_classes=q["allowed_classes"], region_half=q["region_half"])
            m[q["query_id"]] = [{"label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0)} for p in proj]
        return m

    nl_arms = {
        "qwen3_r98_v8_wide_nl_pure": _apply_fpic_or_nl_stage2(nl_props, nl_v8_agg, "query_id"),
        "qwen3_r98_v8_wide_nl_scoped": _apply_fpic_or_nl_stage2(nl_props, nl_v8_agg, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid),
        "qwen3_r98_v6_v8wide_nl_pure": _apply_fpic_or_nl_stage2(nl_props, nl_v6v8_agg, "query_id"),
        "qwen3_r98_v6_v8wide_nl_scoped": _apply_fpic_or_nl_stage2(nl_props, nl_v6v8_agg, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid),
        "qwen3_r98_v6_v8wide_nl_cpu": _cpu_nl(_load_6side(R97_6FAM_PREDS)),
        "qwen2_r98_union_v7_nl_cpu": _cpu_nl(_load_6side(R96_U7_PREDS)),
        "qwen2_r98_union_v4v6v7_nl_cpu": _cpu_nl(_load_6side(R96_U467_PREDS)),
    }

    all_pred_rows: List[Dict[str, Any]] = []
    lock_files: Dict[str, Path] = {
        "r98_v8_fpic12_rot4_calls.jsonl": fpic_v8_p,
        "r98_v8_nl60_rot4_calls.jsonl": nl_v8_p,
        "r98_v8_rob90_rot4_calls.jsonl": rob_v8_p,
    }

    def _save_arm(fname: str, rows: List[Dict[str, Any]]) -> None:
        p = preds_dir / fname
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    for aid, m in rob_arms.items():
        if not aid.startswith("ref_"):
            _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "rob90", "case_id": c["case_id"], "condition": c["condition"], "predictions": m.get(c["case_id"], [])} for c in rob_cases])
    for aid, m in fpic_arms.items():
        if not aid.startswith("ref_"):
            _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "fpic12", "case_id": w["case_id"], "subset": w["subset"], "predictions": m.get(w["case_id"], [])} for w in fpic_wins])
    for aid, m in nl_arms.items():
        _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "nl60", "case_id": q["query_id"], "query_type": q["query_type"], "predictions": m.get(q["query_id"], [])} for q in nl_queries])

    all_calls = fpic_v8_rows + nl_v8_rows + rob_v8_rows
    calls_out = R98_ARTIFACTS / "calls.jsonl"
    preds_out = R98_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r98_pre_gt_lock_v1", "round": "phase1_round98",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R98_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open GT strictly AFTER lock verification ==============
    results_rows: List[Dict[str, Any]] = []

    # 1. FPIC12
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
    for aid, cmap in fpic_arms.items():
        fpic_summary[aid] = {}
        side_recs = {cid: {"predictions": cmap.get(cid, [])} for cid in fpic_all_ids}
        for sp_n, cids in (("fpic12_189gt", fpic_all_ids), ("nat6", nat6_ids), ("extra6", ext6_ids)):
            recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
            sc = score_records_dual(recs, {cid: fpic_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            ap = evaluate_coco_ap(side_recs, fpic_gt_map, cids, score_key="score")
            m = sc["engine_b_cleanroom"]
            fpic_summary[aid][sp_n] = {"micro_iou50": m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": sc["per_class"], "coco_ap": ap}
            if not aid.startswith("ref_"):
                results_rows.append({"round": "phase1_round98", "track": "fpic12", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # 2. NL60
    sealed_nl = json.loads(R78_SEALED_GT.read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    nl_summary: Dict[str, Any] = {}
    for aid, cmap in nl_arms.items():
        recs = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in nl_queries]
        sc = score_records_dual(recs, nl_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True
        by_qt: Dict[str, Any] = {}
        for qt in ("all_6class", "single_present", "absent_null", "exclusion", "bilingual_zh_multi", "region_half"):
            qt_qs = [q for q in nl_queries if q["query_type"] == qt]
            if qt == "absent_null":
                te = sum(1 for q in qt_qs if len(cmap.get(q["query_id"], [])) == 0)
                by_qt[qt] = {"queries": len(qt_qs), "gt_total": 0, "true_empty_hits": te, "fp": sum(len(cmap.get(q["query_id"], [])) for q in qt_qs)}
            else:
                q_recs = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in qt_qs]
                q_sc = score_records_dual(q_recs, {q["query_id"]: nl_gt_map[q["query_id"]] for q in qt_qs}, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
                assert q_sc["dual_match_exact"] is True
                by_qt[qt] = {"queries": len(qt_qs), "gt_total": q_sc["gt_total"], **q_sc["engine_b_cleanroom"]}
        q1_sig = {q["tile_key"]: box_sig(cmap.get(q["query_id"], [])) for q in nl_queries if q["query_type"] == "all_6class"}
        unauth_leaks = switched = non_base_n = 0
        for q in nl_queries:
            if q["query_type"] == "all_6class":
                continue
            non_base_n += 1
            pq = cmap.get(q["query_id"], [])
            if box_sig(pq) != q1_sig[q["tile_key"]]:
                switched += 1
            allowed = set(q["allowed_classes"])
            out_gts = sealed_nl[q["query_id"]]["out_of_scope_gt"]
            for p in pq:
                if (p["label"] not in allowed) or (not in_region_768(p["bbox"], q["region_half"])) or any(cleanroom_box_iou(p["bbox"], og["bbox_xyxy"]) >= 0.50 for og in out_gts):
                    unauth_leaks += 1
        m = sc["engine_b_cleanroom"]
        nl_summary[aid] = {"overall": m, "by_query_type": by_qt, "unauth_leaks": unauth_leaks, "switch_rate": round(switched / max(1, non_base_n), 4), "absent_empty": f"{by_qt['absent_null']['true_empty_hits']}/12"}
        results_rows.append({"round": "phase1_round98", "track": "nl60", "split": "nl_60q_251gt", "arm": aid, "gt_total": 251, **m, "macro_f1_6cls": None, "dual_match_exact": True})

    # 3. Rob90
    rob_gt_raw = json.loads(R79_SEALED_GT.read_text(encoding="utf-8"))["gt_by_case"]
    rob_gt_map = {cid: {"width": 768, "height": 768, "boxes": g["boxes"], "ignore": []} for cid, g in rob_gt_raw.items()}
    rob_summary: Dict[str, Any] = {}
    for aid, cmap in rob_arms.items():
        rob_summary[aid] = {}
        clean_f1 = None
        f1s = []
        for cond in CONDITIONS:
            cids = [c["case_id"] for c in rob_cases if c["condition"] == cond]
            recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
            sc = score_records_dual(recs, {cid: rob_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            m = sc["engine_b_cleanroom"]
            if cond == "clean":
                clean_f1 = m["f1"]
            ret = round(m["f1"] / clean_f1, 4) if (clean_f1 and clean_f1 > 0) else 0.0
            rob_summary[aid][cond] = {**m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "retention_vs_clean": ret}
            f1s.append(m["f1"])
            if not aid.startswith("ref_"):
                results_rows.append({"round": "phase1_round98", "track": "rob90", "split": cond, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        rob_summary[aid]["mean_5cond_f1"] = round(sum(f1s) / 5.0, 6)

    def _mcost(name: str, phase: str) -> Dict[str, Any]:
        m = json.loads((RAW_DIR / name).read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls"), "wall_s": m.get("total_infer_s"), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost("r98_v8_fpic12_meta.json", "qwen3_r98_v8_wide_fpic12"),
        _mcost("r98_v8_nl60_meta.json", "qwen3_r98_v8_wide_nl60"),
        _mcost("r98_v8_rob90_meta.json", "qwen3_r98_v8_wide_rob90"),
    ]
    _write_csv(R98_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R98_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r98_score_report_v1", "round": "phase1_round98", "all_dual_scorers_exact": True,
        "fpic12": fpic_summary, "nl60": nl_summary, "rob90": rob_summary, "costs": costs_rows,
    }
    (R98_ARTIFACTS / "phase1_round98_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    lines = [
        "# Phase 1 Round 98 — `Qwen3-VL-2B` R97 Champion (`Crop7-v8 Wide`) External Generalization & `Qwen2 R96` `NL60` Update",
        "",
        "## 1. Cross-Domain Zero-Shot `FPIC12` (`189 GT`, Zero FPIC Training)",
        "| Arm | Micro-F1 (TP/FP) | Macro-F1 | AP50 | `nat6` | `extra6` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for aid in ("ref_r89_v6_fpic12", "qwen3_r98_v8_wide_fpic12", "qwen3_r98_v6_v8wide_fpic12_8v"):
        d = fpic_summary[aid]["fpic12_189gt"]
        m = d["micro_iou50"]
        n6 = fpic_summary[aid]["nat6"]["micro_iou50"]["f1"]
        e6 = fpic_summary[aid]["extra6"]["micro_iou50"]["f1"]
        lines.append(f"| `{aid}` | **{m['f1']:.4f}** ({m['tp']}/{m['fp']}) | **{d['macro_f1']:.4f}** | {d['coco_ap']['micro_AP50']:.4f} | {n6:.4f} | {e6:.4f} | `{_weak_str(d['per_class'])}` |")

    lines.extend(["", "## 2. Natural-Language 60-Query `NL60` (`251` in-scope GT)", "| Arm | Micro-F1 | TP/FP | Leaks | Absent Empty | `single` / `multi` / `excl` / `region` |", "|---|---:|---|---:|---|---|"])
    for aid, d in nl_summary.items():
        o = d["overall"]
        q = d["by_query_type"]
        qt_s = f"{q['single_present']['f1']:.4f} / {q['bilingual_zh_multi']['f1']:.4f} / {q['exclusion']['f1']:.4f} / {q['region_half']['f1']:.4f}"
        lines.append(f"| `{aid}` | **{o['f1']:.4f}** | {o['tp']}/{o['fp']} | {d['unauth_leaks']} | {d['absent_empty']} | {qt_s} |")

    lines.extend(["", "## 3. Mobile Degradation Stress `Rob90` (`5 x 176 GT`)", "| Arm | Clean | Blur | JPEG-q25 | LowLight | Persp | Mean-5 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for aid in ("ref_r89_v6_rob90", "qwen3_r98_v8_wide_rob90", "qwen3_r98_v6_v8wide_rob90_8v"):
        r = rob_summary[aid]
        lines.append(f"| `{aid}` | {r['clean']['f1']:.4f} | {r['blur_sigma1_5']['f1']:.4f} | {r['jpeg_q25']['f1']:.4f} | {r['lowlight_glare']['f1']:.4f} | {r['perspective_tilt']['f1']:.4f} | **{r['mean_5cond_f1']:.4f}** |")

    (R98_ARTIFACTS / "phase1_round98_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fp8 = fpic_summary["qwen3_r98_v6_v8wide_fpic12_8v"]["fpic12_189gt"]
    nl8s = nl_summary["qwen3_r98_v6_v8wide_nl_scoped"]
    nl8c = nl_summary["qwen3_r98_v6_v8wide_nl_cpu"]
    q2nc = nl_summary["qwen2_r98_union_v4v6v7_nl_cpu"]
    rb8 = rob_summary["qwen3_r98_v6_v8wide_rob90_8v"]
    (R98_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **fpic12_v6_v8_8v**: Micro-F1={fp8['micro_iou50']['f1']:.4f}, Macro-F1={fp8['macro_f1']:.4f}",
            f"- **nl60_v6v8_scoped / cpu**: {nl8s['overall']['f1']:.4f} (leaks={nl8s['unauth_leaks']}) / {nl8c['overall']['f1']:.4f}",
            f"- **nl60_q2_r96_cpu**: {q2nc['overall']['f1']:.4f} (leaks={q2nc['unauth_leaks']})",
            f"- **rob90_v6_v8_8v**: mean_5cond={rb8['mean_5cond_f1']:.4f} (jpeg={rb8['jpeg_q25']['f1']:.4f})",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R98_FPIC12 v8={fpic_summary['qwen3_r98_v8_wide_fpic12']['fpic12_189gt']['micro_iou50']['f1']:.4f} v6v8={fp8['micro_iou50']['f1']:.4f}")
    print(f"R98_NL60 q3_scoped={nl8s['overall']['f1']:.4f} q3_cpu={nl8c['overall']['f1']:.4f} q2_cpu={q2nc['overall']['f1']:.4f}")
    print(f"R98_ROB90 ref={rob_summary['ref_r89_v6_rob90']['mean_5cond_f1']:.4f} v8={rob_summary['qwen3_r98_v8_wide_rob90']['mean_5cond_f1']:.4f} v6v8={rb8['mean_5cond_f1']:.4f}")
    print("LOCK_AND_SCORE_R98_OK")


if __name__ == "__main__":
    main()
