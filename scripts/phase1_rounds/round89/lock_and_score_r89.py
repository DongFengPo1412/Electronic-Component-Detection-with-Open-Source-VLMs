"""Round 89 Pre-GT Lock & Dual-Scorer Evaluation:
- Track A: Validate R88 Crop7-v6 Rot4-TTA across Rob90 (176 GT/cond), FPIC12 BF16 (189 GT),
  NL60 v2 (251 GT, 2-stage + CPU-filter), plus 10,000-resample Paired Family Bootstrap CI vs R83/R84/R85/R87.
- Track B: Score Qwen2 2x2 Zoomed 448px Sub-Tile experiment on s20_front (111 GT) with size-bucket geometry recall
  vs R81/R85 native T768 Qwen2.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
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

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec, same_class_nms  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768, project_board_preds_to_tile_filtered  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4  # noqa: E402
from lock_and_score_r86 import _apply_stage2_map  # noqa: E402
from lock_and_score_r87 import _apply_fpic_or_nl_stage2, _paired_family_stats  # noqa: E402

R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R78_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\sealed_r78_nl_eval_60_gt.json")
R79_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\sealed_r79_robust_90_gt.json")

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R86_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\inputs\r86_rob90_rot4_inputs_only.json")
R87_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_fpic12_bf16_rot4_inputs_only.json")
R87_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_nl60_v2_rot4_inputs_only.json")

R83_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213\predictions.jsonl")
R84_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213\predictions.jsonl")
R85_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213\predictions.jsonl")
R87_V6_BASE_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213\preds\qwen3_r87_v4_3seed_rot4_ens.jsonl")
R88_V6_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\preds\qwen3_r88_v6_rot4.jsonl")
R81_Q2_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213\predictions.jsonl")

R89_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213")
R89_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213")
RAW_DIR = R89_CACHE / "raw"
INPUTS_DIR = R89_CACHE / "inputs"

CONDITIONS = ("clean", "blur_sigma1_5", "jpeg_q25", "lowlight_glare", "perspective_tilt")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")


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


def _load_preds_filter(p: Path, arm: str) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for r in _read_jsonl(p):
        if r["arm"] == arm:
            out[r["sample_id"]] = r["predictions"]
    assert len(out) == 6, f"Missing 6 sides for {arm}"
    return out


def _q2_s20_size_geom(props: List[Dict[str, Any]], preds_out: List[Dict[str, Any]], gts: List[Dict[str, Any]]) -> Dict[str, Any]:
    buckets = [("<64px", 0.0, 64.0), ("64_128px", 64.0, 128.0), ("128_256px", 128.0, 256.0), (">=256px", 256.0, 1e9)]
    bstats = {k: {"gt": 0, "stage1_geom_tp": 0} for k, _, _ in buckets}
    pairs = []
    for gi, g in enumerate(gts):
        x1, y1, x2, y2 = g["bbox_xyxy"]
        ms = max(x2 - x1, y2 - y1)
        for bk, lo, hi in buckets:
            if lo <= ms < hi:
                bstats[bk]["gt"] += 1
                break
        for pi, p in enumerate(props):
            iou = cleanroom_box_iou(p["bbox"], g["bbox_xyxy"])
            if iou >= 0.50:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    ug, up = set(), set()
    for _, gi, pi in pairs:
        if gi in ug or pi in up:
            continue
        ug.add(gi)
        up.add(pi)
        x1, y1, x2, y2 = gts[gi]["bbox_xyxy"]
        ms = max(x2 - x1, y2 - y1)
        for bk, lo, hi in buckets:
            if lo <= ms < hi:
                bstats[bk]["stage1_geom_tp"] += 1
                break
    for bk, st in bstats.items():
        st["geom_recall"] = round(st["stage1_geom_tp"] / st["gt"], 4) if st["gt"] > 0 else 0.0

    # Strict matching & FP split
    p_ord = sorted(enumerate(preds_out), key=lambda kv: (-float(kv[1].get("score", 0.0)), kv[0]))
    mg, mp = set(), set()
    for pi, p in p_ord:
        best_gi, best_iou = -1, 0.0
        for gi, g in enumerate(gts):
            if gi in mg or g["label"] != p["label"]:
                continue
            iou = cleanroom_box_iou(p["bbox"], g["bbox_xyxy"])
            if iou >= 0.50 and iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0:
            mg.add(best_gi)
            mp.add(pi)
    fp_causes: Counter = Counter()
    for pi, p in enumerate(preds_out):
        if pi in mp:
            continue
        b_any = max((cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]) for g in gts), default=0.0)
        b_same = max((cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]) for g in gts if g["label"] == p["label"]), default=0.0)
        if b_same >= 0.50:
            fp_causes["duplicate_of_matched_gt"] += 1
        elif b_any >= 0.50:
            fp_causes["wrong_class_iou50"] += 1
        elif b_any >= 0.10:
            fp_causes["low_iou_01_to_05"] += 1
        else:
            fp_causes["pure_background_lt01"] += 1

    return {
        "proposals": len(props),
        "stage1_geom_tp": len(ug),
        "stage1_geom_recall": round(len(ug) / len(gts), 4),
        "size_buckets": bstats,
        "fp_causes": dict(fp_causes),
    }


def main() -> None:
    R89_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R89_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ---- Build all GT-free predictions & lock BEFORE opening any sealed GT ----
    rob_cases = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))["cases"]
    rob_props = json.loads(R86_ROB_IN.read_text(encoding="utf-8"))["proposals"]
    rob_s2_p = RAW_DIR / "r89_v6_rob90_rot4_calls.jsonl"
    rob_s2_rows = _read_jsonl(rob_s2_p)
    assert len(rob_s2_rows) == 2992
    rob_v6_1v_map = _apply_stage2_map(rob_props, {r["crop_id"]: r for r in rob_s2_rows if r["view"] == "orig"}, "case_id")
    rob_v6_rot4_map = _apply_stage2_map(rob_props, _aggregate_rot4(rob_s2_rows), "case_id")

    fpic_wins = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]
    fpic_props = json.loads(R87_FPIC_IN.read_text(encoding="utf-8"))["proposals"]
    fpic_s2_p = RAW_DIR / "r89_v6_fpic12_bf16_rot4_calls.jsonl"
    fpic_s2_rows = _read_jsonl(fpic_s2_p)
    assert len(fpic_s2_rows) == 644
    fpic_v6_1v_map = _apply_fpic_or_nl_stage2(fpic_props, {r["crop_id"]: r for r in fpic_s2_rows if r["view"] == "orig"}, "case_id")
    fpic_v6_rot4_map = _apply_fpic_or_nl_stage2(fpic_props, _aggregate_rot4(fpic_s2_rows), "case_id")

    nl_queries = json.loads(R78_NL_IN.read_text(encoding="utf-8"))["queries"]
    nl_props = json.loads(R87_NL_IN.read_text(encoding="utf-8"))["proposals"]
    nl_s2_p = RAW_DIR / "r89_v6_nl60_v2_rot4_calls.jsonl"
    nl_s2_rows = _read_jsonl(nl_s2_p)
    assert len(nl_s2_rows) == 884
    nl_s2_agg = _aggregate_rot4(nl_s2_rows)
    allowed_by_qid = {q["query_id"]: set(q["allowed_classes"]) for q in nl_queries}
    region_by_qid = {q["query_id"]: q["region_half"] for q in nl_queries}
    nl_v6_pure_map = _apply_fpic_or_nl_stage2(nl_props, nl_s2_agg, "query_id")
    nl_v6_scoped_map = _apply_fpic_or_nl_stage2(nl_props, nl_s2_agg, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid)

    # Path F CPU filter from R88 v6_rot4 6-board predictions
    v6_6fam_by_side = _load_preds_filter(R88_V6_PREDS, "qwen3_r88_v6_rot4")
    nl_v6_cpu_map: Dict[str, List[Dict[str, Any]]] = {}
    for q in nl_queries:
        tspec = TileSpec(**q["tile_spec"])
        proj = project_board_preds_to_tile_filtered(
            v6_6fam_by_side[q["side_id"]], tspec, allowed_classes=q["allowed_classes"], region_half=q["region_half"]
        )
        nl_v6_cpu_map[q["query_id"]] = [{"label": p["label"], "bbox": p["bbox"], "score": p.get("score", 1.0)} for p in proj]

    # Track B: Qwen2 s20_front sub-448
    q2_s1_prop_doc = json.loads((RAW_DIR / "r89_q2_s20_sub448_proposals.json").read_text(encoding="utf-8"))
    q2_s2_in = json.loads((INPUTS_DIR / "r89_q2_s20_sub448_s2_inputs_only.json").read_text(encoding="utf-8"))
    q2_s1_raw_p = RAW_DIR / "r89_q2_s20_sub448_s1_calls.jsonl"
    q2_s2_raw_p = RAW_DIR / "r89_q2_s20_sub448_s2_calls.jsonl"
    q2_s1_rows = _read_jsonl(q2_s1_raw_p)
    q2_s2_rows = _read_jsonl(q2_s2_raw_p)
    q2_s2_by_cid = {r["crop_id"]: r for r in q2_s2_rows}

    q2_sub448_s1_boxes = [{"label": p["label"], "bbox": p["bbox"], "score": float(p.get("score", 1.0))} for p in q2_s1_prop_doc["post_nms_boxes"]]
    q2_sub448_s2_kept = []
    for p in q2_s2_in["proposals"]:
        c = q2_s2_by_cid[p["crop_id"]]
        lbl = c["pred_label"]
        if lbl not in CANONICAL_SIX:
            continue
        q2_sub448_s2_kept.append({"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
    q2_sub448_2stage_boxes = same_class_nms(q2_sub448_s2_kept, iou_thresh=0.50)

    # Save locked predictions BEFORE opening sealed GT
    all_pred_rows: List[Dict[str, Any]] = []
    lock_files: Dict[str, Path] = {
        "r89_v6_rob90_rot4_calls.jsonl": rob_s2_p,
        "r89_v6_fpic12_bf16_rot4_calls.jsonl": fpic_s2_p,
        "r89_v6_nl60_v2_rot4_calls.jsonl": nl_s2_p,
        "r89_q2_s20_sub448_s1_calls.jsonl": q2_s1_raw_p,
        "r89_q2_s20_sub448_s2_calls.jsonl": q2_s2_raw_p,
    }

    def _save_arm(fname: str, rows: List[Dict[str, Any]]) -> None:
        p = preds_dir / fname
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    for aid, m in (("qwen3_r89_rob_v6_1v", rob_v6_1v_map), ("qwen3_r89_rob_v6_rot4", rob_v6_rot4_map)):
        _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "rob90", "case_id": c["case_id"], "condition": c["condition"], "predictions": m.get(c["case_id"], [])} for c in rob_cases])
    for aid, m in (("qwen3_r89_fpic12_bf16_v6_1v", fpic_v6_1v_map), ("qwen3_r89_fpic12_bf16_v6_rot4", fpic_v6_rot4_map)):
        _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "fpic12", "case_id": w["case_id"], "subset": w["subset"], "predictions": m.get(w["case_id"], [])} for w in fpic_wins])
    for aid, m in (("qwen3_r89_nl_v6_2stage_pure", nl_v6_pure_map), ("qwen3_r89_nl_v6_2stage_scoped", nl_v6_scoped_map), ("qwen3_r89_nl_v6_cpu_filter", nl_v6_cpu_map)):
        _save_arm(f"{aid}.jsonl", [{"arm": aid, "track": "nl60", "case_id": q["query_id"], "query_type": q["query_type"], "predictions": m.get(q["query_id"], [])} for q in nl_queries])
    _save_arm("qwen2_r89_s20_sub448.jsonl", [
        {"arm": "qwen2_r89_s20_sub448_s1", "track": "qwen2_sub448", "sample_id": "s20_front", "predictions": q2_sub448_s1_boxes},
        {"arm": "qwen2_r89_s20_sub448_2stage", "track": "qwen2_sub448", "sample_id": "s20_front", "predictions": q2_sub448_2stage_boxes},
    ])

    calls_out = R89_ARTIFACTS / "calls.jsonl"
    preds_out = R89_ARTIFACTS / "predictions.jsonl"
    all_calls = rob_s2_rows + fpic_s2_rows + nl_s2_rows + q2_s1_rows + q2_s2_rows
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r89_pre_gt_lock_v1", "round": "phase1_round89",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R89_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Open sealed GT strictly AFTER pre-GT lock verification ==============
    results_rows: List[Dict[str, Any]] = []

    # 1. Rob90
    rob_gt_raw = json.loads(R79_SEALED_GT.read_text(encoding="utf-8"))["gt_by_case"]
    rob_gt_map = {cid: {"width": 768, "height": 768, "boxes": g["boxes"], "ignore": []} for cid, g in rob_gt_raw.items()}
    rob_summary: Dict[str, Any] = {}
    for aid, cmap in (("qwen3_r89_rob_v6_1v", rob_v6_1v_map), ("qwen3_r89_rob_v6_rot4", rob_v6_rot4_map)):
        rob_summary[aid] = {}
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
            rob_summary[aid][cond] = {**m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "retention_vs_clean": ret}
            results_rows.append({"round": "phase1_round89", "track": "rob90_v6", "split": cond, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # 2. FPIC12 BF16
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
    for aid, cmap in (("qwen3_r89_fpic12_bf16_v6_1v", fpic_v6_1v_map), ("qwen3_r89_fpic12_bf16_v6_rot4", fpic_v6_rot4_map)):
        fpic_summary[aid] = {}
        side_recs = {cid: {"predictions": cmap.get(cid, [])} for cid in fpic_all_ids}
        for sp_n, cids in (("fpic12_189gt", fpic_all_ids), ("nat6", nat6_ids), ("extra6", ext6_ids)):
            recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
            sc = score_records_dual(recs, {cid: fpic_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            ap = evaluate_coco_ap(side_recs, fpic_gt_map, cids, score_key="score")
            m = sc["engine_b_cleanroom"]
            fpic_summary[aid][sp_n] = {"micro_iou50": m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": sc["per_class"], "coco_ap": ap}
            results_rows.append({"round": "phase1_round89", "track": "fpic12_v6", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # 3. NL60
    sealed_nl = json.loads(R78_SEALED_GT.read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    nl_summary: Dict[str, Any] = {}
    for aid, cmap in (("qwen3_r89_nl_v6_2stage_pure", nl_v6_pure_map), ("qwen3_r89_nl_v6_2stage_scoped", nl_v6_scoped_map), ("qwen3_r89_nl_v6_cpu_filter", nl_v6_cpu_map)):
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
        m = sc["engine_b_cleanroom"]
        nl_summary[aid] = {"overall": m, "by_query_type": by_qt, "unauth_leaks": unauth_leaks, "switch_rate": round(switched / max(1, non_base_n), 4), "absent_empty": f"{by_qt['absent_null']['true_empty_hits']}/12"}
        results_rows.append({"round": "phase1_round89", "track": "nl60_v6", "split": "nl_60q_251gt", "arm": aid, "gt_total": 251, **m, "macro_f1_6cls": None, "dual_match_exact": True})

    # 4. 10k Paired Family Bootstrap CIs comparing R88 Crop7-v6 Rot4 vs R83/R84/R85/R87
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map_6f = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map_6f[b["side_id"]] = {"width": b["image_w"], "height": b["image_h"], "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]], "ignore": []}

    def _side_counts(pm: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
        out = {}
        for sid in ALL_6_SIDES:
            rec = [{"case_id": sid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in pm[sid]], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0}]
            sc = score_records_dual(rec, {sid: gt_map_6f[sid]}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            out[sid] = {k: sc["engine_b_cleanroom"][k] for k in ("tp", "fp", "fn")}
        return out

    sc_r88_v6 = _side_counts(v6_6fam_by_side)
    sc_r84_s101 = _side_counts(_load_preds_filter(R84_PREDS, "qwen3_r84_v4_rot4_tta"))
    sc_r85_dual = _side_counts(_load_preds_filter(R85_PREDS, "qwen3_r85_v4v5_dualscale"))
    sc_r83_1v = _side_counts(_load_preds_filter(R83_PREDS, "qwen3_r83_nf4llm_bf16vis_b4_b8"))
    sc_r87_3s = _side_counts(_load_preds_filter(R87_V6_BASE_PREDS, "qwen3_r87_v4_3seed_rot4_ens"))
    v6_paired_stats = {
        "r88_v6_rot4_vs_r84_v4_rot4_s101": _paired_family_stats(sc_r88_v6, sc_r84_s101, seed=891),
        "r88_v6_rot4_vs_r85_v4v5_dualscale": _paired_family_stats(sc_r88_v6, sc_r85_dual, seed=892),
        "r88_v6_rot4_vs_r83_nf4_1v": _paired_family_stats(sc_r88_v6, sc_r83_1v, seed=893),
        "r88_v6_rot4_vs_r87_3seed_rot4": _paired_family_stats(sc_r88_v6, sc_r87_3s, seed=894),
    }

    # 5. Track B: Qwen2 s20_front sub-448 (111 GT) vs R81/R85 native T768 Qwen2
    s20_gt_map = {"s20_front": gt_map_6f["s20_front"]}
    q2_summary: Dict[str, Any] = {}
    q2_r81_s20 = _load_preds_filter(R81_Q2_PREDS, "qwen2_r81_crop7v4")["s20_front"]
    q2_r85_s20 = _load_preds_filter(R85_PREDS, "qwen2_r85_rot4_tta")["s20_front"]
    for aid, boxes in (
        ("qwen2_r89_s20_sub448_s1", q2_sub448_s1_boxes),
        ("qwen2_r89_s20_sub448_2stage", q2_sub448_2stage_boxes),
        ("qwen2_r81_s20_t768_2stage_ref", q2_r81_s20),
        ("qwen2_r85_s20_t768_rot4_ref", q2_r85_s20),
    ):
        rec = [{"case_id": "s20_front", "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in boxes], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0}]
        sc = score_records_dual(rec, s20_gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True
        m = sc["engine_b_cleanroom"]
        q2_summary[aid] = {
            "micro_iou50": m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": sc["per_class"],
            "diag_size_fp": _q2_s20_size_geom(q2_sub448_s1_boxes if "sub448" in aid else boxes, boxes, s20_gt_map["s20_front"]["boxes"]),
        }
        if "r89" in aid:
            results_rows.append({"round": "phase1_round89", "track": "qwen2_sub448", "split": "s20_front_111gt", "arm": aid, "gt_total": 111, **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    def _mcost(name: str, phase: str) -> Dict[str, Any]:
        m = json.loads((RAW_DIR / name).read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls"), "wall_s": m.get("total_infer_s"), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost("r89_v6_rob90_rot4_meta.json", "qwen3_v6_rob90_rot4"),
        _mcost("r89_v6_fpic12_bf16_rot4_meta.json", "qwen3_v6_fpic12_bf16_rot4"),
        _mcost("r89_v6_nl60_v2_rot4_meta.json", "qwen3_v6_nl60_v2_rot4"),
        _mcost("r89_q2_s20_sub448_s1_meta.json", "qwen2_s20_sub448_s1"),
        _mcost("r89_q2_s20_sub448_s2_meta.json", "qwen2_s20_sub448_s2"),
    ]
    _write_csv(R89_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R89_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r89_score_report_v1", "round": "phase1_round89", "all_dual_scorers_exact": True,
        "track_a_rob90_v6": rob_summary,
        "track_a_fpic12_bf16_v6": fpic_summary,
        "track_a_nl60_v6": nl_summary,
        "track_a_v6_paired_bootstrap": v6_paired_stats,
        "track_b_qwen2_sub448_s20": q2_summary,
        "costs": costs_rows,
    }
    (R89_ARTIFACTS / "phase1_round89_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    r89_rob = rob_summary["qwen3_r89_rob_v6_rot4"]
    fp_v6 = fpic_summary["qwen3_r89_fpic12_bf16_v6_rot4"]["fpic12_189gt"]
    nl_p = nl_summary["qwen3_r89_nl_v6_2stage_pure"]
    nl_s = nl_summary["qwen3_r89_nl_v6_2stage_scoped"]
    nl_c = nl_summary["qwen3_r89_nl_v6_cpu_filter"]
    b_r84 = v6_paired_stats["r88_v6_rot4_vs_r84_v4_rot4_s101"]
    q2_sub = q2_summary["qwen2_r89_s20_sub448_2stage"]
    q2_s1 = q2_summary["qwen2_r89_s20_sub448_s1"]
    q2_ref = q2_summary["qwen2_r81_s20_t768_2stage_ref"]
    lines = [
        "# Phase 1 Round 89 — `Crop7-v6` Cross-Suite Stress Validation, 10k Bootstrap & `Qwen2` Sub-448 Granularity Test",
        "",
        "## 1. Track A1: Mobile Degradation Robustness (`Rob90`, 176 GT/cond)",
        "| Arm | Clean | Blur (s=1.5) | JPEG-q25 | LowLight+Glare | Perspective |",
        "|---|---:|---:|---:|---:|---:|",
        f"| R86 (`Crop7-v4 Rot4`) | 0.7446 | 0.7091 | 0.6754 | 0.6877 | 0.7439 |",
        f"| **R89 (`Crop7-v6 Rot4`)** | **{r89_rob['clean']['f1']:.4f}** | **{r89_rob['blur_sigma1_5']['f1']:.4f} ({r89_rob['blur_sigma1_5']['retention_vs_clean']:.2f}x)** | **{r89_rob['jpeg_q25']['f1']:.4f} ({r89_rob['jpeg_q25']['retention_vs_clean']:.2f}x)** | **{r89_rob['lowlight_glare']['f1']:.4f} ({r89_rob['lowlight_glare']['retention_vs_clean']:.2f}x)** | **{r89_rob['perspective_tilt']['f1']:.4f} ({r89_rob['perspective_tilt']['retention_vs_clean']:.2f}x)** |",
        "",
        "## 2. Track A2 & A3: `FPIC12 BF16` (`189 GT`), `NL60 v2+v6` (`251 GT`), & 10k Paired Family Bootstrap",
        f"- **FPIC12 BF16 + `Crop7-v6 Rot4`**: `TP={fp_v6['micro_iou50']['tp']}/189, FP={fp_v6['micro_iou50']['fp']}, Micro-F1={fp_v6['micro_iou50']['f1']:.4f}, Macro-F1={fp_v6['macro_f1']:.4f}, AP50={fp_v6['coco_ap']['micro_AP50']:.4f}` (vs R87 v4 Rot4 `0.3256, FP=63`).",
        f"- **NL60 (`251 GT`) with `Crop7-v6`**: Direct 2-Stage `pure={nl_p['overall']['f1']:.4f}` (TP={nl_p['overall']['tp']}, leaks={nl_p['unauth_leaks']}), `scoped={nl_s['overall']['f1']:.4f}` (TP={nl_s['overall']['tp']}, FP={nl_s['overall']['fp']}, leaks={nl_s['unauth_leaks']}), Path F CPU-filter (`R88 v6_rot4`) = **`{nl_c['overall']['f1']:.4f}`** (TP={nl_c['overall']['tp']}, FP={nl_c['overall']['fp']}, leaks={nl_c['unauth_leaks']}).",
        f"- **10k Paired Family Bootstrap (`R88 v6_rot4` vs `R84 v4_rot4`, `N=6`)**: `delta={b_r84['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{b_r84['win_tie_loss']}`, LOO min/max=`[{b_r84['loo_min_delta']:+.4f}, {b_r84['loo_max_delta']:+.4f}]`, 95% CI=`{b_r84['bootstrap_10000_ci95']}` (`excludes_zero={b_r84['bootstrap_excludes_zero']}`).",
        "",
        "## 3. Track B: `Qwen2-VL-2B` `2x2` Zoomed `448px` Sub-Tiling Granularity Test (`s20_front`, `111 GT`)",
        f"- **R81 Native `T768` Ref (`2-Stage`)**: `TP={q2_ref['micro_iou50']['tp']}/111, FP={q2_ref['micro_iou50']['fp']}, Micro-F1={q2_ref['micro_iou50']['f1']:.4f}, GeomTP={q2_ref['geom_1to1_tp']}/111`.",
        f"- **R89 `Sub-448` Stage-1 Only**: `TP={q2_s1['micro_iou50']['tp']}/111, FP={q2_s1['micro_iou50']['fp']}, Micro-F1={q2_s1['micro_iou50']['f1']:.4f}, GeomTP={q2_s1['geom_1to1_tp']}/111` (`<64px`: `{q2_s1['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/{q2_s1['diag_size_fp']['size_buckets']['<64px']['gt']}`).",
        f"- **R89 `Sub-448` + `Crop7-v4` (`2-Stage`)**: `TP={q2_sub['micro_iou50']['tp']}/111, FP={q2_sub['micro_iou50']['fp']}, Micro-F1={q2_sub['micro_iou50']['f1']:.4f}, Macro-F1={q2_sub['macro_f1']:.4f}, GeomTP={q2_sub['geom_1to1_tp']}/111`.",
    ]
    (R89_ARTIFACTS / "phase1_round89_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (R89_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **rob90_v6_clean_blur**: {r89_rob['clean']['f1']:.4f} / {r89_rob['blur_sigma1_5']['f1']:.4f}",
            f"- **fpic12_bf16_v6_rot4**: {fp_v6['micro_iou50']['f1']:.4f} (Macro={fp_v6['macro_f1']:.4f})",
            f"- **nl60_v6_scoped_cpu**: {nl_s['overall']['f1']:.4f} / {nl_c['overall']['f1']:.4f}",
            f"- **v6_vs_v4_boot_ci95**: {b_r84['bootstrap_10000_ci95']} (excludes_zero={b_r84['bootstrap_excludes_zero']})",
            f"- **q2_s20_sub448_2stage**: F1={q2_sub['micro_iou50']['f1']:.4f} GeomTP={q2_sub['geom_1to1_tp']}/111",
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"R89_ROB90_V6 clean={r89_rob['clean']['f1']:.4f} blur={r89_rob['blur_sigma1_5']['f1']:.4f} jpeg={r89_rob['jpeg_q25']['f1']:.4f}")
    print(f"R89_FPIC12_V6 MicroF1={fp_v6['micro_iou50']['f1']:.4f} MacroF1={fp_v6['macro_f1']:.4f}")
    print(f"R89_NL60_V6 pure={nl_p['overall']['f1']:.4f} scoped={nl_s['overall']['f1']:.4f} cpu={nl_c['overall']['f1']:.4f}")
    print(f"R89_BOOT_V6_VS_V4 delta={b_r84['pooled_delta_micro_f1']:+.4f} CI95={b_r84['bootstrap_10000_ci95']} excl0={b_r84['bootstrap_excludes_zero']}")
    print(f"R89_Q2_SUB448 S1={q2_s1['micro_iou50']['f1']:.4f}(Geom={q2_s1['geom_1to1_tp']}) 2S={q2_sub['micro_iou50']['f1']:.4f}(Geom={q2_sub['geom_1to1_tp']})")
    print("LOCK_AND_SCORE_R89_OK")


if __name__ == "__main__":
    main()
