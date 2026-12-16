"""Round 99 Step 4a: Pre-GT Lock & Dual-Scorer Evaluation of Upgraded Qwen2-VL-2B R96 Multi-Scale Union
on zero-shot cross-domain FPIC12 (189 GT) and Rob90 mobile-degradation stress (5 x 176 GT).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4  # noqa: E402

R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R79_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\sealed_r79_robust_90_gt.json")

R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")

R99_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round99-20261213")
R99_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213")
RAW_DIR = R99_CACHE / "raw"
INPUTS_DIR = R99_CACHE / "inputs"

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


def _apply_scale_s2(props: List[Dict[str, Any]], agg_map: Dict[str, Dict[str, Any]], scale_filter: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        if scale_filter != "union" and p["scale"] != scale_filter:
            continue
        c = agg_map[p["crop_id"]]
        lbl = c["pred_label"]
        if lbl not in CANONICAL_SIX:
            continue
        grouped[p["case_id"]].append({"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
    return {cid: same_class_nms(v, iou_thresh=0.50) for cid, v in grouped.items()}


def _weak_str(pc: Dict[str, Any]) -> str:
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    R99_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R99_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    raw_paths = {
        "r99_q2_fpic12_s1_t768_calls.jsonl": RAW_DIR / "r99_q2_fpic12_s1_t768_calls.jsonl",
        "r99_q2_fpic12_s1_sub448_calls.jsonl": RAW_DIR / "r99_q2_fpic12_s1_sub448_calls.jsonl",
        "r99_q2_rob90_s1_t768_calls.jsonl": RAW_DIR / "r99_q2_rob90_s1_t768_calls.jsonl",
        "r99_q2_rob90_s1_sub448_calls.jsonl": RAW_DIR / "r99_q2_rob90_s1_sub448_calls.jsonl",
        "r99_q2_fpic12_s2_v7_calls.jsonl": RAW_DIR / "r99_q2_fpic12_s2_v7_calls.jsonl",
        "r99_q2_rob90_s2_v7_calls.jsonl": RAW_DIR / "r99_q2_rob90_s2_v7_calls.jsonl",
    }
    raw_data = {k: _read_jsonl(p) for k, p in raw_paths.items()}

    fpic_wins = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]
    fpic_recon = json.loads((RAW_DIR / "r99_q2_fpic12_s1_reconstructed.json").read_text(encoding="utf-8"))
    fpic_s2_in = json.loads((INPUTS_DIR / "r99_fpic12_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    fpic_v7_agg = _aggregate_rot4(raw_data["r99_q2_fpic12_s2_v7_calls.jsonl"])

    fpic_t768_s1 = {cid: [{"label": p["label"], "bbox": p["bbox"], "score": 1.0} for p in plist] for cid, plist in fpic_recon["t768"].items()}
    fpic_sub_s1 = {cid: [{"label": p["label"], "bbox": p["bbox"], "score": 1.0} for p in plist] for cid, plist in fpic_recon["sub448"].items()}
    fpic_t768_v7 = _apply_scale_s2(fpic_s2_in["proposals"], fpic_v7_agg, "t768")
    fpic_sub_v7 = _apply_scale_s2(fpic_s2_in["proposals"], fpic_v7_agg, "sub448")
    fpic_union_v7 = {
        w["case_id"]: same_class_nms(fpic_t768_v7.get(w["case_id"], []) + fpic_sub_v7.get(w["case_id"], []), iou_thresh=0.50)
        for w in fpic_wins
    }
    fpic_arms = {
        "qwen2_r99_fpic12_t768_s1": fpic_t768_s1,
        "qwen2_r99_fpic12_sub448_s1": fpic_sub_s1,
        "qwen2_r99_fpic12_t768_v7_rot4": fpic_t768_v7,
        "qwen2_r99_fpic12_sub448_v7_rot4": fpic_sub_v7,
        "qwen2_r99_fpic12_union_v7_rot4": fpic_union_v7,
    }

    rob_cases = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))["cases"]
    rob_s2_in = json.loads((INPUTS_DIR / "r99_rob90_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    rob_v7_agg = _aggregate_rot4(raw_data["r99_q2_rob90_s2_v7_calls.jsonl"])
    rob_t768_v7 = _apply_scale_s2(rob_s2_in["proposals"], rob_v7_agg, "t768")
    rob_sub_v7 = _apply_scale_s2(rob_s2_in["proposals"], rob_v7_agg, "sub448")
    rob_union_v7 = {
        c["case_id"]: same_class_nms(rob_t768_v7.get(c["case_id"], []) + rob_sub_v7.get(c["case_id"], []), iou_thresh=0.50)
        for c in rob_cases
    }
    rob_arms = {
        "qwen2_r99_rob90_t768_v7_rot4": rob_t768_v7,
        "qwen2_r99_rob90_sub448_v7_rot4": rob_sub_v7,
        "qwen2_r99_rob90_union_v7_rot4": rob_union_v7,
    }

    lock_files = dict(raw_paths)
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, m in fpic_arms.items():
        rows = [{"arm": aid, "track": "fpic12", "case_id": w["case_id"], "subset": w["subset"], "predictions": m.get(w["case_id"], [])} for w in fpic_wins]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)
    for aid, m in rob_arms.items():
        rows = [{"arm": aid, "track": "rob90", "case_id": c["case_id"], "condition": c["condition"], "predictions": m.get(c["case_id"], [])} for c in rob_cases]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_calls = [r for k in sorted(raw_data.keys()) for r in raw_data[k]]
    calls_out = R99_ARTIFACTS / "calls.jsonl"
    preds_out = R99_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r99_pre_gt_lock_v1", "round": "phase1_round99",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R99_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
            results_rows.append({"round": "phase1_round99", "track": "qwen2_fpic12", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})

    # 2. Rob90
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
            results_rows.append({"round": "phase1_round99", "track": "qwen2_rob90", "split": cond, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        rob_summary[aid]["mean_5cond_f1"] = round(sum(f1s) / 5.0, 6)

    def _mcost(name: str, phase: str) -> Dict[str, Any]:
        m = json.loads((RAW_DIR / name).read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls"), "wall_s": m.get("total_infer_s"), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost("r99_q2_fpic12_s1_t768_meta.json", "qwen2_fpic12_s1_t768"),
        _mcost("r99_q2_fpic12_s1_sub448_meta.json", "qwen2_fpic12_s1_sub448"),
        _mcost("r99_q2_fpic12_s2_v7_meta.json", "qwen2_fpic12_s2_v7_rot4"),
        _mcost("r99_q2_rob90_s1_t768_meta.json", "qwen2_rob90_s1_t768"),
        _mcost("r99_q2_rob90_s1_sub448_meta.json", "qwen2_rob90_s1_sub448"),
        _mcost("r99_q2_rob90_s2_v7_meta.json", "qwen2_rob90_s2_v7_rot4"),
    ]
    _write_csv(R99_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R99_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r99_score_report_v1", "round": "phase1_round99", "all_dual_scorers_exact": True,
        "fpic12": fpic_summary, "rob90": rob_summary, "costs": costs_rows,
    }
    (R99_ARTIFACTS / "phase1_round99_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 99 — `Qwen2-VL-2B` R96 Multi-Scale Union External Generalization (`FPIC12` & `Rob90`)",
        "",
        "## 1. Cross-Domain Zero-Shot `FPIC12` (`189 GT`, Zero FPIC Training)",
        "| Arm | Micro-F1 (TP/FP) | Macro-F1 | AP50 | GeomTP/189 | `nat6` | `extra6` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        "| `R82 Qwen2 T768 + v4 (ref)` | **0.0279** | — | — | — | — | — | — |",
    ]
    for aid in fpic_arms:
        d = fpic_summary[aid]["fpic12_189gt"]
        m = d["micro_iou50"]
        n6 = fpic_summary[aid]["nat6"]["micro_iou50"]["f1"]
        e6 = fpic_summary[aid]["extra6"]["micro_iou50"]["f1"]
        lines.append(f"| `{aid}` | **{m['f1']:.4f}** ({m['tp']}/{m['fp']}) | **{d['macro_f1']:.4f}** | {d['coco_ap']['micro_AP50']:.4f} | {d['geom_1to1_tp']}/189 | {n6:.4f} | {e6:.4f} | `{_weak_str(d['per_class'])}` |")

    lines.extend(["", "## 2. Mobile Degradation Stress `Rob90` (`5 x 176 GT`)", "| Arm | Clean | Blur | JPEG-q25 | LowLight | Persp | Mean-5 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for aid in rob_arms:
        r = rob_summary[aid]
        lines.append(f"| `{aid}` | {r['clean']['f1']:.4f} | {r['blur_sigma1_5']['f1']:.4f} ({r['blur_sigma1_5']['retention_vs_clean']:.2f}x) | {r['jpeg_q25']['f1']:.4f} ({r['jpeg_q25']['retention_vs_clean']:.2f}x) | {r['lowlight_glare']['f1']:.4f} ({r['lowlight_glare']['retention_vs_clean']:.2f}x) | {r['perspective_tilt']['f1']:.4f} ({r['perspective_tilt']['retention_vs_clean']:.2f}x) | **{r['mean_5cond_f1']:.4f}** |")
    (R99_ARTIFACTS / "phase1_round99_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fu = fpic_summary["qwen2_r99_fpic12_union_v7_rot4"]["fpic12_189gt"]
    fs = fpic_summary["qwen2_r99_fpic12_sub448_v7_rot4"]["fpic12_189gt"]
    ru = rob_summary["qwen2_r99_rob90_union_v7_rot4"]
    (R99_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **q2_fpic12_union_v7**: Micro-F1={fu['micro_iou50']['f1']:.4f}, Macro-F1={fu['macro_f1']:.4f}, GeomTP={fu['geom_1to1_tp']}/189",
            f"- **q2_fpic12_sub448_v7**: Micro-F1={fs['micro_iou50']['f1']:.4f}, Macro-F1={fs['macro_f1']:.4f}",
            f"- **q2_rob90_union_v7**: clean={ru['clean']['f1']:.4f}, mean_5cond={ru['mean_5cond_f1']:.4f}, jpeg={ru['jpeg_q25']['f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R99_FPIC12 sub448={fs['micro_iou50']['f1']:.4f} union={fu['micro_iou50']['f1']:.4f} (vs R82 0.0279)")
    print(f"R99_ROB90 t768={rob_summary['qwen2_r99_rob90_t768_v7_rot4']['mean_5cond_f1']:.4f} sub448={rob_summary['qwen2_r99_rob90_sub448_v7_rot4']['mean_5cond_f1']:.4f} union={ru['mean_5cond_f1']:.4f}")
    print("LOCK_AND_SCORE_R99_OK")


if __name__ == "__main__":
    main()
