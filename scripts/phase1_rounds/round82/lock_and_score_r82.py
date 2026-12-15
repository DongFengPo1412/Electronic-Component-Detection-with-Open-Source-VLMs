"""Round 82 Pre-GT Lock & Full Evaluation:
1. Pre-GT SHA-256 lock of all raw JSONLs + consolidated predictions before opening ANY GT JSON.
2. Track A (s20_front, 111 GT): Dual-scorer evaluation of BF16 b4+b8 and NF4-LLM+BF16-Vision b4+b8 vs R80/R81 b1 baselines + COCO AP50/mAP50-95.
3. Track B (FPIC12, 12 windows, 189 GT; NAT6 & Extra6 breakdown): Pure FICS-DSLR -> FPIC12 zero-shot 3-model comparison (Qwen3, Qwen2, DeepSeek), weak-class hits vs R64/R67, and calibrated AP50/mAP50-95.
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
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R81_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213\phase1_round81_score_report.json")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_infer_meta.json")
R80_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_calls.jsonl")
R81_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q3_608_batch8_conf_calls.jsonl")

R82_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213")
R82_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round82-20261213")
RAW_DIR = R82_CACHE / "raw"
INPUTS_DIR = R82_CACHE / "inputs"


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


def _build_preds(
    arm_id: str,
    case_ids: Tuple[str, ...],
    props: List[Dict[str, Any]],
    calls_by_cid: Dict[str, Dict[str, Any]],
    case_key: str,
    has_conf: bool = True,
) -> Dict[str, Dict[str, Any]]:
    by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        by_case[p[case_key]].append(p)

    out: Dict[str, Dict[str, Any]] = {}
    for cid in case_ids:
        c_props = by_case.get(cid, [])
        kept, dropped_bg, parse_fail, relabeled = [], 0, 0, 0
        for idx, p in enumerate(c_props):
            c = calls_by_cid[p["crop_id"]]
            lbl = c["pred_label"]
            if lbl == "background":
                dropped_bg += 1
                continue
            if lbl not in CANONICAL_SIX:
                parse_fail += 1
                continue
            if lbl != p["orig_label"]:
                relabeled += 1
            sc = float(c.get("p_pred_7", 1.0)) if has_conf else 1.0
            kept.append(
                {
                    "label": lbl,
                    "bbox": p["bbox"],
                    "score": sc,
                    "p_pred_7": sc,
                    "p_fg_7": float(c.get("p_fg_7", 1.0)),
                    "orig_label": p["orig_label"],
                    "crop_id": p["crop_id"],
                    "prop_idx": idx,
                }
            )
        post_nms = same_class_nms(kept, iou_thresh=0.50)
        out[cid] = {
            "arm": arm_id,
            "sample_id": cid,
            "input_proposals": len(c_props),
            "dropped_background": dropped_bg,
            "parse_fail": parse_fail,
            "relabeled": relabeled,
            "post_nms_count": len(post_nms),
            "predictions": post_nms,
        }
    return out


def _dual_score(arm_recs: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], case_ids: Tuple[str, ...], tag: str) -> Dict[str, Any]:
    recs = []
    tot_in = tot_drop = tot_relab = tot_out = tot_pf = 0
    for cid in case_ids:
        pr = arm_recs[cid]
        tot_in += pr["input_proposals"]
        tot_drop += pr["dropped_background"]
        tot_relab += pr["relabeled"]
        tot_out += pr["post_nms_count"]
        tot_pf += pr["parse_fail"]
        recs.append(
            {
                "case_id": cid,
                "query_kind": "six_class",
                "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]],
                "unauthorized_boxes": [],
                "truncated": False,
                "duplicate_count": 0,
            }
        )
    sc = score_records_dual(recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
    assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {tag}"
    return {
        "gt_total": sc["gt_total"],
        "micro_iou50": sc["engine_b_cleanroom"],
        "macro_f1": sc["macro_f1"],
        "iou75": sc["iou75"],
        "geom_1to1_tp": sc["geom_1to1_tp"],
        "per_class": sc["per_class"],
        "dual_match_exact": sc["dual_match_exact"],
        "counts": {
            "input_proposals": tot_in,
            "dropped_bg": tot_drop,
            "parse_fail": tot_pf,
            "relabeled": tot_relab,
            "final_preds": tot_out,
        },
    }


def main() -> None:
    R82_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Load GT-free inputs & raw calls
    fpic_doc = json.loads((INPUTS_DIR / "r82_fpic12_inputs_only.json").read_text(encoding="utf-8"))
    s20_bf16_s2_in = json.loads((INPUTS_DIR / "r82_s20_bf16_b4_s2_inputs_only.json").read_text(encoding="utf-8"))
    s20_nf4_s2_in = json.loads((INPUTS_DIR / "r82_s20_nf4_b4_s2_inputs_only.json").read_text(encoding="utf-8"))
    fpic_q3_s2_in = json.loads((INPUTS_DIR / "r82_fpic12_q3_s2_inputs_only.json").read_text(encoding="utf-8"))
    fpic_q2_s2_in = json.loads((INPUTS_DIR / "r82_fpic12_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    fpic_ds_s2_in = json.loads((INPUTS_DIR / "r82_fpic12_ds_s2_inputs_only.json").read_text(encoding="utf-8"))

    raw_paths = {
        "s20_bf16_s1": RAW_DIR / "r82_s20_bf16_b4_s1_calls.jsonl",
        "s20_bf16_s2": RAW_DIR / "r82_s20_bf16_b4_s2_calls.jsonl",
        "s20_nf4_s1": RAW_DIR / "r82_s20_nf4_b4_s1_calls.jsonl",
        "s20_nf4_s2": RAW_DIR / "r82_s20_nf4_b4_s2_calls.jsonl",
        "fpic_q3_s1": RAW_DIR / "r82_fpic12_q3_s1_calls.jsonl",
        "fpic_q3_s2": RAW_DIR / "r82_fpic12_q3_s2_calls.jsonl",
        "fpic_q2_s1": RAW_DIR / "r82_fpic12_q2_s1_calls.jsonl",
        "fpic_q2_s2": RAW_DIR / "r82_fpic12_q2_s2_calls.jsonl",
        "fpic_ds_s1": RAW_DIR / "r82_fpic12_ds_s1_calls.jsonl",
        "fpic_ds_s2": RAW_DIR / "r82_fpic12_ds_s2_calls.jsonl",
    }
    calls_by_file = {k: _read_jsonl(p) for k, p in raw_paths.items()}

    fpic_all_ids = tuple(w["case_id"] for w in fpic_doc["windows"])
    nat6_ids = tuple(w["case_id"] for w in fpic_doc["windows"] if w["subset"] == "nat6")
    ext6_ids = tuple(w["case_id"] for w in fpic_doc["windows"] if w["subset"] == "extra6")
    assert len(fpic_all_ids) == 12 and len(nat6_ids) == 6 and len(ext6_ids) == 6

    built_arms = {
        "qwen3_r82_s1_bf16_b4": _build_preds("qwen3_r82_s1_bf16_b4", ("s20_front",), s20_bf16_s2_in["proposals"], {c["crop_id"]: c for c in calls_by_file["s20_bf16_s2"]}, "side_id", has_conf=True),
        "qwen3_r82_s1_nf4_b4": _build_preds("qwen3_r82_s1_nf4_b4", ("s20_front",), s20_nf4_s2_in["proposals"], {c["crop_id"]: c for c in calls_by_file["s20_nf4_s2"]}, "side_id", has_conf=True),
        "qwen3_r82_fpic12_cross": _build_preds("qwen3_r82_fpic12_cross", fpic_all_ids, fpic_q3_s2_in["proposals"], {c["crop_id"]: c for c in calls_by_file["fpic_q3_s2"]}, "case_id", has_conf=True),
        "qwen2_r82_fpic12_cross": _build_preds("qwen2_r82_fpic12_cross", fpic_all_ids, fpic_q2_s2_in["proposals"], {c["crop_id"]: c for c in calls_by_file["fpic_q2_s2"]}, "case_id", has_conf=True),
        "deepseek_r82_fpic12_cross": _build_preds("deepseek_r82_fpic12_cross", fpic_all_ids, fpic_ds_s2_in["proposals"], {c["crop_id"]: c for c in calls_by_file["fpic_ds_s2"]}, "case_id", has_conf=False),
    }

    all_calls: List[Dict[str, Any]] = []
    for k in raw_paths:
        all_calls.extend(calls_by_file[k])
    pred_records: List[Dict[str, Any]] = []
    for arm_id, d in built_arms.items():
        for rec in d.values():
            pred_records.append(rec)

    calls_out = R82_ARTIFACTS / "calls.jsonl"
    preds_out = R82_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_files = {**{p.name: p for p in raw_paths.values()}, "calls.jsonl": calls_out, "predictions.jsonl": preds_out}
    lock_doc = {
        "schema_version": "r82_pre_gt_lock_v1",
        "round": "phase1_round82",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in lock_files.items()},
    }
    (R82_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # 2. Open sealed GT strictly AFTER pre-GT lock verification
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    s20_gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        if b["side_id"] == "s20_front":
            s20_gt_map["s20_front"] = {
                "width": b["image_w"],
                "height": b["image_h"],
                "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
                "ignore": [],
            }

    fpic_raw = {**json.loads(R5_GT.read_text(encoding="utf-8")), **json.loads(R6_GT.read_text(encoding="utf-8"))}
    fpic_gt_map: Dict[str, Dict[str, Any]] = {}
    for cid in fpic_all_ids:
        entry = fpic_raw[cid]
        assert entry["family"] not in FORBIDDEN_SEALED_BOARDS
        fpic_gt_map[cid] = {
            "width": 768,
            "height": 768,
            "boxes": [{"id": b.get("id", i + 1), "label": b["label"], "bbox_xyxy": b["bbox_xyxy"]} for i, b in enumerate(entry["boxes"])],
            "ignore": entry.get("ignore", []),
        }

    # 3. Dual-scorer Track A (s20_front 111 GT) & Track B (FPIC12 189 GT)
    results_rows: List[Dict[str, Any]] = []
    splits_summary: Dict[str, Any] = {}

    for arm_id in ("qwen3_r82_s1_bf16_b4", "qwen3_r82_s1_nf4_b4"):
        sc = _dual_score(built_arms[arm_id], s20_gt_map, ("s20_front",), f"{arm_id}/s20_front")
        ap = evaluate_coco_ap(built_arms[arm_id], s20_gt_map, ("s20_front",), score_key="score")
        sc["coco_ap"] = ap
        splits_summary[arm_id] = {"s20_front_111gt": sc}
        m = sc["micro_iou50"]
        results_rows.append(
            {
                "round": "phase1_round82",
                "split": "s20_front_111gt",
                "arm": arm_id,
                "gt_total": sc["gt_total"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1_6cls": sc["macro_f1"],
                "micro_ap50": ap["micro_AP50"],
                "macro_map50": ap["macro_mAP50"],
                "macro_map50_95": ap["macro_mAP50_95"],
                "dual_match_exact": sc["dual_match_exact"],
            }
        )

    for arm_id, has_conf in (("qwen3_r82_fpic12_cross", True), ("qwen2_r82_fpic12_cross", True), ("deepseek_r82_fpic12_cross", False)):
        splits_summary[arm_id] = {}
        for split_n, cids in (("fpic12_189gt", fpic_all_ids), ("nat6", nat6_ids), ("extra6", ext6_ids)):
            sc = _dual_score(built_arms[arm_id], fpic_gt_map, cids, f"{arm_id}/{split_n}")
            ap = evaluate_coco_ap(built_arms[arm_id], fpic_gt_map, cids, score_key="score" if has_conf else "ones")
            sc["coco_ap"] = ap
            splits_summary[arm_id][split_n] = sc
            m = sc["micro_iou50"]
            results_rows.append(
                {
                    "round": "phase1_round82",
                    "split": split_n,
                    "arm": arm_id,
                    "gt_total": sc["gt_total"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "macro_f1_6cls": sc["macro_f1"],
                    "micro_ap50": ap["micro_AP50"] if has_conf else None,
                    "macro_map50": ap["macro_mAP50"] if has_conf else None,
                    "macro_map50_95": ap["macro_mAP50_95"] if has_conf else None,
                    "dual_match_exact": sc["dual_match_exact"],
                }
            )

    # 4. Track A Speedup Table & Costs
    r81_rep = json.loads(R81_REPORT.read_text(encoding="utf-8"))
    r81_s20 = r81_rep["splits"]["qwen3_r81_crop7v4_b8"]["s20_front"]
    r75_s20_s1_s = float(json.loads(R75_META.read_text(encoding="utf-8"))["total_infer_s"])
    r80_s20_s2_s = round(sum(r["gpu_s"] for r in _read_jsonl(R80_CALLS) if r["side_id"] == "s20_front"), 3)
    r81_s20_s2_s = round(sum(r["gpu_s_amortized"] for r in _read_jsonl(R81_CALLS) if r["side_id"] == "s20_front"), 3)

    metas = {
        k: json.loads((RAW_DIR / f"{k}_meta.json").read_text(encoding="utf-8"))
        for k in (
            "r82_s20_bf16_b4_s1", "r82_s20_bf16_b4_s2",
            "r82_s20_nf4_b4_s1", "r82_s20_nf4_b4_s2",
            "r82_fpic12_q3_s1", "r82_fpic12_q3_s2",
            "r82_fpic12_q2_s1", "r82_fpic12_q2_s2",
            "r82_fpic12_ds_s1", "r82_fpic12_ds_s2",
        )
    }

    r80_tot_s = round(r75_s20_s1_s + r80_s20_s2_s, 3)
    r81_tot_s = round(r75_s20_s1_s + r81_s20_s2_s, 3)
    bf16_tot_s = round(metas["r82_s20_bf16_b4_s1"]["total_infer_s"] + metas["r82_s20_bf16_b4_s2"]["total_infer_s"], 3)
    nf4_tot_s = round(metas["r82_s20_nf4_b4_s1"]["total_infer_s"] + metas["r82_s20_nf4_b4_s2"]["total_infer_s"], 3)

    track_a_table = [
        {
            "config": "R80 BF16 b1+b1 (baseline)",
            "s1_s": r75_s20_s1_s,
            "s2_s": r80_s20_s2_s,
            "total_s": r80_tot_s,
            "speedup_vs_r80": 1.0,
            "f1": r81_s20["micro_iou50"]["f1"],
            "macro_f1": r81_s20["macro_f1"],
        },
        {
            "config": "R81 BF16 b1 + S2-b8",
            "s1_s": r75_s20_s1_s,
            "s2_s": r81_s20_s2_s,
            "total_s": r81_tot_s,
            "speedup_vs_r80": round(r80_tot_s / r81_tot_s, 2),
            "f1": r81_s20["micro_iou50"]["f1"],
            "macro_f1": r81_s20["macro_f1"],
        },
        {
            "config": "R82 BF16 S1-b4 + S2-b8",
            "s1_s": metas["r82_s20_bf16_b4_s1"]["total_infer_s"],
            "s2_s": metas["r82_s20_bf16_b4_s2"]["total_infer_s"],
            "total_s": bf16_tot_s,
            "speedup_vs_r80": round(r80_tot_s / bf16_tot_s, 2),
            "f1": splits_summary["qwen3_r82_s1_bf16_b4"]["s20_front_111gt"]["micro_iou50"]["f1"],
            "macro_f1": splits_summary["qwen3_r82_s1_bf16_b4"]["s20_front_111gt"]["macro_f1"],
            "s1_peak_vram_mib": metas["r82_s20_bf16_b4_s1"]["peak_vram_mib"],
            "oom_fallbacks": metas["r82_s20_bf16_b4_s1"]["oom_fallbacks"],
        },
        {
            "config": "R82 NF4-LLM+BF16-Vis S1-b4 + S2-b8",
            "s1_s": metas["r82_s20_nf4_b4_s1"]["total_infer_s"],
            "s2_s": metas["r82_s20_nf4_b4_s2"]["total_infer_s"],
            "total_s": nf4_tot_s,
            "speedup_vs_r80": round(r80_tot_s / nf4_tot_s, 2),
            "f1": splits_summary["qwen3_r82_s1_nf4_b4"]["s20_front_111gt"]["micro_iou50"]["f1"],
            "macro_f1": splits_summary["qwen3_r82_s1_nf4_b4"]["s20_front_111gt"]["macro_f1"],
            "s1_peak_vram_mib": metas["r82_s20_nf4_b4_s1"]["peak_vram_mib"],
            "oom_fallbacks": metas["r82_s20_nf4_b4_s1"]["oom_fallbacks"],
        },
    ]

    costs_rows = []
    for k, m in metas.items():
        costs_rows.append({"phase": k, "calls": m["calls"], "wall_s": m["total_infer_s"], "peak_vram_mib": m["peak_vram_mib"]})

    _write_csv(R82_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R82_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r82_score_report_v1",
        "round": "phase1_round82",
        "all_dual_scorers_exact": True,
        "track_a_speedup_table": track_a_table,
        "splits": splits_summary,
        "metas": metas,
        "costs": costs_rows,
    }
    (R82_ARTIFACTS / "phase1_round82_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Summary markdown
    lines = [
        "# Phase 1 Round 82 — Full-Res `768px` Batched Stage-1 Speedup & Pure FICS-DSLR → FPIC12 Zero-Shot Cross-Domain Benchmark",
        "",
        "## 1. Track A: End-to-End Board Speedup (`s20_front`, 35 tiles, 111 GT)",
        "",
        "| Config | S1 (s) | S2 (s) | Total (s) | Speedup vs R80 | Micro-F1 | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tr in track_a_table:
        lines.append(f"| {tr['config']} | {tr['s1_s']:.1f} | {tr['s2_s']:.1f} | {tr['total_s']:.1f} | **{tr['speedup_vs_r80']:.2f}x** | **{tr['f1']:.4f}** | **{tr['macro_f1']:.4f}** |")

    lines.extend([
        "",
        "## 2. Track B: Pure FICS-DSLR → FPIC12 Zero-Shot Cross-Domain 3-Model Comparison (12 windows, 189 GT)",
        "",
        "| Model (Pure FICS-DSLR, 0 FPIC train) | TP/189 | FP | Precision | Recall | Micro-F1 | Macro-F1 | NAT6 F1 | Extra6 F1 | Weak TP (`ind/dio/tra`, /17) | Micro-AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for arm_id, has_conf in (("qwen3_r82_fpic12_cross", True), ("qwen2_r82_fpic12_cross", True), ("deepseek_r82_fpic12_cross", False)):
        s = splits_summary[arm_id]["fpic12_189gt"]
        m = s["micro_iou50"]
        n6 = splits_summary[arm_id]["nat6"]["micro_iou50"]["f1"]
        ex6 = splits_summary[arm_id]["extra6"]["micro_iou50"]["f1"]
        w = ", ".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        ap = f"{s['coco_ap']['micro_AP50']:.4f}" if has_conf else "—"
        lines.append(f"| **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{s['macro_f1']:.4f}** | {n6:.4f} | {ex6:.4f} | **{w}** | {ap} |")

    (R82_ARTIFACTS / "phase1_round82_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for tr in track_a_table:
        print(f"TRACK_A {tr['config']:34s}: total={tr['total_s']:6.1f}s ({tr['speedup_vs_r80']:.2f}x) F1={tr['f1']:.4f}")
    for arm_id in ("qwen3_r82_fpic12_cross", "qwen2_r82_fpic12_cross", "deepseek_r82_fpic12_cross"):
        s = splits_summary[arm_id]["fpic12_189gt"]
        m = s["micro_iou50"]
        w = "/".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        print(f"TRACK_B {arm_id:28s}: TP={m['tp']}/189 FP={m['fp']} F1={m['f1']:.4f} MacroF1={s['macro_f1']:.4f} Weak={w}")
    print("LOCK_AND_SCORE_R82_OK")


if __name__ == "__main__":
    main()
