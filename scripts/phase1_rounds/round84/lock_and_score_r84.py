"""Round 84 Pre-GT Lock & Full 6-Family Evaluation:
Evaluates 3 Stage-2 arms on the exact frozen 607 R83 6-board proposals (583 GT):
1. qwen3_r84_v4_rot4_tta (frozen Crop7-v4 s101, 4-view 0/90/180/270 avg probs)
2. qwen3_r84_crop7v5_1v (504px pin/silkscreen-unoccluded Crop7-v5, 1-view orig)
3. qwen3_r84_crop7v5_rot4_tta (Crop7-v5, 4-view 0/90/180/270 avg probs)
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

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R83_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213\phase1_round83_score_report.json")

R84_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213")
R84_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213")
INPUTS_DIR = R84_CACHE / "inputs"
RAW_DIR = R84_CACHE / "raw"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
CONF_TAUS = (0.0, 0.30, 0.50, 0.70, 0.85)


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _aggregate_rot4(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["crop_id"]].append(r)
    agg: Dict[str, Dict[str, Any]] = {}
    for cid, vrows in grouped.items():
        assert len(vrows) == 4, f"Expected 4 views for {cid}, got {len(vrows)}"
        mean_p7 = {k: sum(float(vr["probs_7"][k]) for vr in vrows) / 4.0 for k in VALID_7}
        pred_lbl = max(VALID_7, key=lambda k: mean_p7[k])
        agg[cid] = {
            "crop_id": cid,
            "pred_label": pred_lbl,
            "p_pred_7": round(mean_p7[pred_lbl], 6),
            "p_fg_7": round(1.0 - mean_p7["background"], 6),
            "probs_7": {k: round(v, 6) for k, v in mean_p7.items()},
        }
    return agg


def _build_arm_recs(
    arm_id: str,
    props: List[Dict[str, Any]],
    calls_by_cid: Dict[str, Dict[str, Any]],
    *,
    min_conf: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        by_side[p["side_id"]].append(p)
    out: Dict[str, Dict[str, Any]] = {}
    for sid in ALL_6_SIDES:
        s_props = by_side[sid]
        kept, dropped_bg, parse_fail, relabeled, dropped_conf = [], 0, 0, 0, 0
        for idx, p in enumerate(s_props):
            c = calls_by_cid[p["crop_id"]]
            lbl = c["pred_label"]
            if lbl == "background":
                dropped_bg += 1
                continue
            if lbl not in CANONICAL_SIX:
                parse_fail += 1
                continue
            p_pred = float(c.get("p_pred_7", 1.0))
            if p_pred < min_conf:
                dropped_conf += 1
                continue
            if lbl != p["orig_label"]:
                relabeled += 1
            kept.append(
                {
                    "label": lbl,
                    "bbox": p["bbox"],
                    "score": p_pred,
                    "p_pred_7": p_pred,
                    "p_fg_7": float(c.get("p_fg_7", 1.0)),
                    "orig_label": p["orig_label"],
                    "crop_id": p["crop_id"],
                    "prop_idx": idx,
                }
            )
        post_nms = same_class_nms(kept, iou_thresh=0.50)
        out[sid] = {
            "arm": arm_id,
            "sample_id": sid,
            "board_id": sid.split("_")[0],
            "min_conf": min_conf,
            "input_proposals": len(s_props),
            "dropped_background": dropped_bg,
            "dropped_conf": dropped_conf,
            "parse_fail": parse_fail,
            "relabeled": relabeled,
            "post_nms_count": len(post_nms),
            "predictions": post_nms,
        }
    return out


def _dual_score(arm_recs: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], sides: Tuple[str, ...], tag: str) -> Dict[str, Any]:
    recs = []
    tot_in = tot_drop = tot_relab = tot_out = tot_dconf = 0
    for sid in sides:
        pr = arm_recs[sid]
        tot_in += pr["input_proposals"]
        tot_drop += pr["dropped_background"]
        tot_dconf += pr["dropped_conf"]
        tot_relab += pr["relabeled"]
        tot_out += pr["post_nms_count"]
        recs.append(
            {
                "case_id": sid,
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
        "counts": {"input_proposals": tot_in, "dropped_bg": tot_drop, "dropped_conf": tot_dconf, "relabeled": tot_relab, "final_preds": tot_out},
    }


def main() -> None:
    R84_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    v4_in = json.loads((INPUTS_DIR / "r84_607_v4_rot4_inputs_only.json").read_text(encoding="utf-8"))
    v5_in = json.loads((INPUTS_DIR / "r84_607_v5_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert v4_in.get("gt_included") is False and v5_in.get("gt_included") is False
    props = v5_in["proposals"]
    assert len(props) == 607

    v4_calls_p = RAW_DIR / "r84_v4_rot4_calls.jsonl"
    v5_calls_p = RAW_DIR / "r84_v5_rot4_calls.jsonl"
    v4_rows = _read_jsonl(v4_calls_p)
    v5_rows = _read_jsonl(v5_calls_p)
    assert len(v4_rows) == 2428 and len(v5_rows) == 2428

    arm_maps = {
        "qwen3_r84_v4_rot4_tta": _aggregate_rot4(v4_rows),
        "qwen3_r84_crop7v5_1v": {r["crop_id"]: r for r in v5_rows if r["view"] == "orig"},
        "qwen3_r84_crop7v5_rot4_tta": _aggregate_rot4(v5_rows),
    }
    assert len(arm_maps["qwen3_r84_crop7v5_1v"]) == 607

    built_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    pred_records: List[Dict[str, Any]] = []
    for arm_id, cmap in arm_maps.items():
        built = _build_arm_recs(arm_id, props, cmap, min_conf=0.0)
        built_arms[arm_id] = built
        for sid in ALL_6_SIDES:
            pred_records.append(built[sid])

    calls_out = R84_ARTIFACTS / "calls.jsonl"
    preds_out = R84_ARTIFACTS / "predictions.jsonl"
    all_raw = v4_rows + v5_rows
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_raw:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_files = {"r84_v4_rot4_calls.jsonl": v4_calls_p, "r84_v5_rot4_calls.jsonl": v5_calls_p, "calls.jsonl": calls_out, "predictions.jsonl": preds_out}
    lock_doc = {
        "schema_version": "r84_pre_gt_lock_v1",
        "round": "phase1_round84",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_raw),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in lock_files.items()},
    }
    (R84_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock verification
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map[b["side_id"]] = {
            "width": b["image_w"],
            "height": b["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
            "ignore": [],
        }

    results_rows: List[Dict[str, Any]] = []
    splits_summary: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}

    for arm_id in ("qwen3_r84_v4_rot4_tta", "qwen3_r84_crop7v5_1v", "qwen3_r84_crop7v5_rot4_tta"):
        splits_summary[arm_id] = {}
        for split_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(built_arms[arm_id], gt_map, sides, f"{arm_id}/{split_n}")
            ap = evaluate_coco_ap(built_arms[arm_id], gt_map, sides, score_key="score")
            sc["coco_ap"] = ap
            splits_summary[arm_id][split_n] = sc
            m = sc["micro_iou50"]
            results_rows.append(
                {
                    "round": "phase1_round84",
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
                    "micro_ap50": ap["micro_AP50"],
                    "macro_map50": ap["macro_mAP50"],
                    "macro_map50_95": ap["macro_mAP50_95"],
                    "dual_match_exact": sc["dual_match_exact"],
                }
            )
        ece_stats[arm_id] = evaluate_ece_10bin(built_arms[arm_id], gt_map, ALL_6_SIDES)
        sweep_rows = []
        for tau in CONF_TAUS:
            bt = _build_arm_recs(f"{arm_id}_t{tau:.2f}", props, arm_maps[arm_id], min_conf=tau)
            st = _dual_score(bt, gt_map, ALL_6_SIDES, f"{arm_id}_t{tau:.2f}")
            m = st["micro_iou50"]
            sweep_rows.append({"tau": tau, "preds": st["counts"]["final_preds"], "tp": m["tp"], "fp": m["fp"], "precision": m["precision"], "recall": m["recall"], "micro_f1": m["f1"], "macro_f1": st["macro_f1"]})
        conf_sweep[arm_id] = sweep_rows

    v4_meta = json.loads((RAW_DIR / "r84_v4_rot4_meta.json").read_text(encoding="utf-8"))
    v5_tr_meta = json.loads((RAW_DIR / "r84_crop7v5_train_meta.json").read_text(encoding="utf-8"))
    v5_inf_meta = json.loads((RAW_DIR / "r84_v5_rot4_meta.json").read_text(encoding="utf-8"))
    costs_rows = [
        {"phase": "r84_v4_rot4_infer", "calls": 2428, "wall_s": v4_meta["total_infer_s"], "peak_vram_mib": v4_meta["peak_vram_mib"]},
        {"phase": "r84_crop7v5_train", "calls": 1680, "wall_s": v5_tr_meta["train_wall_s"], "peak_vram_mib": v5_tr_meta["peak_vram_mib"]},
        {"phase": "r84_v5_rot4_infer", "calls": 2428, "wall_s": v5_inf_meta["total_infer_s"], "peak_vram_mib": v5_inf_meta["peak_vram_mib"]},
    ]
    _write_csv(R84_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R84_ARTIFACTS / "costs.csv", costs_rows)

    r83_rep = json.loads(R83_REPORT.read_text(encoding="utf-8"))
    r83_6 = r83_rep["splits"]["6board_dslr_dev_6fam_583gt"]
    report = {
        "schema_version": "r84_score_report_v1",
        "round": "phase1_round84",
        "all_dual_scorers_exact": True,
        "r83_baseline_6fam": {
            "micro_iou50": r83_6["micro_iou50"],
            "macro_f1": r83_6["macro_f1"],
            "coco_ap": r83_6["coco_ap"],
            "per_class": r83_6["per_class"],
            "ece": r83_rep["ece_10bin"]["ece_10bin"],
        },
        "splits": splits_summary,
        "ece_10bin": ece_stats,
        "confidence_sweep": conf_sweep,
        "costs": costs_rows,
    }
    (R84_ARTIFACTS / "phase1_round84_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 84 — Weak-Class (`transistor/inductor/diode`) & 4-View Rotation-TTA Study (`607` Frozen R83 Proposals, `583` GT)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 | ECE | Weak TP (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    r83_w = ", ".join(f"{c[:3]}:{r83_6['per_class'][c]['tp']}/{r83_6['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
    lines.append(f"| R83 `crop7_v4` (1v baseline) | {r83_6['micro_iou50']['tp']} | {r83_6['micro_iou50']['fp']} | {r83_6['micro_iou50']['f1']:.4f} | {r83_6['macro_f1']:.4f} | {r83_6['coco_ap']['micro_AP50']:.4f} | {r83_6['coco_ap']['macro_mAP50_95']:.4f} | {r83_rep['ece_10bin']['ece_10bin']:.4f} | {r83_w} |")
    for arm_id in ("qwen3_r84_v4_rot4_tta", "qwen3_r84_crop7v5_1v", "qwen3_r84_crop7v5_rot4_tta"):
        s = splits_summary[arm_id]["6board_dslr_dev_6fam_583gt"]
        m = s["micro_iou50"]
        ap = s["coco_ap"]
        w = ", ".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(f"| **{arm_id}** | **{m['tp']}** | {m['fp']} | **{m['f1']:.4f}** | **{s['macro_f1']:.4f}** | **{ap['micro_AP50']:.4f}** | **{ap['macro_mAP50_95']:.4f}** | {ece_stats[arm_id]['ece_10bin']:.4f} | **{w}** |")

    (R84_ARTIFACTS / "phase1_round84_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for arm_id in ("qwen3_r84_v4_rot4_tta", "qwen3_r84_crop7v5_1v", "qwen3_r84_crop7v5_rot4_tta"):
        s = splits_summary[arm_id]["6board_dslr_dev_6fam_583gt"]
        m = s["micro_iou50"]
        ap = s["coco_ap"]
        w = "/".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        print(f"R84 {arm_id:28s}: TP={m['tp']}/583 FP={m['fp']} MicroF1={m['f1']:.4f} MacroF1={s['macro_f1']:.4f} AP50={ap['micro_AP50']:.4f} mAP={ap['macro_mAP50_95']:.4f} Weak={w}")
    print("LOCK_AND_SCORE_R84_OK")


if __name__ == "__main__":
    main()
