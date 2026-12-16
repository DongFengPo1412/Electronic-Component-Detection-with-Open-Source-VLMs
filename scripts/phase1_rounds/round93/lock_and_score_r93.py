"""Round 93 Step 3a: Pre-GT Lock & Dual-Scorer Evaluation on s20_front (111 GT):
- Stage-1 & Stage-2 arms for Qwen2 Matched-Scale Sub-448 (qwen2_r93_s1_sub448) paired with frozen R81 v4 & R91 v6 (1v / Rot4)
- Pure-VLM Multi-Scale Union Pyramid: (R76 T768 + R93 Sub448) refined by R81 v4 / R91 v6 Rot4
- Size-bucket Stage-1 geometry recall (<64px [65 GT], 64-128px, 128-256px, >=256px), Oracle ceiling, 3-bucket FP split, COCO AP, 10-bin ECE.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R89_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R89_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _dual_score  # noqa: E402
from lock_and_score_r89 import _q2_s20_size_geom  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R81_Q2_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")
R91_V6_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_v6_rot4_calls.jsonl")
R89_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213\phase1_round89_score_report.json")
R91_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213\phase1_round91_score_report.json")

R93_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213")
R93_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213")
RAW_DIR = R93_CACHE / "raw"
INPUTS_DIR = R93_CACHE / "inputs"


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _apply_s2(props: List[Dict[str, Any]], calls_by_cid: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept = []
    for p in props:
        c = calls_by_cid[p["crop_id"]]
        lbl = c["pred_label"]
        if lbl not in CANONICAL_SIX:
            continue
        kept.append({"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
    return same_class_nms(kept, iou_thresh=0.50)


def _union_proposals(t768_props: List[Dict[str, Any]], sub_props: List[Dict[str, Any]], iou_dedup: float = 0.70) -> List[Dict[str, Any]]:
    out = [{"label": p["orig_label"], "bbox": p["bbox"], "score": 1.0, "source": "t768"} for p in t768_props]
    for sp in sub_props:
        if any(cleanroom_box_iou(sp["bbox"], tp["bbox"]) >= iou_dedup for tp in out):
            continue
        out.append({"label": sp["orig_label"], "bbox": sp["bbox"], "score": 1.0, "source": "sub448"})
    return out


def main() -> None:
    R93_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R93_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw outputs and Pre-GT Lock ==============
    s1_raw_p = RAW_DIR / "r93_q2_s20_sub448_s1_calls.jsonl"
    v4_raw_p = RAW_DIR / "r93_q2_sub448_s2_v4_rot4_calls.jsonl"
    v6_raw_p = RAW_DIR / "r93_q2_sub448_s2_v6_rot4_calls.jsonl"
    s1_rows = _read_jsonl(s1_raw_p)
    v4_rows = _read_jsonl(v4_raw_p)
    v6_rows = _read_jsonl(v6_raw_p)

    prop_doc = json.loads((RAW_DIR / "r93_q2_s20_sub448_proposals.json").read_text(encoding="utf-8"))
    sub_in = json.loads((INPUTS_DIR / "r93_q2_s20_sub448_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert sub_in.get("gt_included") is False
    sub_props = sub_in["proposals"]

    agg_sub_v4 = _aggregate_rot4(v4_rows)
    sub_v4_1v = {r["crop_id"]: r for r in v4_rows if r["view"] == "orig"}
    agg_sub_v6 = _aggregate_rot4(v6_rows)
    sub_v6_1v = {r["crop_id"]: r for r in v6_rows if r["view"] == "orig"}

    # R76 T768 s20_front proposals + R81/R85 v4 and R91 v6 calls
    t768_props = [p for p in json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"] if p["side_id"] == "s20_front"]
    t768_v4_agg = _aggregate_rot4(
        [r for r in _read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS) if r["side_id"] == "s20_front"]
    )
    t768_v6_agg = _aggregate_rot4([r for r in _read_jsonl(R91_V6_CALLS) if r["side_id"] == "s20_front"])

    s1_boxes = [{"label": p["label"], "bbox": p["bbox"], "score": float(p.get("score", 1.0))} for p in prop_doc["post_nms_boxes"]]
    sub_v4_1v_boxes = _apply_s2(sub_props, sub_v4_1v)
    sub_v4_rot4_boxes = _apply_s2(sub_props, agg_sub_v4)
    sub_v6_1v_boxes = _apply_s2(sub_props, sub_v6_1v)
    sub_v6_rot4_boxes = _apply_s2(sub_props, agg_sub_v6)

    t768_v4_boxes = _apply_s2(t768_props, t768_v4_agg)
    t768_v6_boxes = _apply_s2(t768_props, t768_v6_agg)
    union_props = _union_proposals(t768_props, sub_props, iou_dedup=0.70)
    union_v4_rot4_boxes = same_class_nms(t768_v4_boxes + sub_v4_rot4_boxes, iou_thresh=0.50)
    union_v6_rot4_boxes = same_class_nms(t768_v6_boxes + sub_v6_rot4_boxes, iou_thresh=0.50)

    arms_boxes: Dict[str, tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {
        "qwen2_r93_s20_sub448_s1": (sub_props, s1_boxes),
        "qwen2_r93_s20_sub448_v4_1v": (sub_props, sub_v4_1v_boxes),
        "qwen2_r93_s20_sub448_v4_rot4": (sub_props, sub_v4_rot4_boxes),
        "qwen2_r93_s20_sub448_v6_1v": (sub_props, sub_v6_1v_boxes),
        "qwen2_r93_s20_sub448_v6_rot4": (sub_props, sub_v6_rot4_boxes),
        "qwen2_r93_s20_union_v4_rot4": (union_props, union_v4_rot4_boxes),
        "qwen2_r93_s20_union_v6_rot4": (union_props, union_v6_rot4_boxes),
    }

    lock_files: Dict[str, Path] = {
        "r93_q2_s20_sub448_s1_calls.jsonl": s1_raw_p,
        "r93_q2_sub448_s2_v4_rot4_calls.jsonl": v4_raw_p,
        "r93_q2_sub448_s2_v6_rot4_calls.jsonl": v6_raw_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    built_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for aid, (props_list, boxes) in arms_boxes.items():
        rec = {
            "arm": aid, "sample_id": "s20_front", "board_id": "s20",
            "input_proposals": len(props_list), "dropped_background": max(0, len(props_list) - len(boxes)),
            "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
            "post_nms_count": len(boxes), "predictions": boxes,
        }
        built_by_arm[aid] = {"s20_front": rec}
        p = preds_dir / f"{aid}.jsonl"
        p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.append(rec)

    all_calls = s1_rows + v4_rows + v6_rows
    calls_out = R93_ARTIFACTS / "calls.jsonl"
    preds_out = R93_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r93_pre_gt_lock_v1",
        "round": "phase1_round93",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R93_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open sealed s20_front GT strictly AFTER lock verification ==============
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        if b["side_id"] == "s20_front":
            assert_not_sealed_board(b["board_id"])
            gt_map["s20_front"] = {
                "width": b["image_w"], "height": b["image_h"],
                "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
                "ignore": [],
            }
    s20_gts = gt_map["s20_front"]["boxes"]
    assert len(s20_gts) == 111

    results_rows: List[Dict[str, Any]] = []
    arm_reports: Dict[str, Any] = {}
    for aid, (props_list, pred_boxes) in arms_boxes.items():
        sc = _dual_score(built_by_arm[aid], gt_map, ("s20_front",), aid)
        sc["coco_ap"] = evaluate_coco_ap(built_by_arm[aid], gt_map, ("s20_front",), score_key="score")
        sc["ece"] = evaluate_ece_10bin(built_by_arm[aid], gt_map, ("s20_front",))["ece_10bin"]
        sc["diag_size_fp"] = _q2_s20_size_geom(props_list, pred_boxes, s20_gts)
        gtp = sc["diag_size_fp"]["stage1_geom_tp"]
        miss = 111 - gtp
        sc["oracle_s2_f1_ceiling"] = round(2 * gtp / (2 * gtp + miss), 6) if (2 * gtp + miss) > 0 else 0.0
        arm_reports[aid] = sc
        m = sc["micro_iou50"]
        results_rows.append({
            "round": "phase1_round93", "track": "qwen2_sub448_s1", "split": "s20_front_111gt", "arm": aid,
            "gt_total": 111, **m, "macro_f1_6cls": sc["macro_f1"],
            "stage1_geom_tp": gtp, "lt64_tp": sc["diag_size_fp"]["size_buckets"]["<64px"]["stage1_geom_tp"],
            "dual_match_exact": True,
        })

    # Reference baselines from R89 & R91
    r89 = json.loads(R89_REPORT.read_text(encoding="utf-8"))
    r89_zs = r89["track_b_qwen2_sub448_s20"]["qwen2_r89_s20_sub448_2stage"]
    r89_t768 = r89["track_b_qwen2_sub448_s20"]["qwen2_r81_s20_t768_2stage_ref"]
    t768_v6_rec = {
        "s20_front": {
            "sample_id": "s20_front", "input_proposals": len(t768_props),
            "dropped_background": max(0, len(t768_props) - len(t768_v6_boxes)),
            "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
            "post_nms_count": len(t768_v6_boxes), "predictions": t768_v6_boxes,
        }
    }
    t768_v6_sc = _dual_score(t768_v6_rec, gt_map, ("s20_front",), "qwen2_r91_s20_t768_v6_rot4")
    t768_v6_sc["diag_size_fp"] = _q2_s20_size_geom(t768_props, t768_v6_boxes, s20_gts)

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r93_q2_s1_sub448_train_meta.json", "qwen2_train_s1_sub448"),
        _mcost(RAW_DIR / "r93_q2_s20_sub448_s1_meta.json", "qwen2_infer_s1_sub448_140tiles"),
        _mcost(RAW_DIR / "r93_q2_sub448_s2_v4_meta.json", "qwen2_infer_sub448_s2_v4_rot4"),
        _mcost(RAW_DIR / "r93_q2_sub448_s2_v6_meta.json", "qwen2_infer_sub448_s2_v6_rot4"),
    ]
    _write_csv(R93_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R93_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r93_score_report_v1",
        "round": "phase1_round93",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "refs_s20_front": {
            "r81_t768_v4_1v": r89_t768,
            "r89_zeroshot_sub448_v4_1v": r89_zs,
            "r91_t768_v6_rot4": t768_v6_sc,
        },
        "costs": costs_rows,
    }
    (R93_ARTIFACTS / "phase1_round93_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 93 — `Qwen2-VL-2B` Matched-Scale `Sub-448` Stage-1 Fine-Tuning (`s20_front`, `111 GT`)",
        "",
        "| Arm | Props | GeomTP (`<64px`) | Oracle Ceiling | TP/111 | FP | Micro-F1 | Macro-F1 | ECE |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        f"| `R81 Native T768 + v4 (ref)` | {r89_t768['diag_size_fp']['proposals']} | {r89_t768['diag_size_fp']['stage1_geom_tp']}/111 ({r89_t768['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65) | — | {r89_t768['micro_iou50']['tp']} | {r89_t768['micro_iou50']['fp']} | **{r89_t768['micro_iou50']['f1']:.4f}** | {r89_t768['macro_f1']:.4f} | — |",
        f"| `R89 Zero-Shot Sub448 + v4 (ref)` | {r89_zs['diag_size_fp']['proposals']} | {r89_zs['diag_size_fp']['stage1_geom_tp']}/111 ({r89_zs['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65) | — | {r89_zs['micro_iou50']['tp']} | {r89_zs['micro_iou50']['fp']} | **{r89_zs['micro_iou50']['f1']:.4f}** | {r89_zs['macro_f1']:.4f} | — |",
        f"| `R91 Native T768 + v6 Rot4 (ref)` | {len(t768_props)} | {t768_v6_sc['diag_size_fp']['stage1_geom_tp']}/111 ({t768_v6_sc['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65) | — | {t768_v6_sc['micro_iou50']['tp']} | {t768_v6_sc['micro_iou50']['fp']} | **{t768_v6_sc['micro_iou50']['f1']:.4f}** | {t768_v6_sc['macro_f1']:.4f} | — |",
    ]
    for aid in arms_boxes:
        sc = arm_reports[aid]
        d = sc["diag_size_fp"]
        m = sc["micro_iou50"]
        lines.append(
            f"| `{aid}` | {d['proposals']} | **{d['stage1_geom_tp']}/111** (**{d['size_buckets']['<64px']['stage1_geom_tp']}/65**) | "
            f"{sc['oracle_s2_f1_ceiling']:.4f} | {m['tp']} | {m['fp']} | **{m['f1']:.4f}** | **{sc['macro_f1']:.4f}** | {sc['ece']:.4f} |"
        )
    (R93_ARTIFACTS / "phase1_round93_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_s1 = arm_reports["qwen2_r93_s20_sub448_s1"]
    b_v6 = arm_reports["qwen2_r93_s20_sub448_v6_rot4"]
    b_un = arm_reports["qwen2_r93_s20_union_v6_rot4"]
    (R93_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **r93_sub448_s1**: GeomTP={b_s1['diag_size_fp']['stage1_geom_tp']}/111 (<64px={b_s1['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65), Oracle={b_s1['oracle_s2_f1_ceiling']:.4f}, F1={b_s1['micro_iou50']['f1']:.4f}",
            f"- **r93_sub448_v6_rot4**: TP={b_v6['micro_iou50']['tp']}/111, FP={b_v6['micro_iou50']['fp']}, Micro-F1={b_v6['micro_iou50']['f1']:.4f}, Macro-F1={b_v6['macro_f1']:.4f}",
            f"- **r93_multiscale_union_v6_rot4**: GeomTP={b_un['diag_size_fp']['stage1_geom_tp']}/111 (<64px={b_un['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65), Micro-F1={b_un['micro_iou50']['f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(
        f"R93_Q2_SUB448 s1_geom={b_s1['diag_size_fp']['stage1_geom_tp']}/111(<64={b_s1['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65) "
        f"sub_v6={b_v6['micro_iou50']['f1']:.4f} union_v6={b_un['micro_iou50']['f1']:.4f}(geom={b_un['diag_size_fp']['stage1_geom_tp']}/111)"
    )
    print("LOCK_AND_SCORE_R93_OK")


if __name__ == "__main__":
    main()
