"""Round 81 Pre-GT Lock & Full Evaluation:
1. Pre-GT SHA-256 lock of all raw JSONLs + standardized prediction files before reading sealed GT.
2. Dual-scorer exact evaluation (repo_r41 == cleanroom_v1) for:
   - Qwen3 batched-8 vs batch-1 (6 boards, 583 GT & 5-fresh 472 GT)
   - Qwen3 Stage-1 Resolution Pareto (768 vs 512 vs 384 on s4_front + s20_front, 163 GT)
   - Qwen2 symmetric Crop7-v4 (6 boards, 583 GT & 5-fresh 472 GT vs R77 Crop7-v2)
3. Exact COCO-style 101-pt AP50, AP75, mAP50-95 (Macro 6-cls + Micro), 10-bin ECE, and confidence threshold sweep.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_infer_meta.json")
R77_Q3_S1_S4 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\raw\r77_qwen3_s1_s4_front_calls.jsonl")
R77_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213\r77_summary.json")
R80_PROPS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\corpus\r80_6board_608_inputs_only.json")
R80_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_calls.jsonl")
R80_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round80-20261213\r80_summary.json")

R81_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213")
R81_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213")
RAW_DIR = R81_CACHE / "raw"
INPUTS_DIR = R81_CACHE / "inputs"

ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
PARETO_SIDES = ("s4_front", "s20_front")
COCO_IOUS = [round(0.50 + 0.05 * k, 2) for k in range(10)]
CONF_TAUS = (0.0, 0.30, 0.50, 0.70, 0.85, 0.95)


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


def _build_arm_side_records(
    arm_id: str,
    sides: Tuple[str, ...],
    props: List[Dict[str, Any]],
    calls_by_cid: Dict[str, Dict[str, Any]],
    *,
    min_conf: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    props_by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        props_by_side[p["side_id"]].append(p)

    out: Dict[str, Dict[str, Any]] = {}
    for sid in sides:
        s_props = props_by_side.get(sid, [])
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
                    "p_bg_7": float(c.get("p_bg_7", 0.0)),
                    "p_pred_full": float(c.get("p_pred_full", p_pred)),
                    "margin_top2": float(c.get("margin_top2", 0.0)),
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


def compute_101pt_ap(tp_flags: List[int], fp_flags: List[int], n_gt: int) -> float:
    if n_gt <= 0 or not tp_flags:
        return 0.0
    tp_cum = 0
    fp_cum = 0
    precs: List[float] = []
    recs: List[float] = []
    for t, f in zip(tp_flags, fp_flags):
        tp_cum += t
        fp_cum += f
        precs.append(tp_cum / max(1, tp_cum + fp_cum))
        recs.append(tp_cum / n_gt)
    # Right-to-left envelope
    env = [0.0] * len(precs)
    mx = 0.0
    for i in range(len(precs) - 1, -1, -1):
        if precs[i] > mx:
            mx = precs[i]
        env[i] = mx
    ap_sum = 0.0
    j = 0
    for k in range(101):
        r_thr = k / 100.0
        while j < len(recs) and recs[j] < r_thr:
            j += 1
        ap_sum += env[j] if j < len(recs) else 0.0
    return ap_sum / 101.0


def evaluate_coco_ap(
    arm_side_recs: Dict[str, Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    sides: Tuple[str, ...],
    *,
    score_key: str = "score",
) -> Dict[str, Any]:
    # Pre-collect GT per side and per class
    gt_by_side_cls: Dict[Tuple[str, str], List[List[float]]] = defaultdict(list)
    gt_cnt_cls: Dict[str, int] = defaultdict(int)
    for sid in sides:
        for b in gt_map[sid]["boxes"]:
            gt_by_side_cls[(sid, b["label"])].append(b["bbox_xyxy"])
            gt_cnt_cls[b["label"]] += 1

    # Gather predictions globally sorted by score desc (with deterministic tie-break)
    preds_by_cls: Dict[str, List[Tuple[float, str, int, List[float]]]] = defaultdict(list)
    all_preds: List[Tuple[float, str, str, int, List[float]]] = []
    for sid in sides:
        for pi, p in enumerate(arm_side_recs[sid]["predictions"]):
            sc = 1.0 if score_key == "ones" else float(p.get(score_key, p.get("score", 1.0)))
            preds_by_cls[p["label"]].append((sc, sid, pi, p["bbox"]))
            all_preds.append((sc, p["label"], sid, pi, p["bbox"]))

    for c in CANONICAL_SIX:
        preds_by_cls[c].sort(key=lambda x: (-x[0], x[1], x[2]))
    all_preds.sort(key=lambda x: (-x[0], x[2], x[3]))

    per_class_iou: Dict[str, Dict[str, float]] = {c: {} for c in CANONICAL_SIX}
    micro_by_iou: Dict[str, float] = {}

    for thr in COCO_IOUS:
        thr_k = f"{thr:.2f}"
        # Per-class AP
        for c in CANONICAL_SIX:
            used: Dict[str, List[bool]] = {sid: [False] * len(gt_by_side_cls[(sid, c)]) for sid in sides}
            tp_f, fp_f = [], []
            for _sc, sid, _pi, pbox in preds_by_cls[c]:
                cands = gt_by_side_cls[(sid, c)]
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(cands):
                    if used[sid][j]:
                        continue
                    iou = cleanroom_box_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j >= 0 and best_iou >= thr:
                    used[sid][best_j] = True
                    tp_f.append(1)
                    fp_f.append(0)
                else:
                    tp_f.append(0)
                    fp_f.append(1)
            per_class_iou[c][thr_k] = round(compute_101pt_ap(tp_f, fp_f, gt_cnt_cls[c]), 4)

        # Class-aware Micro-AP across all 6 classes pooled
        used_m: Dict[Tuple[str, str], List[bool]] = {(sid, c): [False] * len(gt_by_side_cls[(sid, c)]) for sid in sides for c in CANONICAL_SIX}
        tp_m, fp_m = [], []
        for _sc, c, sid, _pi, pbox in all_preds:
            cands = gt_by_side_cls[(sid, c)]
            best_iou, best_j = 0.0, -1
            for j, gbox in enumerate(cands):
                if used_m[(sid, c)][j]:
                    continue
                iou = cleanroom_box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= thr:
                used_m[(sid, c)][best_j] = True
                tp_m.append(1)
                fp_m.append(0)
            else:
                tp_m.append(0)
                fp_m.append(1)
        micro_by_iou[thr_k] = round(compute_101pt_ap(tp_m, fp_m, sum(gt_cnt_cls.values())), 4)

    per_class_summary = {}
    for c in CANONICAL_SIX:
        ap50 = per_class_iou[c]["0.50"]
        ap75 = per_class_iou[c]["0.75"]
        map50_95 = round(sum(per_class_iou[c][f"{t:.2f}"] for t in COCO_IOUS) / len(COCO_IOUS), 4)
        per_class_summary[c] = {"gt": gt_cnt_cls[c], "AP50": ap50, "AP75": ap75, "AP50_95": map50_95}

    macro_ap50 = round(sum(per_class_summary[c]["AP50"] for c in CANONICAL_SIX) / len(CANONICAL_SIX), 4)
    macro_ap75 = round(sum(per_class_summary[c]["AP75"] for c in CANONICAL_SIX) / len(CANONICAL_SIX), 4)
    macro_map = round(sum(per_class_summary[c]["AP50_95"] for c in CANONICAL_SIX) / len(CANONICAL_SIX), 4)
    micro_ap50 = micro_by_iou["0.50"]
    micro_ap75 = micro_by_iou["0.75"]
    micro_map = round(sum(micro_by_iou[f"{t:.2f}"] for t in COCO_IOUS) / len(COCO_IOUS), 4)

    return {
        "score_key": score_key,
        "gt_total": sum(gt_cnt_cls.values()),
        "pred_total": len(all_preds),
        "macro_mAP50": macro_ap50,
        "macro_mAP75": macro_ap75,
        "macro_mAP50_95": macro_map,
        "micro_AP50": micro_ap50,
        "micro_AP75": micro_ap75,
        "micro_mAP50_95": micro_map,
        "per_class": per_class_summary,
    }


def evaluate_ece_10bin(
    arm_side_recs: Dict[str, Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    sides: Tuple[str, ...],
) -> Dict[str, Any]:
    gt_by_side_cls: Dict[Tuple[str, str], List[List[float]]] = defaultdict(list)
    for sid in sides:
        for b in gt_map[sid]["boxes"]:
            gt_by_side_cls[(sid, b["label"])].append(b["bbox_xyxy"])

    confs_correct: List[Tuple[float, int]] = []
    for sid in sides:
        preds = sorted(arm_side_recs[sid]["predictions"], key=lambda x: -float(x["score"]))
        used: Dict[str, List[bool]] = {c: [False] * len(gt_by_side_cls[(sid, c)]) for c in CANONICAL_SIX}
        for p in preds:
            c = p["label"]
            cands = gt_by_side_cls[(sid, c)]
            best_iou, best_j = 0.0, -1
            for j, gbox in enumerate(cands):
                if used[c][j]:
                    continue
                iou = cleanroom_box_iou(p["bbox"], gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            ok = 0
            if best_j >= 0 and best_iou >= 0.50:
                used[c][best_j] = True
                ok = 1
            confs_correct.append((float(p["score"]), ok))

    n = len(confs_correct)
    if n == 0:
        return {"n_preds": 0, "ece_10bin": 0.0, "accuracy": 0.0, "mean_conf": 0.0, "bins": []}

    bins_out = []
    ece = 0.0
    for bi in range(10):
        lo, hi = bi * 0.1, (bi + 1) * 0.1
        in_bin = [(c, y) for (c, y) in confs_correct if (c >= lo and (c < hi or (bi == 9 and c <= 1.0001)))]
        if not in_bin:
            continue
        cnt = len(in_bin)
        acc = sum(y for _, y in in_bin) / cnt
        mc = sum(c for c, _ in in_bin) / cnt
        ece += (cnt / n) * abs(acc - mc)
        bins_out.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": cnt, "acc": round(acc, 4), "mean_conf": round(mc, 4)})

    return {
        "n_preds": n,
        "ece_10bin": round(ece, 4),
        "accuracy": round(sum(y for _, y in confs_correct) / n, 4),
        "mean_conf": round(sum(c for c, _ in confs_correct) / n, 4),
        "bins": bins_out,
    }


def _dual_score_split(arm_side_recs: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], sides: Tuple[str, ...], tag: str) -> Dict[str, Any]:
    recs = []
    tot_in = tot_drop = tot_relab = tot_out = tot_dconf = 0
    for sid in sides:
        pr = arm_side_recs[sid]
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
        "counts": {
            "input_proposals": tot_in,
            "dropped_bg": tot_drop,
            "dropped_conf": tot_dconf,
            "relabeled": tot_relab,
            "final_preds": tot_out,
        },
    }


def main() -> None:
    R81_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Load GT-free inputs & raw calls
    q3_props_doc = json.loads(R80_PROPS.read_text(encoding="utf-8"))
    q2_props_doc = json.loads((INPUTS_DIR / "r81_q2_6board_550_ctx18_inputs_only.json").read_text(encoding="utf-8"))
    p512_props_doc = json.loads((INPUTS_DIR / "r81_pareto_512_s2_inputs_only.json").read_text(encoding="utf-8"))
    p384_props_doc = json.loads((INPUTS_DIR / "r81_pareto_384_s2_inputs_only.json").read_text(encoding="utf-8"))
    for d in (q3_props_doc, q2_props_doc, p512_props_doc, p384_props_doc):
        assert d.get("gt_included") is False

    q3_b8_p = RAW_DIR / "r81_q3_608_batch8_conf_calls.jsonl"
    q2_p = RAW_DIR / "r81_q2_550_crop7v4_conf_calls.jsonl"
    p512_s1_p = RAW_DIR / "r81_pareto_512_s1_calls.jsonl"
    p512_s2_p = RAW_DIR / "r81_pareto_512_s2_calls.jsonl"
    p384_s1_p = RAW_DIR / "r81_pareto_384_s1_calls.jsonl"
    p384_s2_p = RAW_DIR / "r81_pareto_384_s2_calls.jsonl"

    q3_b8_calls = _read_jsonl(q3_b8_p)
    q2_calls = _read_jsonl(q2_p)
    p512_s1_calls = _read_jsonl(p512_s1_p)
    p512_s2_calls = _read_jsonl(p512_s2_p)
    p384_s1_calls = _read_jsonl(p384_s1_p)
    p384_s2_calls = _read_jsonl(p384_s2_p)
    assert len(q3_b8_calls) == 608
    assert len(q2_calls) == 550
    assert len(p512_s1_calls) == 101 and len(p384_s1_calls) == 101

    arm_configs = {
        "qwen3_r81_crop7v4_b8": (ALL_6_SIDES, q3_props_doc["proposals"], {c["crop_id"]: c for c in q3_b8_calls}),
        "qwen3_r81_pareto512": (PARETO_SIDES, p512_props_doc["proposals"], {c["crop_id"]: c for c in p512_s2_calls}),
        "qwen3_r81_pareto384": (PARETO_SIDES, p384_props_doc["proposals"], {c["crop_id"]: c for c in p384_s2_calls}),
        "qwen2_r81_crop7v4": (ALL_6_SIDES, q2_props_doc["proposals"], {c["crop_id"]: c for c in q2_calls}),
    }

    built_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    pred_records: List[Dict[str, Any]] = []
    for arm_id, (sides, props, cmap) in arm_configs.items():
        built = _build_arm_side_records(arm_id, sides, props, cmap, min_conf=0.0)
        built_arms[arm_id] = built
        for sid in sides:
            pred_records.append(built[sid])

    calls_out = R81_ARTIFACTS / "calls.jsonl"
    preds_out = R81_ARTIFACTS / "predictions.jsonl"
    all_raw_calls = q3_b8_calls + p512_s1_calls + p512_s2_calls + p384_s1_calls + p384_s2_calls + q2_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_raw_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    raw_files = {
        "r81_q3_608_batch8_conf_calls.jsonl": q3_b8_p,
        "r81_pareto_512_s1_calls.jsonl": p512_s1_p,
        "r81_pareto_512_s2_calls.jsonl": p512_s2_p,
        "r81_pareto_384_s1_calls.jsonl": p384_s1_p,
        "r81_pareto_384_s2_calls.jsonl": p384_s2_p,
        "r81_q2_550_crop7v4_conf_calls.jsonl": q2_p,
        "calls.jsonl": calls_out,
        "predictions.jsonl": preds_out,
    }
    lock_doc = {
        "schema_version": "r81_pre_gt_lock_v1",
        "round": "phase1_round81",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_raw_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in raw_files.items()},
    }
    (R81_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # 2. Open sealed GT strictly AFTER pre-GT lock verification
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

    # 3. Dual-scorer splits & results.csv
    results_rows: List[Dict[str, Any]] = []
    splits_summary: Dict[str, Any] = {}

    for arm_id, split_list in (
        ("qwen3_r81_crop7v4_b8", (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES), ("pareto_s4_s20_163gt", PARETO_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES)),
        ("qwen2_r81_crop7v4", (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES)),
        ("qwen3_r81_pareto512", (("pareto_s4_s20_163gt", PARETO_SIDES), ("s4_front", ("s4_front",)), ("s20_front", ("s20_front",)))),
        ("qwen3_r81_pareto384", (("pareto_s4_s20_163gt", PARETO_SIDES), ("s4_front", ("s4_front",)), ("s20_front", ("s20_front",)))),
    ):
        splits_summary[arm_id] = {}
        for split_n, sides in split_list:
            sc = _dual_score_split(built_arms[arm_id], gt_map, sides, f"{arm_id}/{split_n}")
            splits_summary[arm_id][split_n] = sc
            m = sc["micro_iou50"]
            results_rows.append(
                {
                    "round": "phase1_round81",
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
                    "iou75_tp": sc["iou75"]["tp"],
                    "geom_1to1_tp": sc["geom_1to1_tp"],
                    "final_preds": sc["counts"]["final_preds"],
                    "dual_match_exact": sc["dual_match_exact"],
                }
            )

    # 4. COCO AP50 / AP75 / mAP50-95, ECE, and confidence sweep for Qwen3 & Qwen2 on 6-Fam 583 GT
    coco_ap: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}

    for arm_id in ("qwen3_r81_crop7v4_b8", "qwen2_r81_crop7v4"):
        coco_ap[arm_id] = {
            "score_p_pred_7": evaluate_coco_ap(built_arms[arm_id], gt_map, ALL_6_SIDES, score_key="score"),
            "score_p_fg_7": evaluate_coco_ap(built_arms[arm_id], gt_map, ALL_6_SIDES, score_key="p_fg_7"),
            "score_unranked": evaluate_coco_ap(built_arms[arm_id], gt_map, ALL_6_SIDES, score_key="ones"),
        }
        ece_stats[arm_id] = evaluate_ece_10bin(built_arms[arm_id], gt_map, ALL_6_SIDES)

        sides, props, cmap = arm_configs[arm_id]
        sweep_rows = []
        for tau in CONF_TAUS:
            recs_tau = _build_arm_side_records(f"{arm_id}_tau{tau:.2f}", sides, props, cmap, min_conf=tau)
            sc_tau = _dual_score_split(recs_tau, gt_map, ALL_6_SIDES, f"{arm_id}_tau{tau:.2f}")
            m = sc_tau["micro_iou50"]
            sweep_rows.append(
                {
                    "tau": tau,
                    "preds": sc_tau["counts"]["final_preds"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "micro_f1": m["f1"],
                    "macro_f1": sc_tau["macro_f1"],
                }
            )
        conf_sweep[arm_id] = sweep_rows

    # Also compute AP50 for Pareto arms (s4_front + s20_front, 163 GT)
    pareto_ap = {
        arm_id: evaluate_coco_ap(built_arms[arm_id], gt_map, PARETO_SIDES, score_key="score")
        for arm_id in ("qwen3_r81_crop7v4_b8", "qwen3_r81_pareto512", "qwen3_r81_pareto384")
    }

    # 5. Costs & Pareto Frontier assembly (using exact observed R75/R77 768px + R80 b1 + R81 runs)
    q3_b8_meta = json.loads((RAW_DIR / "r81_q3_608_batch8_conf_meta.json").read_text(encoding="utf-8"))
    p512_s1_meta = json.loads((RAW_DIR / "r81_pareto_512_s1_meta.json").read_text(encoding="utf-8"))
    p512_s2_meta = json.loads((RAW_DIR / "r81_pareto_512_s2_meta.json").read_text(encoding="utf-8"))
    p384_s1_meta = json.loads((RAW_DIR / "r81_pareto_384_s1_meta.json").read_text(encoding="utf-8"))
    p384_s2_meta = json.loads((RAW_DIR / "r81_pareto_384_s2_meta.json").read_text(encoding="utf-8"))
    q2_tr_meta = json.loads((RAW_DIR / "r81_q2_crop7v4_train_meta.json").read_text(encoding="utf-8"))
    q2_inf_meta = json.loads((RAW_DIR / "r81_q2_550_crop7v4_conf_meta.json").read_text(encoding="utf-8"))

    r75_s20_s1_s = float(json.loads(R75_META.read_text(encoding="utf-8"))["total_infer_s"])
    r77_s4_s1_s = sum(r["gpu_s"] for r in _read_jsonl(R77_Q3_S1_S4))
    q3_768_s1_s = round(r75_s20_s1_s + r77_s4_s1_s, 3)
    q3_768_s2_b8_s = round(sum(r["gpu_s_amortized"] for r in q3_b8_calls if r["side_id"] in PARETO_SIDES), 3)
    r80_b1_calls = _read_jsonl(R80_CALLS)
    q3_768_s2_b1_s = round(sum(r["gpu_s"] for r in r80_b1_calls if r["side_id"] in PARETO_SIDES), 3)

    pareto_table = [
        {
            "config": "Research-768px + S2-Batch1 (R80)",
            "s1_res": 768,
            "s2_batch": 1,
            "s1_s_101tiles": q3_768_s1_s,
            "s2_s": q3_768_s2_b1_s,
            "total_s_2boards": round(q3_768_s1_s + q3_768_s2_b1_s, 3),
            "sec_per_tile": round((q3_768_s1_s + q3_768_s2_b1_s) / 101.0, 2),
            "micro_f1_163gt": None,  # populated from pareto_s4_s20_163gt below (b1 ~ b8)
            "macro_f1_163gt": None,
            "micro_ap50_163gt": None,
        },
        {
            "config": "Research-768px + S2-Batch8 (R81)",
            "s1_res": 768,
            "s2_batch": 8,
            "s1_s_101tiles": q3_768_s1_s,
            "s2_s": q3_768_s2_b8_s,
            "total_s_2boards": round(q3_768_s1_s + q3_768_s2_b8_s, 3),
            "sec_per_tile": round((q3_768_s1_s + q3_768_s2_b8_s) / 101.0, 2),
            "micro_f1_163gt": splits_summary["qwen3_r81_crop7v4_b8"]["pareto_s4_s20_163gt"]["micro_iou50"]["f1"],
            "macro_f1_163gt": splits_summary["qwen3_r81_crop7v4_b8"]["pareto_s4_s20_163gt"]["macro_f1"],
            "micro_ap50_163gt": pareto_ap["qwen3_r81_crop7v4_b8"]["micro_AP50"],
        },
        {
            "config": "Scaled-512px + S2-Batch8 (R81)",
            "s1_res": 512,
            "s2_batch": 8,
            "s1_s_101tiles": p512_s1_meta["total_infer_s"],
            "s2_s": p512_s2_meta["total_infer_s"],
            "total_s_2boards": round(p512_s1_meta["total_infer_s"] + p512_s2_meta["total_infer_s"], 3),
            "sec_per_tile": round((p512_s1_meta["total_infer_s"] + p512_s2_meta["total_infer_s"]) / 101.0, 2),
            "micro_f1_163gt": splits_summary["qwen3_r81_pareto512"]["pareto_s4_s20_163gt"]["micro_iou50"]["f1"],
            "macro_f1_163gt": splits_summary["qwen3_r81_pareto512"]["pareto_s4_s20_163gt"]["macro_f1"],
            "micro_ap50_163gt": pareto_ap["qwen3_r81_pareto512"]["micro_AP50"],
        },
        {
            "config": "Scaled-384px + S2-Batch8 (R81)",
            "s1_res": 384,
            "s2_batch": 8,
            "s1_s_101tiles": p384_s1_meta["total_infer_s"],
            "s2_s": p384_s2_meta["total_infer_s"],
            "total_s_2boards": round(p384_s1_meta["total_infer_s"] + p384_s2_meta["total_infer_s"], 3),
            "sec_per_tile": round((p384_s1_meta["total_infer_s"] + p384_s2_meta["total_infer_s"]) / 101.0, 2),
            "micro_f1_163gt": splits_summary["qwen3_r81_pareto384"]["pareto_s4_s20_163gt"]["micro_iou50"]["f1"],
            "macro_f1_163gt": splits_summary["qwen3_r81_pareto384"]["pareto_s4_s20_163gt"]["macro_f1"],
            "micro_ap50_163gt": pareto_ap["qwen3_r81_pareto384"]["micro_AP50"],
        },
    ]

    costs_rows = [
        {"arm": "qwen3_r81_crop7v4_b8", "phase": "stage2_608_infer", "calls": 608, "wall_s": q3_b8_meta["total_infer_s"], "peak_vram_mib": q3_b8_meta["peak_vram_mib"], "notes": f"speedup={q3_b8_meta['speedup_vs_r80_b1']}x match_vs_b1={q3_b8_meta['exact_match_vs_b1']}/608"},
        {"arm": "qwen3_r81_pareto512", "phase": "s1_101tiles", "calls": 101, "wall_s": p512_s1_meta["total_infer_s"], "peak_vram_mib": p512_s1_meta["peak_vram_mib"], "notes": f"props={p512_s1_meta['total_stage2_proposals']}"},
        {"arm": "qwen3_r81_pareto512", "phase": "s2_batch8", "calls": p512_s2_meta["calls"], "wall_s": p512_s2_meta["total_infer_s"], "peak_vram_mib": p512_s2_meta["peak_vram_mib"], "notes": ""},
        {"arm": "qwen3_r81_pareto384", "phase": "s1_101tiles", "calls": 101, "wall_s": p384_s1_meta["total_infer_s"], "peak_vram_mib": p384_s1_meta["peak_vram_mib"], "notes": f"props={p384_s1_meta['total_stage2_proposals']}"},
        {"arm": "qwen3_r81_pareto384", "phase": "s2_batch8", "calls": p384_s2_meta["calls"], "wall_s": p384_s2_meta["total_infer_s"], "peak_vram_mib": p384_s2_meta["peak_vram_mib"], "notes": ""},
        {"arm": "qwen2_r81_crop7v4", "phase": "train_220steps", "calls": 1260, "wall_s": q2_tr_meta["train_wall_s"], "peak_vram_mib": q2_tr_meta["peak_vram_mib"], "notes": f"loss_end={q2_tr_meta['loss_last3'][-1]['loss']}"},
        {"arm": "qwen2_r81_crop7v4", "phase": "stage2_550_infer", "calls": 550, "wall_s": q2_inf_meta["total_infer_s"], "peak_vram_mib": q2_inf_meta["peak_vram_mib"], "notes": ""},
    ]

    _write_csv(R81_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R81_ARTIFACTS / "costs.csv", costs_rows)

    r77_sum = json.loads(R77_SUMMARY.read_text(encoding="utf-8"))
    r80_sum = json.loads(R80_SUMMARY.read_text(encoding="utf-8"))
    r81_report = {
        "schema_version": "r81_score_report_v1",
        "round": "phase1_round81",
        "all_dual_scorers_exact": True,
        "batch8_vs_batch1": {
            "r80_s101_batch1_f1_583gt": r80_sum["splits"]["qwen3_r80_crop7v4_s101"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
            "r81_s101_batch8_f1_583gt": splits_summary["qwen3_r81_crop7v4_b8"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
            "r80_infer_s": q3_b8_meta["r80_batch1_infer_s"],
            "r81_infer_s": q3_b8_meta["total_infer_s"],
            "speedup_x": q3_b8_meta["speedup_vs_r80_b1"],
            "exact_match_vs_b1": f"{q3_b8_meta['exact_match_vs_b1']}/608",
        },
        "qwen2_upgrade_vs_r77": {
            "r77_crop7v2_ctx25_583gt": r77_sum["pooled"]["qwen2_s1_600_2stage_pure__6board_dslr_dev_6fam_583gt"]["micro_iou50"],
            "r77_crop7v2_ctx25_macro_f1": r77_sum["pooled"]["qwen2_s1_600_2stage_pure__6board_dslr_dev_6fam_583gt"]["macro_f1"],
            "r81_crop7v4_ctx18_583gt": splits_summary["qwen2_r81_crop7v4"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"],
            "r81_crop7v4_ctx18_macro_f1": splits_summary["qwen2_r81_crop7v4"]["6board_dslr_dev_6fam_583gt"]["macro_f1"],
        },
        "splits": splits_summary,
        "coco_ap": coco_ap,
        "pareto_ap": pareto_ap,
        "ece_10bin": ece_stats,
        "confidence_sweep": conf_sweep,
        "pareto_table": pareto_table,
        "costs": costs_rows,
    }
    (R81_ARTIFACTS / "phase1_round81_score_report.json").write_text(json.dumps(r81_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Summary markdown
    q3_ap = coco_ap["qwen3_r81_crop7v4_b8"]["score_p_pred_7"]
    q2_ap = coco_ap["qwen2_r81_crop7v4"]["score_p_pred_7"]
    q3_6 = splits_summary["qwen3_r81_crop7v4_b8"]["6board_dslr_dev_6fam_583gt"]
    q2_6 = splits_summary["qwen2_r81_crop7v4"]["6board_dslr_dev_6fam_583gt"]
    q2_r77_6 = r77_sum["pooled"]["qwen2_s1_600_2stage_pure__6board_dslr_dev_6fam_583gt"]

    lines = [
        "# Phase 1 Round 81 — Calibrated Confidence (`AP50/AP75/mAP50-95`), Batched Efficiency & Resolution Pareto, and Symmetric Qwen2 Crop7-v4",
        "",
        "## 1. Symmetric Qwen2 Crop7-v4 vs Qwen3 Crop7-v4 (`DSLR_DEV_6FAM`, 583 GT)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50 | Macro-mAP75 | Macro-mAP50-95 | ECE(10) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Qwen3 `crop7_v4` (b8, 608 props)** | **{q3_6['micro_iou50']['tp']}** | {q3_6['micro_iou50']['fp']} | **{q3_6['micro_iou50']['f1']:.4f}** | **{q3_6['macro_f1']:.4f}** | **{q3_ap['micro_AP50']:.4f}** | **{q3_ap['macro_mAP50']:.4f}** | **{q3_ap['macro_mAP75']:.4f}** | **{q3_ap['macro_mAP50_95']:.4f}** | {ece_stats['qwen3_r81_crop7v4_b8']['ece_10bin']:.4f} |",
        f"| R77 Qwen2 `crop7_v2` (`ctx=2.5`) | {q2_r77_6['micro_iou50']['tp']} | {q2_r77_6['micro_iou50']['fp']} | {q2_r77_6['micro_iou50']['f1']:.4f} | {q2_r77_6['macro_f1']:.4f} | — | — | — | — | — |",
        f"| **R81 Qwen2 `crop7_v4` (`ctx=1.8`, 550 props)** | **{q2_6['micro_iou50']['tp']}** | {q2_6['micro_iou50']['fp']} | **{q2_6['micro_iou50']['f1']:.4f}** | **{q2_6['macro_f1']:.4f}** | **{q2_ap['micro_AP50']:.4f}** | **{q2_ap['macro_mAP50']:.4f}** | **{q2_ap['macro_mAP75']:.4f}** | **{q2_ap['macro_mAP50_95']:.4f}** | {ece_stats['qwen2_r81_crop7v4']['ece_10bin']:.4f} |",
        "",
        "## 2. Qwen3 Stage-1 Resolution × Batched Stage-2 Pareto (`s4_front + s20_front`, 101 tiles, 163 GT)",
        "",
        "| Config | S1 (s) | S2 (s) | Total (s) | Sec/Tile | Micro-F1 | Macro-F1 | Micro-AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pr in pareto_table:
        f1s = f"{pr['micro_f1_163gt']:.4f}" if pr["micro_f1_163gt"] is not None else "—"
        mf1s = f"{pr['macro_f1_163gt']:.4f}" if pr["macro_f1_163gt"] is not None else "—"
        aps = f"{pr['micro_ap50_163gt']:.4f}" if pr["micro_ap50_163gt"] is not None else "—"
        lines.append(f"| {pr['config']} | {pr['s1_s_101tiles']:.1f} | {pr['s2_s']:.1f} | {pr['total_s_2boards']:.1f} | {pr['sec_per_tile']:.2f} | {f1s} | {mf1s} | {aps} |")

    lines.extend(["", "## 3. Confidence Threshold Sweep (`qwen3_r81_crop7v4_b8`, 583 GT)", "", "| tau | Preds | TP | FP | P | R | Micro-F1 | Macro-F1 |", "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for sr in conf_sweep["qwen3_r81_crop7v4_b8"]:
        lines.append(f"| {sr['tau']:.2f} | {sr['preds']} | {sr['tp']} | {sr['fp']} | {sr['precision']:.4f} | {sr['recall']:.4f} | {sr['micro_f1']:.4f} | {sr['macro_f1']:.4f} |")

    (R81_ARTIFACTS / "phase1_round81_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Q3_B8: TP={q3_6['micro_iou50']['tp']}/583 FP={q3_6['micro_iou50']['fp']} MicroF1={q3_6['micro_iou50']['f1']:.4f} MacroF1={q3_6['macro_f1']:.4f} mAP50-95={q3_ap['macro_mAP50_95']:.4f} MicroAP50={q3_ap['micro_AP50']:.4f}")
    print(f"Q2_V4: TP={q2_6['micro_iou50']['tp']}/583 FP={q2_6['micro_iou50']['fp']} MicroF1={q2_6['micro_iou50']['f1']:.4f} MacroF1={q2_6['macro_f1']:.4f} mAP50-95={q2_ap['macro_mAP50_95']:.4f} MicroAP50={q2_ap['micro_AP50']:.4f}")
    print("LOCK_AND_SCORE_R81_OK")


if __name__ == "__main__":
    main()
