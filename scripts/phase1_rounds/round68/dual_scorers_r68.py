"""Round 68 Dual Independent Scorers (repo_r41 vs cleanroom_v1) + Extended Per-Class / Macro / Size Metrics."""
from __future__ import annotations

import hashlib
import math
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CANONICAL_SIX = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic")

_REPO_SCRIPTS = r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\scripts"
_R150_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration150-20261127"


def file_sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def _load_repo_match_fn():
    repo_src = r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src"
    for d in (repo_src, _REPO_SCRIPTS, _R150_DIR):
        if d not in sys.path:
            sys.path.insert(0, d)
    from pcb_vlm.evaluation.final_demo_service import _match_preds_with_gt  # noqa: E402
    from r150_deepseek_grid_localization import strict_box_metric_r41  # noqa: E402
    return _match_preds_with_gt, strict_box_metric_r41


# ---------------------------------------------------------------------------
# Engine B: Standalone Cleanroom Implementation (Zero imports from repo scripts)
# ---------------------------------------------------------------------------

def cleanroom_box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    ih = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def cleanroom_is_valid_box(
    box: Any,
    img_w: Optional[float] = None,
    img_h: Optional[float] = None,
) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    coords: List[float] = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return False
        coords.append(fv)
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return False
    if x1 < 0.0 or y1 < 0.0:
        return False
    if img_w is not None and (x1 >= float(img_w) or x2 > float(img_w)):
        return False
    if img_h is not None and (y1 >= float(img_h) or y2 > float(img_h)):
        return False
    return True


def _size_bucket(bbox_xyxy: Sequence[float]) -> str:
    side = max(float(bbox_xyxy[2]) - float(bbox_xyxy[0]), float(bbox_xyxy[3]) - float(bbox_xyxy[1]))
    if side < 48.0:
        return "small_lt48"
    if side < 96.0:
        return "med_48_96"
    return "large_ge96"


def cleanroom_match_case(
    gt_boxes: Sequence[Mapping[str, Any]],
    preds_in_scope: Sequence[Mapping[str, Any]],
    *,
    ignore_regions: Sequence[Sequence[float]] = (),
    unauthorized_boxes: Sequence[Mapping[str, Any]] = (),
    iou_thresh: float = 0.50,
    img_w: Optional[float] = None,
    img_h: Optional[float] = None,
) -> Dict[str, Any]:
    """Independent clean-room 1-to-1 greedy matcher following frozen repo tie-breaking."""
    norm_gts: List[Dict[str, Any]] = []
    for gi, g in enumerate(gt_boxes):
        norm_gts.append({
            "gt_index": gi,
            "id": g.get("id", gi + 1),
            "label": str(g["label"]).strip().lower(),
            "bbox_xyxy": [float(v) for v in g["bbox_xyxy"]],
            "size_bucket": _size_bucket(g["bbox_xyxy"]),
        })

    valid_preds: List[Dict[str, Any]] = []
    invalid_preds: List[Dict[str, Any]] = []
    for pi, p in enumerate(preds_in_scope):
        lbl = str(p.get("label", "")).strip().lower()
        bb = p.get("bbox_xyxy")
        if not cleanroom_is_valid_box(bb, img_w=img_w, img_h=img_h) or lbl not in CANONICAL_SIX:
            invalid_preds.append({"pred_index": pi, "label": lbl, "bbox_xyxy": bb, "status": "INVALID_OR_OOB"})
            continue
        sc_raw = p.get("score")
        sc = float(sc_raw) if (sc_raw is not None and not isinstance(sc_raw, bool)) else 1.0
        if math.isnan(sc) or math.isinf(sc):
            sc = 1.0
        valid_preds.append({
            "pred_index": pi,
            "label": lbl,
            "bbox_xyxy": [float(v) for v in bb],
            "score": sc,
        })

    # Per-category deterministic sort by (-score, pred_index), matching repo_eval
    gt_matched_by: Dict[int, Tuple[int, float]] = {}
    pred_matched_to: Dict[int, Tuple[Any, float]] = {}

    for cls in sorted({g["label"] for g in norm_gts} & {p["label"] for p in valid_preds}):
        c_gts = [g for g in norm_gts if g["label"] == cls]
        c_preds = sorted(
            [p for p in valid_preds if p["label"] == cls],
            key=lambda item: (-item["score"], item["pred_index"]),
        )
        used_g_local = set()
        for p in c_preds:
            best_iou = 0.0
            best_g = None
            for g in c_gts:
                if g["gt_index"] in used_g_local:
                    continue
                ov = cleanroom_box_iou(p["bbox_xyxy"], g["bbox_xyxy"])
                if ov > best_iou:
                    best_iou = ov
                    best_g = g
            if best_g is not None and best_iou >= iou_thresh:
                used_g_local.add(best_g["gt_index"])
                gt_matched_by[best_g["gt_index"]] = (p["pred_index"], round(best_iou, 6))
                pred_matched_to[p["pred_index"]] = (best_g["id"], round(best_iou, 6))

    # Build annotated GT rows and Prediction rows
    gt_rows: List[Dict[str, Any]] = []
    for g in norm_gts:
        gi = g["gt_index"]
        if gi in gt_matched_by:
            gt_rows.append({**g, "match_status": "TP_GT", "matched_pred_idx": gt_matched_by[gi][0], "matched_iou": gt_matched_by[gi][1]})
        else:
            gt_rows.append({**g, "match_status": "FN", "matched_pred_idx": None, "matched_iou": None})

    pred_rows: List[Dict[str, Any]] = []
    ignored_count = 0
    for p in valid_preds:
        pi = p["pred_index"]
        if pi in pred_matched_to:
            pred_rows.append({**p, "match_status": "TP", "matched_gt_id": pred_matched_to[pi][0], "matched_iou": pred_matched_to[pi][1]})
        else:
            in_ign = any(cleanroom_box_iou(p["bbox_xyxy"], reg) >= iou_thresh for reg in ignore_regions)
            if in_ign:
                ignored_count += 1
                pred_rows.append({**p, "match_status": "IGNORED_EDGE", "matched_gt_id": None, "matched_iou": None})
            else:
                pred_rows.append({**p, "match_status": "FP", "matched_gt_id": None, "matched_iou": None})

    for ui, ub in enumerate(unauthorized_boxes):
        pred_rows.append({
            "pred_index": 100000 + ui,
            "label": str(ub.get("label", "unknown")).strip().lower(),
            "bbox_xyxy": ub.get("bbox_xyxy"),
            "score": float(ub.get("score", 1.0)) if ub.get("score") is not None else 1.0,
            "match_status": "FP_UNAUTHORIZED",
            "matched_gt_id": None,
            "matched_iou": None,
        })

    for inv in invalid_preds:
        pred_rows.append({
            "pred_index": inv["pred_index"],
            "label": inv["label"],
            "bbox_xyxy": inv["bbox_xyxy"],
            "score": 0.0,
            "match_status": "FP_INVALID_BOX",
            "matched_gt_id": None,
            "matched_iou": None,
        })

    # Class-agnostic 1-to-1 matching (diagnostic)
    used_ag_g = set()
    used_ag_p = set()
    ag_pairs = []
    for gi, g in enumerate(norm_gts):
        for pi, p in enumerate(valid_preds):
            ov = cleanroom_box_iou(g["bbox_xyxy"], p["bbox_xyxy"])
            if ov >= iou_thresh:
                ag_pairs.append((ov, -gi, -pi, gi, pi))
    for _, _, _, gi, pi in sorted(ag_pairs, reverse=True):
        if gi not in used_ag_g and pi not in used_ag_p:
            used_ag_g.add(gi)
            used_ag_p.add(pi)

    tp = sum(1 for g in gt_rows if g["match_status"] == "TP_GT")
    fn = len(gt_rows) - tp
    fp = sum(1 for p in pred_rows if p["match_status"] in ("FP", "FP_UNAUTHORIZED", "FP_INVALID_BOX"))
    scored_preds = tp + fp
    assert tp + fn == len(norm_gts), f"Invariant violated: {tp}+{fn} != {len(norm_gts)}"
    assert tp + fp == scored_preds

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored_edge": ignored_count,
        "invalid_boxes": len(invalid_preds),
        "unauthorized_fp": len(unauthorized_boxes),
        "geom_1to1_tp": len(used_ag_g),
        "gt_rows": gt_rows,
        "pred_rows": pred_rows,
    }


def repo_r41_match_case(
    gt_boxes: Sequence[Mapping[str, Any]],
    preds_in_scope: Sequence[Mapping[str, Any]],
    *,
    ignore_regions: Sequence[Sequence[float]] = (),
    unauthorized_boxes: Sequence[Mapping[str, Any]] = (),
    iou_thresh: float = 0.50,
) -> Dict[str, int]:
    """Engine A wrapper around repository _match_preds_with_gt + strict_box_metric_r41."""
    _, strict_fn = _load_repo_match_fn()
    g_boxes = [{"id": b.get("id", i + 1), **b} for i, b in enumerate(gt_boxes)]
    preds = [dict(p) for p in preds_in_scope]
    m = strict_fn(g_boxes, preds, ignore_regions, iou_thresh=iou_thresh)
    return {
        "tp": int(m["tp"]),
        "fp": int(m["fp"]) + len(unauthorized_boxes),
        "fn": int(m["fn"]),
        "ignored_edge": int(m["ignore"]),
    }


def compute_prf(tp: int, fp: int, fn: int, *, has_gt: bool = True) -> Dict[str, Any]:
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    if not has_gt or (tp + fn) == 0:
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 6),
            "recall": None,
            "f1": None,
        }
    rec = tp / (tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def score_records_dual(
    rows: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Mapping[str, Any]],
    *,
    query_kind: str = "six_class",
    iou_thresh: float = 0.50,
    iou_secondary: float = 0.75,
    enforce_img_bounds: bool = False,
) -> Dict[str, Any]:
    """Run BOTH repo_r41 and cleanroom_v1 on a set of prediction rows and assert parity."""
    sel_rows = [r for r in rows if r.get("case_id") in gt_map and r.get("query_kind") == query_kind]

    tot_tp_a = tot_fp_a = tot_fn_a = 0
    tot_tp_b = tot_fp_b = tot_fn_b = 0
    tot_tp75 = tot_fp75 = tot_fn75 = 0
    tot_geom = 0
    tot_gt = 0
    tot_ign = 0
    tot_trunc = 0
    tot_dups = 0
    tot_wrong_empty = 0

    per_class_counts: Dict[str, Dict[str, int]] = {
        c: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for c in CANONICAL_SIX
    }
    size_counts: Dict[str, Dict[str, int]] = {
        "small_lt48": {"gt": 0, "tp": 0},
        "med_48_96": {"gt": 0, "tp": 0},
        "large_ge96": {"gt": 0, "tp": 0},
    }
    per_case: Dict[str, Any] = {}
    discrepancies: List[Dict[str, Any]] = []

    for r in sel_rows:
        cid = str(r["case_id"])
        g = gt_map[cid]
        g_boxes = [{"id": b.get("id", i + 1), **b} for i, b in enumerate(g.get("boxes", []))]
        ig_regs = g.get("ignore", [])
        preds = r.get("predictions_in_scope", [])
        unauth = r.get("unauthorized_boxes", [])
        w_h = (g.get("width"), g.get("height")) if enforce_img_bounds else (None, None)

        res_a = repo_r41_match_case(g_boxes, preds, ignore_regions=ig_regs, unauthorized_boxes=unauth, iou_thresh=iou_thresh)
        res_b = cleanroom_match_case(
            g_boxes, preds, ignore_regions=ig_regs, unauthorized_boxes=unauth,
            iou_thresh=iou_thresh, img_w=w_h[0], img_h=w_h[1],
        )
        res_b75 = cleanroom_match_case(
            g_boxes, preds, ignore_regions=ig_regs, unauthorized_boxes=unauth,
            iou_thresh=iou_secondary, img_w=w_h[0], img_h=w_h[1],
        )

        if (res_a["tp"], res_a["fp"], res_a["fn"]) != (res_b["tp"], res_b["fp"], res_b["fn"]):
            discrepancies.append({"case_id": cid, "engine_a": res_a, "engine_b": {"tp": res_b["tp"], "fp": res_b["fp"], "fn": res_b["fn"]}})

        tot_tp_a += res_a["tp"]
        tot_fp_a += res_a["fp"]
        tot_fn_a += res_a["fn"]

        tot_tp_b += res_b["tp"]
        tot_fp_b += res_b["fp"]
        tot_fn_b += res_b["fn"]

        tot_tp75 += res_b75["tp"]
        tot_fp75 += res_b75["fp"]
        tot_fn75 += res_b75["fn"]

        tot_geom += res_b["geom_1to1_tp"]
        tot_gt += len(g_boxes)
        tot_ign += res_b["ignored_edge"]
        tot_trunc += int(bool(r.get("truncated")))
        tot_dups += int(r.get("duplicate_count", 0))
        if len(g_boxes) > 0 and len(preds) == 0:
            tot_wrong_empty += 1

        for gr in res_b["gt_rows"]:
            lbl = gr["label"]
            sb = gr["size_bucket"]
            if lbl in per_class_counts:
                per_class_counts[lbl]["gt"] += 1
                if gr["match_status"] == "TP_GT":
                    per_class_counts[lbl]["tp"] += 1
                else:
                    per_class_counts[lbl]["fn"] += 1
            size_counts[sb]["gt"] += 1
            if gr["match_status"] == "TP_GT":
                size_counts[sb]["tp"] += 1

        for pr in res_b["pred_rows"]:
            if pr["match_status"] == "IGNORED_EDGE":
                continue
            lbl = pr["label"]
            if lbl in per_class_counts:
                per_class_counts[lbl]["pred"] += 1
                if pr["match_status"] != "TP":
                    per_class_counts[lbl]["fp"] += 1
            elif pr["match_status"] in ("FP", "FP_UNAUTHORIZED", "FP_INVALID_BOX"):
                # Attribute unknown-class FP if query is single target or record separately
                target_cls = r.get("task", "")
                if target_cls in per_class_counts:
                    per_class_counts[target_cls]["fp"] += 1

        per_case[cid] = {
            "gt": len(g_boxes),
            "tp": res_b["tp"],
            "fp": res_b["fp"],
            "fn": res_b["fn"],
            "geom_1to1_tp": res_b["geom_1to1_tp"],
            "tp75": res_b75["tp"],
            "ignored_edge": res_b["ignored_edge"],
            "truncated": bool(r.get("truncated")),
            "gt_rows": res_b["gt_rows"],
            "pred_rows": res_b["pred_rows"],
        }

    # Aggregate Micro + Per-Class + Macro
    micro_a = compute_prf(tot_tp_a, tot_fp_a, tot_fn_a, has_gt=(tot_gt > 0))
    micro_b = compute_prf(tot_tp_b, tot_fp_b, tot_fn_b, has_gt=(tot_gt > 0))
    micro_75 = compute_prf(tot_tp75, tot_fp75, tot_fn75, has_gt=(tot_gt > 0))

    per_class: Dict[str, Any] = {}
    active_f1s: List[float] = []
    active_recs: List[float] = []
    for cls in CANONICAL_SIX:
        cc = per_class_counts[cls]
        assert cc["tp"] + cc["fn"] == cc["gt"], f"{cls}: {cc}"
        st = compute_prf(cc["tp"], cc["fp"], cc["fn"], has_gt=(cc["gt"] > 0))
        per_class[cls] = {"gt": cc["gt"], "pred": cc["pred"], **st}
        if cc["gt"] > 0:
            active_f1s.append(st["f1"])
            active_recs.append(st["recall"])

    macro_f1 = round(sum(active_f1s) / len(active_f1s), 6) if active_f1s else None
    macro_recall = round(sum(active_recs) / len(active_recs), 6) if active_recs else None

    return {
        "n_cases": len(sel_rows),
        "gt_total": tot_gt,
        "engine_a_repo_r41": micro_a,
        "engine_b_cleanroom": micro_b,
        "dual_match_exact": len(discrepancies) == 0,
        "discrepancies": discrepancies,
        "macro_f1": macro_f1,
        "macro_recall": macro_recall,
        "macro_active_classes": len(active_f1s),
        "iou75": micro_75,
        "geom_1to1_tp": tot_geom,
        "ignored_edge": tot_ign,
        "truncated": tot_trunc,
        "duplicates": tot_dups,
        "wrong_empty": tot_wrong_empty,
        "per_class": per_class,
        "size_buckets": size_counts,
        "per_case": per_case,
    }
