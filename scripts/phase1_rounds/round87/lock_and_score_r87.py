"""Round 87 Pre-GT Lock, Unified 4-Track Dual-Scorer Evaluation & Statistical Saturation/Oracle Audit:
- Track A: 3-seed stability & ensemble saturation on DSLR_DEV_6FAM (607 R83 proposals, 583 GT).
- Track B: Complete FPIC12 2x2 matrix ({BF16, NF4} x {1v, Rot4-TTA}, 189 GT).
- Track C: Warm-started Balanced NL Stage-1 v2 + 2-Stage Rot4-TTA on 60 unseen NL queries (251 GT).
- Track D: Per-family paired deltas, leave-one-family-out, 10,000 paired bootstrap 95% CI, and Oracle Error Decomposition.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import TileSpec, same_class_nms  # noqa: E402
from lock_and_score_r78 import box_sig, in_region_768, norm_boxes_to_tile_px  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402

R5_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R78_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\sealed_r78_nl_eval_60_gt.json")

R78_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round78-20261213\r78_summary.json")
R82_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round82-20261213\phase1_round82_score_report.json")
R83_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213\predictions.jsonl")
R84_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213\predictions.jsonl")
R85_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213\predictions.jsonl")
R85_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213\phase1_round85_score_report.json")
R86_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round86-20261213\phase1_round86_score_report.json")

R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R84_V4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v4_rot4_calls.jsonl")
R84_V5_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v5_rot4_calls.jsonl")
R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R87_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213")
R87_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213")
RAW_DIR = R87_CACHE / "raw"
INPUTS_DIR = R87_CACHE / "inputs"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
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


def _blend_rot4(weighted_aggs: Sequence[Tuple[Dict[str, Dict[str, Any]], float]], cids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    wsum = sum(w for _, w in weighted_aggs)
    out: Dict[str, Dict[str, Any]] = {}
    for cid in cids:
        mean_p7 = {k: sum(float(agg[cid]["probs_7"][k]) * w for agg, w in weighted_aggs) / wsum for k in VALID_7}
        pred_lbl = max(VALID_7, key=lambda k: mean_p7[k])
        out[cid] = {
            "crop_id": cid,
            "pred_label": pred_lbl,
            "p_pred_7": round(mean_p7[pred_lbl], 6),
            "p_fg_7": round(1.0 - mean_p7["background"], 6),
            "probs_7": {k: round(v, 6) for k, v in mean_p7.items()},
        }
    return out


def _apply_fpic_or_nl_stage2(
    proposals: List[Dict[str, Any]],
    calls_map: Dict[str, Dict[str, Any]],
    case_key: str,
    allowed_by_case: Dict[str, set] | None = None,
    region_by_case: Dict[str, str | None] | None = None,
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
        if region_by_case is not None and not in_region_768(p["bbox"], region_by_case[cid_case]):
            continue
        grouped[cid_case].append(
            {"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]}
        )
    return {k: same_class_nms(v, iou_thresh=0.50) for k, v in grouped.items()}


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return round(2.0 * tp / denom, 6) if denom > 0 else 0.0


def _paired_family_stats(
    cand_by_side: Dict[str, Dict[str, int]],
    base_by_side: Dict[str, Dict[str, int]],
    seed: int = 87,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    per_family = {}
    wins = ties = losses = 0
    for sid in ALL_6_SIDES:
        c, b = cand_by_side[sid], base_by_side[sid]
        cf1 = _f1_from_counts(c["tp"], c["fp"], c["fn"])
        bf1 = _f1_from_counts(b["tp"], b["fp"], b["fn"])
        df1 = round(cf1 - bf1, 6)
        if df1 > 1e-6:
            wins += 1
        elif df1 < -1e-6:
            losses += 1
        else:
            ties += 1
        per_family[sid] = {
            "cand_tp": c["tp"], "cand_fp": c["fp"], "cand_fn": c["fn"], "cand_f1": cf1,
            "base_tp": b["tp"], "base_fp": b["fp"], "base_fn": b["fn"], "base_f1": bf1,
            "delta_f1": df1,
        }

    tot_c = {k: sum(cand_by_side[s][k] for s in ALL_6_SIDES) for k in ("tp", "fp", "fn")}
    tot_b = {k: sum(base_by_side[s][k] for s in ALL_6_SIDES) for k in ("tp", "fp", "fn")}
    pooled_delta = round(_f1_from_counts(**tot_c) - _f1_from_counts(**tot_b), 6)

    loo_deltas = {}
    for drop_s in ALL_6_SIDES:
        kept = [s for s in ALL_6_SIDES if s != drop_s]
        lc = {k: sum(cand_by_side[s][k] for s in kept) for k in ("tp", "fp", "fn")}
        lb = {k: sum(base_by_side[s][k] for s in kept) for k in ("tp", "fp", "fn")}
        loo_deltas[f"drop_{drop_s}"] = round(_f1_from_counts(**lc) - _f1_from_counts(**lb), 6)

    rng = random.Random(seed)
    boot_deltas: List[float] = []
    sides_list = list(ALL_6_SIDES)
    for _ in range(n_boot):
        samp = [rng.choice(sides_list) for _ in range(len(sides_list))]
        bc = {k: sum(cand_by_side[s][k] for s in samp) for k in ("tp", "fp", "fn")}
        bb = {k: sum(base_by_side[s][k] for s in samp) for k in ("tp", "fp", "fn")}
        boot_deltas.append(_f1_from_counts(**bc) - _f1_from_counts(**bb))
    boot_deltas.sort()
    ci_lo = round(boot_deltas[int(0.025 * n_boot)], 6)
    ci_hi = round(boot_deltas[int(0.975 * n_boot)], 6)

    return {
        "n_families": len(ALL_6_SIDES),
        "caveat": "N=6 physical families; bootstrap CI reflects family-level uncertainty under small-N resampling.",
        "pooled_delta_micro_f1": pooled_delta,
        "win_tie_loss": f"{wins}/{ties}/{losses}",
        "per_family": per_family,
        "leave_one_family_out_delta": loo_deltas,
        "loo_min_delta": min(loo_deltas.values()),
        "loo_max_delta": max(loo_deltas.values()),
        "bootstrap_10000_ci95": [ci_lo, ci_hi],
        "bootstrap_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def _oracle_decomposition(
    props_607: List[Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    arm_preds_by_arm: Dict[str, Dict[str, List[Dict[str, Any]]]],
    arm_calls_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    by_side_props: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props_607:
        by_side_props[p["side_id"]].append(p)

    # 1. Pure Stage-1 geometry recall (class-agnostic 1-to-1 IoU >= 0.50 over 607 proposals)
    gt_covered: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    geom_tp_by_cls: Counter = Counter()
    gt_total_by_cls: Counter = Counter()
    size_buckets = [("<64px", 0.0, 64.0), ("64_128px", 64.0, 128.0), ("128_256px", 128.0, 256.0), (">=256px", 256.0, 1e9)]
    size_stats = {k: {"gt": 0, "stage1_geom_tp": 0} for k, _, _ in size_buckets}

    for sid in ALL_6_SIDES:
        gts = gt_map[sid]["boxes"]
        sprops = by_side_props[sid]
        pairs = []
        for gi, g in enumerate(gts):
            gt_total_by_cls[g["label"]] += 1
            x1, y1, x2, y2 = g["bbox_xyxy"]
            mside = max(x2 - x1, y2 - y1)
            for bk, lo, hi in size_buckets:
                if lo <= mside < hi:
                    size_stats[bk]["gt"] += 1
                    break
            for pi, p in enumerate(sprops):
                iou = cleanroom_box_iou(p["bbox"], g["bbox_xyxy"])
                if iou >= 0.50:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_g, used_p = set(), set()
        for iou, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g = gts[gi]
            gt_covered[(sid, g["id"])] = {"gt": g, "prop": sprops[pi], "iou": round(iou, 4)}
            geom_tp_by_cls[g["label"]] += 1
            x1, y1, x2, y2 = g["bbox_xyxy"]
            mside = max(x2 - x1, y2 - y1)
            for bk, lo, hi in size_buckets:
                if lo <= mside < hi:
                    size_stats[bk]["stage1_geom_tp"] += 1
                    break

    total_gt = sum(gt_total_by_cls.values())
    total_geom_tp = len(gt_covered)
    stage1_miss = total_gt - total_geom_tp
    oracle_f1_ceiling = round(2 * total_geom_tp / (2 * total_geom_tp + stage1_miss), 6)

    for bk, st in size_stats.items():
        st["geom_recall"] = round(st["stage1_geom_tp"] / st["gt"], 4) if st["gt"] > 0 else 0.0

    # 2. Decompose FN & FP for each Stage-2 arm
    arm_decomp: Dict[str, Any] = {}
    for arm_id, preds_by_side in arm_preds_by_arm.items():
        cmap = arm_calls_by_arm[arm_id]
        fn_by_cause: Counter = Counter()
        fn_weak_by_cause: Dict[str, Counter] = {c: Counter() for c in ("inductor", "diode", "transistor")}
        fp_by_cause: Counter = Counter()
        tp_total = fp_total = fn_total = 0

        for sid in ALL_6_SIDES:
            gts = gt_map[sid]["boxes"]
            preds = preds_by_side[sid]
            # Strict same-class IoU>=0.50 1-to-1 matching (sorted by score desc matching R81/cleanroom)
            p_ord = sorted(enumerate(preds), key=lambda kv: (-float(kv[1].get("score", 0.0)), kv[0]))
            used_g, used_p = set(), set()
            for pi, p in p_ord:
                best_gi, best_iou = -1, 0.0
                for gi, g in enumerate(gts):
                    if gi in used_g or g["label"] != p["label"]:
                        continue
                    iou = cleanroom_box_iou(p["bbox"], g["bbox_xyxy"])
                    if iou >= 0.50 and iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_gi >= 0:
                    used_g.add(best_gi)
                    used_p.add(pi)
                    tp_total += 1

            # Decompose FN
            for gi, g in enumerate(gts):
                if gi in used_g:
                    continue
                fn_total += 1
                cov = gt_covered.get((sid, g["id"]))
                if cov is None:
                    cause = "no_stage1_proposal"
                else:
                    c_out = cmap.get(cov["prop"]["crop_id"], {})
                    plbl = c_out.get("pred_label", "")
                    if plbl == "background":
                        cause = "located_but_rejected_bg"
                    elif plbl == g["label"]:
                        cause = "located_correct_cls_lost_nms_or_dup"
                    else:
                        cause = "located_but_wrong_class"
                fn_by_cause[cause] += 1
                if g["label"] in fn_weak_by_cause:
                    fn_weak_by_cause[g["label"]][cause] += 1

            # Decompose FP
            for pi, p in enumerate(preds):
                if pi in used_p:
                    continue
                fp_total += 1
                best_any_iou = 0.0
                best_same_iou = 0.0
                for g in gts:
                    iou = cleanroom_box_iou(p["bbox"], g["bbox_xyxy"])
                    if iou > best_any_iou:
                        best_any_iou = iou
                    if g["label"] == p["label"] and iou > best_same_iou:
                        best_same_iou = iou
                if best_same_iou >= 0.50:
                    fp_by_cause["duplicate_of_matched_gt"] += 1
                elif best_any_iou >= 0.50:
                    fp_by_cause["wrong_class_iou50"] += 1
                elif best_any_iou >= 0.10:
                    fp_by_cause["low_iou_01_to_05"] += 1
                else:
                    fp_by_cause["pure_background_lt01"] += 1

        arm_decomp[arm_id] = {
            "tp": tp_total, "fp": fp_total, "fn": fn_total,
            "fn_causes": dict(fn_by_cause),
            "fp_causes": dict(fp_by_cause),
            "weak_class_fn_causes": {c: dict(fn_weak_by_cause[c]) for c in ("inductor", "diode", "transistor")},
        }

    return {
        "stage1_proposals": len(props_607),
        "gt_total": total_gt,
        "stage1_geom_1to1_tp": total_geom_tp,
        "stage1_geom_recall": round(total_geom_tp / total_gt, 4),
        "stage1_miss_count": stage1_miss,
        "oracle_stage2_f1_ceiling_at_frozen_proposals": oracle_f1_ceiling,
        "per_class_stage1_geom": {
            c: {"gt": gt_total_by_cls[c], "geom_tp": geom_tp_by_cls[c], "geom_recall": round(geom_tp_by_cls[c] / gt_total_by_cls[c], 4)}
            for c in CANONICAL_SIX
        },
        "size_buckets_max_wh_dslr_px": size_stats,
        "arm_error_decomposition": arm_decomp,
    }


def main() -> None:
    R87_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R87_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load strictly GT-free inputs & raw calls ----
    v4_in = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    props_607 = v4_in["proposals"]
    cids_607 = [p["crop_id"] for p in props_607]

    r84_v4_s101_rows = _read_jsonl(R84_V4_CALLS)
    r84_v5_rows = _read_jsonl(R84_V5_CALLS)
    r87_v4_s202_rows = _read_jsonl(RAW_DIR / "r87_v4_s202_rot4_calls.jsonl")
    r87_v4_s303_rows = _read_jsonl(RAW_DIR / "r87_v4_s303_rot4_calls.jsonl")
    assert len(r84_v4_s101_rows) == 2428 and len(r87_v4_s202_rows) == 2428 and len(r87_v4_s303_rows) == 2428

    agg_s101 = _aggregate_rot4(r84_v4_s101_rows)
    agg_s202 = _aggregate_rot4(r87_v4_s202_rows)
    agg_s303 = _aggregate_rot4(r87_v4_s303_rows)
    agg_v5 = _aggregate_rot4(r84_v5_rows)

    track_a_maps = {
        "qwen3_r87_v4_s202_rot4": agg_s202,
        "qwen3_r87_v4_s303_rot4": agg_s303,
        "qwen3_r87_v4_3seed_rot4_ens": _blend_rot4([(agg_s101, 1.0), (agg_s202, 1.0), (agg_s303, 1.0)], cids_607),
        "qwen3_r87_v4_3seed_plus_v5_ens": _blend_rot4([(agg_s101, 0.25), (agg_s202, 0.25), (agg_s303, 0.25), (agg_v5, 0.25)], cids_607),
    }
    built_a: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm_id, cmap in track_a_maps.items():
        built_a[arm_id] = _build_arm_recs(arm_id, props_607, cmap, min_conf=0.0)

    # Track B: FPIC12
    fpic_wins = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]
    fpic_in = json.loads((INPUTS_DIR / "r87_fpic12_bf16_rot4_inputs_only.json").read_text(encoding="utf-8"))
    fpic_props = fpic_in["proposals"]
    fpic_s2_rows = _read_jsonl(RAW_DIR / "r87_fpic12_bf16_v4_rot4_calls.jsonl")
    assert len(fpic_s2_rows) == 644
    fpic_rot4_map = _apply_fpic_or_nl_stage2(fpic_props, _aggregate_rot4(fpic_s2_rows), "case_id")

    # Track C: NL60 v2
    nl_queries = json.loads(R78_NL_IN.read_text(encoding="utf-8"))["queries"]
    nl_s1_rows = _read_jsonl(RAW_DIR / "r87_nl60_s1_v2_calls.jsonl")
    nl_s2_in = json.loads((INPUTS_DIR / "r87_nl60_v2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    nl_s2_rows = _read_jsonl(RAW_DIR / "r87_nl60_s2_v2_rot4_calls.jsonl")
    assert len(nl_s1_rows) == 60

    nl_s1_by_qid = {r["query_id"]: r for r in nl_s1_rows}
    nl_s1_map: Dict[str, List[Dict[str, Any]]] = {}
    for q in nl_queries:
        qid = q["query_id"]
        tspec = TileSpec(**q["tile_spec"])
        px_b = norm_boxes_to_tile_px(nl_s1_by_qid[qid]["parsed"]["items"], tspec)
        nl_s1_map[qid] = same_class_nms(
            [{"label": b["label"], "bbox": b["bbox"], "score": float(b.get("score", 1.0))} for b in px_b], iou_thresh=0.50
        )
    nl_s2_agg = _aggregate_rot4(nl_s2_rows) if nl_s2_rows else {}
    nl_props = nl_s2_in["proposals"]
    allowed_by_qid = {q["query_id"]: set(q["allowed_classes"]) for q in nl_queries}
    region_by_qid = {q["query_id"]: q["region_half"] for q in nl_queries}
    nl_2stage_pure_map = _apply_fpic_or_nl_stage2(nl_props, nl_s2_agg, "query_id")
    nl_2stage_scoped_map = _apply_fpic_or_nl_stage2(nl_props, nl_s2_agg, "query_id", allowed_by_case=allowed_by_qid, region_by_case=region_by_qid)

    # Write per-arm JSONLs & pooled predictions/calls BEFORE opening any sealed GT
    all_pred_rows: List[Dict[str, Any]] = []
    lock_files: Dict[str, Path] = {
        "r87_v4_s202_rot4_calls.jsonl": RAW_DIR / "r87_v4_s202_rot4_calls.jsonl",
        "r87_v4_s303_rot4_calls.jsonl": RAW_DIR / "r87_v4_s303_rot4_calls.jsonl",
        "r87_fpic12_bf16_v4_rot4_calls.jsonl": RAW_DIR / "r87_fpic12_bf16_v4_rot4_calls.jsonl",
        "r87_nl60_s1_v2_calls.jsonl": RAW_DIR / "r87_nl60_s1_v2_calls.jsonl",
        "r87_nl60_s2_v2_rot4_calls.jsonl": RAW_DIR / "r87_nl60_s2_v2_rot4_calls.jsonl",
    }

    for arm_id in track_a_maps:
        rows = [built_a[arm_id][sid] for sid in ALL_6_SIDES]
        p = preds_dir / f"{arm_id}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    fpic_rows = [{"arm": "qwen3_r87_fpic12_bf16_v4_rot4", "track": "fpic12", "case_id": w["case_id"], "subset": w["subset"], "predictions": fpic_rot4_map.get(w["case_id"], [])} for w in fpic_wins]
    fp = preds_dir / "qwen3_r87_fpic12_bf16_v4_rot4.jsonl"
    fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fpic_rows) + "\n", encoding="utf-8")
    lock_files[fp.name] = fp
    all_pred_rows.extend(fpic_rows)

    for arm_id, cmap in (("qwen3_r87_nl_s1_v2", nl_s1_map), ("qwen3_r87_nl_2stage_pure", nl_2stage_pure_map), ("qwen3_r87_nl_2stage_scoped", nl_2stage_scoped_map)):
        rows = [{"arm": arm_id, "track": "nl60", "case_id": q["query_id"], "query_type": q["query_type"], "predictions": cmap.get(q["query_id"], [])} for q in nl_queries]
        p = preds_dir / f"{arm_id}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    calls_out = R87_ARTIFACTS / "calls.jsonl"
    preds_out = R87_ARTIFACTS / "predictions.jsonl"
    all_calls = r87_v4_s202_rows + r87_v4_s303_rows + fpic_s2_rows + nl_s1_rows + nl_s2_rows
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r87_pre_gt_lock_v1",
        "round": "phase1_round87",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R87_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Open sealed GT strictly AFTER pre-GT lock verification ==============
    results_rows: List[Dict[str, Any]] = []
    matches_rows: List[Dict[str, Any]] = []

    # 1. Track A: DSLR_DEV_6FAM (583 GT)
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map[b["side_id"]] = {
            "width": b["image_w"], "height": b["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
            "ignore": [],
        }

    track_a_summary: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}
    for arm_id in track_a_maps:
        track_a_summary[arm_id] = {}
        for sp_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(built_a[arm_id], gt_map, sides, f"{arm_id}/{sp_n}")
            sc["coco_ap"] = evaluate_coco_ap(built_a[arm_id], gt_map, sides, score_key="score")
            track_a_summary[arm_id][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round87", "track": "track_a_3seed", "split": sp_n, "arm": arm_id, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "micro_AP50": sc["coco_ap"]["micro_AP50"], "dual_match_exact": True})
        ece_stats[arm_id] = evaluate_ece_10bin(built_a[arm_id], gt_map, ALL_6_SIDES)

    for arm_id in ("qwen3_r87_v4_3seed_rot4_ens", "qwen3_r87_v4_3seed_plus_v5_ens"):
        conf_sweep[arm_id] = []
        for tau in (0.0, 0.50, 0.70):
            b_tau = _build_arm_recs(arm_id, props_607, track_a_maps[arm_id], min_conf=tau)
            sc = _dual_score(b_tau, gt_map, ALL_6_SIDES, f"{arm_id}@tau{tau}")
            conf_sweep[arm_id].append({"tau": tau, "final_preds": sc["counts"]["final_preds"], **sc["micro_iou50"], "macro_f1": sc["macro_f1"]})

    # Include R84 s101 for true 3-seed mean +- std
    r84_rep = json.loads((Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213\phase1_round84_score_report.json")).read_text(encoding="utf-8"))
    s101_6 = r84_rep["splits"]["qwen3_r84_v4_rot4_tta"]["6board_dslr_dev_6fam_583gt"]
    s101_5 = r84_rep["splits"]["qwen3_r84_v4_rot4_tta"]["5board_fresh_472gt"]
    s101_ece = r84_rep["ece_10bin"]["qwen3_r84_v4_rot4_tta"]["ece_10bin"]
    seed_recs = [
        {"seed": 101, "f1_6fam": s101_6["micro_iou50"]["f1"], "f1_5fresh": s101_5["micro_iou50"]["f1"], "macro_f1": s101_6["macro_f1"], "micro_ap50": s101_6["coco_ap"]["micro_AP50"], "ece": s101_ece},
        {"seed": 202, "f1_6fam": track_a_summary["qwen3_r87_v4_s202_rot4"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"], "f1_5fresh": track_a_summary["qwen3_r87_v4_s202_rot4"]["5board_fresh_472gt"]["micro_iou50"]["f1"], "macro_f1": track_a_summary["qwen3_r87_v4_s202_rot4"]["6board_dslr_dev_6fam_583gt"]["macro_f1"], "micro_ap50": track_a_summary["qwen3_r87_v4_s202_rot4"]["6board_dslr_dev_6fam_583gt"]["coco_ap"]["micro_AP50"], "ece": ece_stats["qwen3_r87_v4_s202_rot4"]["ece_10bin"]},
        {"seed": 303, "f1_6fam": track_a_summary["qwen3_r87_v4_s303_rot4"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"], "f1_5fresh": track_a_summary["qwen3_r87_v4_s303_rot4"]["5board_fresh_472gt"]["micro_iou50"]["f1"], "macro_f1": track_a_summary["qwen3_r87_v4_s303_rot4"]["6board_dslr_dev_6fam_583gt"]["macro_f1"], "micro_ap50": track_a_summary["qwen3_r87_v4_s303_rot4"]["6board_dslr_dev_6fam_583gt"]["coco_ap"]["micro_AP50"], "ece": ece_stats["qwen3_r87_v4_s303_rot4"]["ece_10bin"]},
    ]
    three_seed_stats = {}
    for metric in ("f1_6fam", "f1_5fresh", "macro_f1", "micro_ap50", "ece"):
        vals = [r[metric] for r in seed_recs]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
        three_seed_stats[metric] = {"mean": round(mu, 6), "sample_std": round(sd, 6), "values": vals}

    # 2. Track B: FPIC12 (189 GT)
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
    fpic_side_recs = {cid: {"predictions": fpic_rot4_map.get(cid, [])} for cid in fpic_all_ids}
    for sp_n, cids in (("fpic12_189gt", fpic_all_ids), ("nat6", nat6_ids), ("extra6", ext6_ids)):
        recs = [{"case_id": cid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in fpic_rot4_map.get(cid, [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for cid in cids]
        sc = score_records_dual(recs, {cid: fpic_gt_map[cid] for cid in cids}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True
        ap = evaluate_coco_ap(fpic_side_recs, fpic_gt_map, cids, score_key="score")
        m = sc["engine_b_cleanroom"]
        fpic_summary[sp_n] = {"micro_iou50": m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "per_class": sc["per_class"], "coco_ap": ap}
        results_rows.append({"round": "phase1_round87", "track": "track_b_fpic12", "split": sp_n, "arm": "qwen3_r87_fpic12_bf16_v4_rot4", "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "micro_AP50": ap["micro_AP50"], "dual_match_exact": True})

    r82_rep = json.loads(R82_REPORT.read_text(encoding="utf-8"))
    r86_rep = json.loads(R86_REPORT.read_text(encoding="utf-8"))
    fpic_2x2 = {
        "bf16_s1_v4_1v_r82": r82_rep["splits"]["qwen3_r82_fpic12_cross"]["fpic12_189gt"],
        "bf16_s1_v4_rot4_r87": fpic_summary["fpic12_189gt"],
        "nf4_s1_v4_1v_r86": r86_rep["track_b_fpic12"]["qwen3_r86_fpic12_nf4_v4_1v"]["fpic12_189gt"],
        "nf4_s1_v4_rot4_r86": r86_rep["track_b_fpic12"]["qwen3_r86_fpic12_nf4_v4_rot4"]["fpic12_189gt"],
    }

    # 3. Track C: NL60 (251 GT)
    sealed_nl = json.loads(R78_SEALED_GT.read_text(encoding="utf-8"))["gt_by_query"]
    nl_gt_map = {qid: {"width": 768, "height": 768, "boxes": g["in_scope_gt"], "ignore": []} for qid, g in sealed_nl.items()}
    nl_summary: Dict[str, Any] = {}
    for arm_id, cmap in (("qwen3_r87_nl_s1_v2", nl_s1_map), ("qwen3_r87_nl_2stage_pure", nl_2stage_pure_map), ("qwen3_r87_nl_2stage_scoped", nl_2stage_scoped_map)):
        recs = [{"case_id": q["query_id"], "query_kind": "nl_instruction", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(q["query_id"], [])], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0} for q in nl_queries]
        sc = score_records_dual(recs, nl_gt_map, query_kind="nl_instruction", iou_thresh=0.50, enforce_img_bounds=True)
        assert sc["dual_match_exact"] is True

        # Breakdown by query_type
        by_qt: Dict[str, Any] = {}
        for qt in ("all_6class", "single_present", "absent_null", "exclusion", "bilingual_zh_multi", "region_half"):
            qt_qs = [q for q in nl_queries if q["query_type"] == qt]
            if qt == "absent_null":
                te = sum(1 for q in qt_qs if len(cmap.get(q["query_id"], [])) == 0)
                fp_abs = sum(len(cmap.get(q["query_id"], [])) for q in qt_qs)
                by_qt[qt] = {"queries": len(qt_qs), "gt_total": 0, "true_empty_hits": te, "true_empty_rate": round(te / len(qt_qs), 4), "fp": fp_abs}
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
        parse_ok = sum(1 for r in nl_s1_rows if r["parsed"]["parse_status"] in ("ok", "explicit_empty", "extracted"))
        m = sc["engine_b_cleanroom"]
        nl_summary[arm_id] = {
            "overall": m,
            "by_query_type": by_qt,
            "unauth_leaks": unauth_leaks,
            "unauth_leak_rate": round(unauth_leaks / max(1, non_base_preds), 4),
            "switch_rate": round(switched / max(1, non_base_n), 4),
            "absent_empty": f"{by_qt['absent_null']['true_empty_hits']}/12",
            "parse_ok": f"{parse_ok}/60",
        }
        results_rows.append({"round": "phase1_round87", "track": "track_c_nl60", "split": "nl_60q_251gt", "arm": arm_id, "gt_total": 251, **m, "macro_f1_6cls": None, "micro_AP50": None, "dual_match_exact": True})

    # 4. Track D: Statistical Saturation Audit & Oracle Error Decomposition (CPU)
    def _load_arm_side_preds(jsonl_p: Path, arm_filter: str) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for r in _read_jsonl(jsonl_p):
            if r["arm"] == arm_filter:
                out[r["sample_id"]] = r["predictions"]
        assert len(out) == 6, f"Missing sides for {arm_filter} in {jsonl_p}"
        return out

    preds_r83_1v = _load_arm_side_preds(R83_PREDS, "qwen3_r83_nf4llm_bf16vis_b4_b8")
    preds_r84_s101 = _load_arm_side_preds(R84_PREDS, "qwen3_r84_v4_rot4_tta")
    preds_r84_v5 = _load_arm_side_preds(R84_PREDS, "qwen3_r84_crop7v5_rot4_tta")
    preds_r85_dual = _load_arm_side_preds(R85_PREDS, "qwen3_r85_v4v5_dualscale")
    preds_q2_rot4 = _load_arm_side_preds(R85_PREDS, "qwen2_r85_rot4_tta")
    preds_r87_3s = {sid: built_a["qwen3_r87_v4_3seed_rot4_ens"][sid]["predictions"] for sid in ALL_6_SIDES}
    preds_r87_3s_v5 = {sid: built_a["qwen3_r87_v4_3seed_plus_v5_ens"][sid]["predictions"] for sid in ALL_6_SIDES}

    def _side_counts(preds_map: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
        out = {}
        for sid in ALL_6_SIDES:
            rec = [{"case_id": sid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in preds_map[sid]], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0}]
            sc = score_records_dual(rec, {sid: gt_map[sid]}, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True
            out[sid] = {k: sc["engine_b_cleanroom"][k] for k in ("tp", "fp", "fn")}
        return out

    sc_r83_1v = _side_counts(preds_r83_1v)
    sc_r84_s101 = _side_counts(preds_r84_s101)
    sc_r85_dual = _side_counts(preds_r85_dual)
    sc_q2_rot4 = _side_counts(preds_q2_rot4)
    sc_r87_3s = _side_counts(preds_r87_3s)
    sc_r87_3s_v5 = _side_counts(preds_r87_3s_v5)

    paired_comparisons = {
        "r84_v4_rot4_vs_r83_nf4_1v": _paired_family_stats(sc_r84_s101, sc_r83_1v, seed=87),
        "r87_v4_3seed_rot4_vs_r84_v4_rot4_s101": _paired_family_stats(sc_r87_3s, sc_r84_s101, seed=88),
        "r85_v4v5_dualscale_vs_r84_v4_rot4_s101": _paired_family_stats(sc_r85_dual, sc_r84_s101, seed=89),
        "r87_v4_3seed_plus_v5_vs_r84_v4_rot4_s101": _paired_family_stats(sc_r87_3s_v5, sc_r84_s101, seed=90),
        "qwen3_r87_3seed_rot4_vs_qwen2_r85_rot4": _paired_family_stats(sc_r87_3s, sc_q2_rot4, seed=91),
    }

    r83_v4_1v_calls = {r["crop_id"]: r for r in r84_v4_s101_rows if r["view"] == "orig"}
    oracle_decomp = _oracle_decomposition(
        props_607,
        gt_map,
        arm_preds_by_arm={
            "qwen3_r83_nf4_1v": preds_r83_1v,
            "qwen3_r84_v4_rot4_s101": preds_r84_s101,
            "qwen3_r85_v4v5_dualscale": preds_r85_dual,
            "qwen3_r87_v4_3seed_rot4_ens": preds_r87_3s,
            "qwen3_r87_v4_3seed_plus_v5_ens": preds_r87_3s_v5,
        },
        arm_calls_by_arm={
            "qwen3_r83_nf4_1v": r83_v4_1v_calls,
            "qwen3_r84_v4_rot4_s101": agg_s101,
            "qwen3_r85_v4v5_dualscale": _blend_rot4([(agg_s101, 0.5), (agg_v5, 0.5)], cids_607),
            "qwen3_r87_v4_3seed_rot4_ens": track_a_maps["qwen3_r87_v4_3seed_rot4_ens"],
            "qwen3_r87_v4_3seed_plus_v5_ens": track_a_maps["qwen3_r87_v4_3seed_plus_v5_ens"],
        },
    )

    sat_doc = {
        "schema_version": "r87_saturation_and_oracle_v1",
        "three_seed_v4_rot4": {"per_seed": seed_recs, "summary": three_seed_stats},
        "paired_family_comparisons": paired_comparisons,
        "oracle_upper_bound_and_error_decomposition": oracle_decomp,
    }
    (R87_ARTIFACTS / "saturation_audit_r87.json").write_text(json.dumps(sat_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Costs CSV
    def _meta_cost(name: str, phase: str) -> Dict[str, Any]:
        m = json.loads((RAW_DIR / name).read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _meta_cost("r87_v4_s202_rot4_meta.json", "s2_v4_s202_rot4"),
        _meta_cost("r87_v4_s303_rot4_meta.json", "s2_v4_s303_rot4"),
        _meta_cost("r87_fpic12_bf16_v4_rot4_meta.json", "fpic12_bf16_rot4"),
        _meta_cost("r87_nl_s1_v2_train_meta.json", "train_nl_s1_v2"),
        _meta_cost("r87_nl60_s1_v2_meta.json", "infer_nl60_s1_v2"),
        _meta_cost("r87_nl60_s2_v2_rot4_meta.json", "infer_nl60_s2_v2_rot4"),
    ]
    _write_csv(R87_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R87_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r87_score_report_v1",
        "round": "phase1_round87",
        "all_dual_scorers_exact": True,
        "track_a_3seed_rot4": track_a_summary,
        "three_seed_stability": sat_doc["three_seed_v4_rot4"],
        "ece_10bin": ece_stats,
        "conf_sweep": conf_sweep,
        "track_b_fpic12_bf16_rot4": fpic_summary,
        "track_b_fpic12_2x2": fpic_2x2,
        "track_c_nl60_v2": nl_summary,
        "track_c_baselines": {"r78_nl_inst": json.loads(R78_SUMMARY.read_text(encoding="utf-8"))["arms"]["qwen3_r78_nl_inst"], "r86": r86_rep["track_c_nl60"], "r85_cpu_filter": json.loads(R85_REPORT.read_text(encoding="utf-8"))["nl_60q_upgraded"]["qwen3_r85_v4v5_dualscale_nl_cpu"]},
        "track_d_paired_stats": paired_comparisons,
        "track_d_oracle_decomp": oracle_decomp,
        "costs": costs_rows,
    }
    (R87_ARTIFACTS / "phase1_round87_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    a3 = track_a_summary["qwen3_r87_v4_3seed_rot4_ens"]["6board_dslr_dev_6fam_583gt"]
    a3v5 = track_a_summary["qwen3_r87_v4_3seed_plus_v5_ens"]["6board_dslr_dev_6fam_583gt"]
    fp87 = fpic_summary["fpic12_189gt"]
    nl_s1 = nl_summary["qwen3_r87_nl_s1_v2"]
    nl_2p = nl_summary["qwen3_r87_nl_2stage_pure"]
    nl_2s = nl_summary["qwen3_r87_nl_2stage_scoped"]
    lines = [
        "# Phase 1 Round 87 — 3-Seed Stability, `FPIC12` 2x2 Matrix, Warm-Started NL v2 & Saturation Audit",
        "",
        "## 1. Track A: 3-Seed Stability & Same-Model Ensemble Saturation (`DSLR_DEV_6FAM`, `583 GT`)",
        f"- **3-Seed `Crop7-v4 Rot4-TTA` (`s101/s202/s303`)**: `6-Fam Micro-F1 = {three_seed_stats['f1_6fam']['mean']:.4f} +/- {three_seed_stats['f1_6fam']['sample_std']:.4f}`, `5-fresh = {three_seed_stats['f1_5fresh']['mean']:.4f} +/- {three_seed_stats['f1_5fresh']['sample_std']:.4f}`, `Macro-F1 = {three_seed_stats['macro_f1']['mean']:.4f} +/- {three_seed_stats['macro_f1']['sample_std']:.4f}`, `Micro-AP50 = {three_seed_stats['micro_ap50']['mean']:.4f} +/- {three_seed_stats['micro_ap50']['sample_std']:.4f}`.",
        f"- **12-View 3-Seed Ensemble (`v4_3seed_rot4_ens`)**: `TP={a3['micro_iou50']['tp']}/583, FP={a3['micro_iou50']['fp']}, Micro-F1={a3['micro_iou50']['f1']:.4f}, Macro-F1={a3['macro_f1']:.4f}, AP50={a3['coco_ap']['micro_AP50']:.4f}, ECE={ece_stats['qwen3_r87_v4_3seed_rot4_ens']['ece_10bin']:.4f}`.",
        f"- **16-View `3-Seed + v5` Ensemble (`v4_3seed_plus_v5_ens`)**: `TP={a3v5['micro_iou50']['tp']}/583, FP={a3v5['micro_iou50']['fp']}, Micro-F1={a3v5['micro_iou50']['f1']:.4f}, Macro-F1={a3v5['macro_f1']:.4f}, AP50={a3v5['coco_ap']['micro_AP50']:.4f}, ECE={ece_stats['qwen3_r87_v4_3seed_plus_v5_ens']['ece_10bin']:.4f}`.",
        "",
        "## 2. Track B: Complete Cross-Domain `FPIC12` 2x2 Matrix (`189 GT`, 0 FPIC train)",
        "",
        "| Stage-1 Precision | Stage-2 Views | TP/189 | FP | Micro-F1 | Macro-F1 | Micro-AP50 |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| R82 BF16 (`161 props`) | 1-view (`orig`) | {fpic_2x2['bf16_s1_v4_1v_r82']['micro_iou50']['tp']} | {fpic_2x2['bf16_s1_v4_1v_r82']['micro_iou50']['fp']} | {fpic_2x2['bf16_s1_v4_1v_r82']['micro_iou50']['f1']:.4f} | {fpic_2x2['bf16_s1_v4_1v_r82']['macro_f1']:.4f} | {fpic_2x2['bf16_s1_v4_1v_r82']['coco_ap']['micro_AP50']:.4f} |",
        f"| **R87 BF16 (`161 props`)** | **4-view Rot4** | **{fp87['micro_iou50']['tp']}** | **{fp87['micro_iou50']['fp']}** | **{fp87['micro_iou50']['f1']:.4f}** | **{fp87['macro_f1']:.4f}** | **{fp87['coco_ap']['micro_AP50']:.4f}** |",
        f"| R86 NF4 (`118 props`) | 1-view (`orig`) | {fpic_2x2['nf4_s1_v4_1v_r86']['micro_iou50']['tp']} | {fpic_2x2['nf4_s1_v4_1v_r86']['micro_iou50']['fp']} | {fpic_2x2['nf4_s1_v4_1v_r86']['micro_iou50']['f1']:.4f} | {fpic_2x2['nf4_s1_v4_1v_r86']['macro_f1']:.4f} | {fpic_2x2['nf4_s1_v4_1v_r86']['coco_ap']['micro_AP50']:.4f} |",
        f"| R86 NF4 (`118 props`) | 4-view Rot4 | {fpic_2x2['nf4_s1_v4_rot4_r86']['micro_iou50']['tp']} | {fpic_2x2['nf4_s1_v4_rot4_r86']['micro_iou50']['fp']} | {fpic_2x2['nf4_s1_v4_rot4_r86']['micro_iou50']['f1']:.4f} | {fpic_2x2['nf4_s1_v4_rot4_r86']['macro_f1']:.4f} | {fpic_2x2['nf4_s1_v4_rot4_r86']['coco_ap']['micro_AP50']:.4f} |",
        "",
        "## 3. Track C: Warm-Started Balanced NL v2 (`60` Unseen Queries, `251` GT)",
        "",
        "| Arm | TP/251 | FP | Micro-F1 | `single_present` | `exclusion` | `region_half` | Leaks | Absent |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| R87 `nl_s1_v2` (Stage-1 only) | {nl_s1['overall']['tp']} | {nl_s1['overall']['fp']} | {nl_s1['overall']['f1']:.4f} | {nl_s1['by_query_type']['single_present']['f1']:.4f} | {nl_s1['by_query_type']['exclusion']['f1']:.4f} | {nl_s1['by_query_type']['region_half']['f1']:.4f} | {nl_s1['unauth_leaks']} | {nl_s1['absent_empty']} |",
        f"| **R87 `nl_2stage_pure`** | **{nl_2p['overall']['tp']}** | {nl_2p['overall']['fp']} | **{nl_2p['overall']['f1']:.4f}** | {nl_2p['by_query_type']['single_present']['f1']:.4f} | {nl_2p['by_query_type']['exclusion']['f1']:.4f} | {nl_2p['by_query_type']['region_half']['f1']:.4f} | {nl_2p['unauth_leaks']} | {nl_2p['absent_empty']} |",
        f"| **R87 `nl_2stage_scoped`** | **{nl_2s['overall']['tp']}** | {nl_2s['overall']['fp']} | **{nl_2s['overall']['f1']:.4f}** | {nl_2s['by_query_type']['single_present']['f1']:.4f} | {nl_2s['by_query_type']['exclusion']['f1']:.4f} | {nl_2s['by_query_type']['region_half']['f1']:.4f} | {nl_2s['unauth_leaks']} | {nl_2s['absent_empty']} |",
        "",
        "## 4. Track D: Oracle Ceiling & Paired Family Bootstrap (`N=6 Families`)",
        f"- **Frozen 607-Proposal Oracle Ceiling**: Stage-1 GeomTP = `{oracle_decomp['stage1_geom_1to1_tp']}/583` (`{oracle_decomp['stage1_geom_recall']*100:.2f}%`), pure Stage-1 miss = `{oracle_decomp['stage1_miss_count']}`, **Oracle Stage-2 F1 Ceiling = `{oracle_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}`**.",
        f"- **R84 Rot4 vs R83 1v**: `delta={paired_comparisons['r84_v4_rot4_vs_r83_nf4_1v']['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{paired_comparisons['r84_v4_rot4_vs_r83_nf4_1v']['win_tie_loss']}`, 10k-boot 95% CI=`{paired_comparisons['r84_v4_rot4_vs_r83_nf4_1v']['bootstrap_10000_ci95']}`.",
        f"- **R87 3-Seed Ens vs R84 s101**: `delta={paired_comparisons['r87_v4_3seed_rot4_vs_r84_v4_rot4_s101']['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{paired_comparisons['r87_v4_3seed_rot4_vs_r84_v4_rot4_s101']['win_tie_loss']}`, 10k-boot 95% CI=`{paired_comparisons['r87_v4_3seed_rot4_vs_r84_v4_rot4_s101']['bootstrap_10000_ci95']}`.",
        f"- **R87 Qwen3 vs R85 Qwen2**: `delta={paired_comparisons['qwen3_r87_3seed_rot4_vs_qwen2_r85_rot4']['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{paired_comparisons['qwen3_r87_3seed_rot4_vs_qwen2_r85_rot4']['win_tie_loss']}`, 10k-boot 95% CI=`{paired_comparisons['qwen3_r87_3seed_rot4_vs_qwen2_r85_rot4']['bootstrap_10000_ci95']}`.",
    ]
    (R87_ARTIFACTS / "phase1_round87_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    handoff = {
        "round": "phase1_round87",
        "question": "What is the 3-seed stability, full FPIC12 2x2 cross-domain interaction, warm-started NL v2 recovery, and Stage-1/Stage-2 Oracle saturation boundary?",
        "three_seed_f1": f"{three_seed_stats['f1_6fam']['mean']:.4f} +/- {three_seed_stats['f1_6fam']['sample_std']:.4f}",
        "ens_3seed_f1": a3["micro_iou50"]["f1"],
        "ens_3seed_plus_v5_f1": a3v5["micro_iou50"]["f1"],
        "fpic12_bf16_rot4_f1": fp87["micro_iou50"]["f1"],
        "nl_v2_2stage_pure_f1": nl_2p["overall"]["f1"],
        "nl_v2_2stage_scoped_f1": nl_2s["overall"]["f1"],
        "oracle_f1_ceiling": oracle_decomp["oracle_stage2_f1_ceiling_at_frozen_proposals"],
    }
    (R87_ARTIFACTS / "handoff.md").write_text("\n".join(f"- **{k}**: `{v}`" for k, v in handoff.items()) + "\n", encoding="utf-8")

    print(f"R87_3SEED mean={three_seed_stats['f1_6fam']['mean']:.4f}+-{three_seed_stats['f1_6fam']['sample_std']:.4f} | 3S_ENS={a3['micro_iou50']['f1']:.4f} | 3S+V5={a3v5['micro_iou50']['f1']:.4f}")
    print(f"R87_FPIC12_BF16_ROT4 TP={fp87['micro_iou50']['tp']}/189 FP={fp87['micro_iou50']['fp']} MicroF1={fp87['micro_iou50']['f1']:.4f} MacroF1={fp87['macro_f1']:.4f}")
    print(f"R87_NL_V2 S1={nl_s1['overall']['f1']:.4f} 2S_PURE={nl_2p['overall']['f1']:.4f} 2S_SCOPED={nl_2s['overall']['f1']:.4f} leaks={nl_2p['unauth_leaks']}/{nl_2s['unauth_leaks']}")
    print(f"R87_ORACLE GeomTP={oracle_decomp['stage1_geom_1to1_tp']}/583 Ceiling={oracle_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}")
    print("LOCK_AND_SCORE_R87_OK")


if __name__ == "__main__":
    main()
