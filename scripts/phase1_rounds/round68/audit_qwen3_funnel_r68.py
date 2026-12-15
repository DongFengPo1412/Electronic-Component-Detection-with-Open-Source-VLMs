"""Step 4: Qwen3 Rare-Class (0/17) & Dense-Board (19/75 pcb_4f_cc_10) Stage-by-Stage Funnel Audit + R63 FP Forensics."""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, cleanroom_match_case  # noqa: E402
from guard_r68 import assert_not_sealed_path  # noqa: E402

ART_R68 = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
CACHE_RAW_R68 = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\raw")
ART_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\artifacts")
CACHE_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks")

FICS_DEV6_GT_P = CACHE_ROOT / "pcb-phase1-round13-20261129" / "sealed_gt" / "r13_fics_dev6_gt_sealed.json"
NAT6_GT_P = CACHE_ROOT / "pcb-phase1-round08-20261129" / "sealed_gt" / "r8_qwen2_natural_gt_sealed.json"
R5_GT_P = CACHE_ROOT / "pcb-phase1-round05-20261128" / "sealed_gt" / "r5_newboard_768_gt_sealed.json"
R6_GT_P = CACHE_ROOT / "pcb-phase1-round06-20261128" / "sealed_gt" / "r6_blind_fpic_768_gt_sealed.json"

RARE_CLASSES = ("inductor", "diode", "transistor")
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]


def _load_json(p: pathlib.Path) -> Any:
    assert_not_sealed_path(p)
    return json.loads(p.read_text(encoding="utf-8"))


def _load_jsonl(p: pathlib.Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(p)
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _board_of_wid(wid: str) -> str:
    if wid.startswith("s28"):
        return "s28"
    if wid.startswith("s29"):
        return "s29"
    if wid.startswith("s30"):
        return "s30"
    if wid.startswith("pcb_"):
        return wid.rsplit("_w", 1)[0]
    return wid


def main() -> None:
    ART_R68.mkdir(parents=True, exist_ok=True)
    CACHE_RAW_R68.mkdir(parents=True, exist_ok=True)

    p67 = _load_json(ART_ROOT / "pcb-phase1-round67-20261129" / "phase1_round67_frozen_protocol.json")
    cf = p67["cached_files"]

    fics_gt = _load_json(FICS_DEV6_GT_P)
    nat6_gt = _load_json(NAT6_GT_P)
    r5_gt = _load_json(R5_GT_P)
    r6_gt = _load_json(R6_GT_P)
    fpic12_gt = {**r5_gt, **r6_gt}

    # Load Stage-1 pools
    fast_pools = _load_json(pathlib.Path(cf["r65_fast_s1_pools"]["path"]))["fast5_r22"]
    u8_cands = _load_json(pathlib.Path(cf["r51_union8_candidates"]["path"]))["candidates"]
    z_cands = _load_json(pathlib.Path(cf["r53_z_new_candidates"]["path"]))["candidates"]
    rot_cands = _load_json(pathlib.Path(cf["r60_rot_new_candidates"]["path"]))["candidates"]
    rot270_raw_cands = _load_json(CACHE_ROOT / "pcb-phase1-round64-20261129" / "r64_rot270_new_candidates.json")["candidates"]

    # Base bf16 rows
    lk14 = _load_json(ART_ROOT / "pcb-phase1-round14-20261129" / "phase1_round14_pre_gt_lock.json")
    lk45 = _load_json(ART_ROOT / "pcb-phase1-round45-20261129" / "phase1_round45_pre_gt_lock.json")
    base_rows = (
        _load_jsonl(pathlib.Path(lk45["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
        + _load_jsonl(pathlib.Path(lk14["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
        + _load_jsonl(pathlib.Path(lk14["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    )

    # Refined pools (r63_pools has u8, z, rot; plus r64_rot270_tta8_consensus)
    r63_pools = _load_json(pathlib.Path(cf["r63_pools"]["path"]))["pools"]
    rot270_cons = _load_json(pathlib.Path(cf["r64_rot270_tta8_consensus"]["path"]))["consensus"]
    heavy_pools: Dict[str, Any] = dict(r63_pools)
    for k, rec in rot270_cons.items():
        heavy_pools[k] = {
            "suite": rec["suite"], "case_id": rec["case_id"], "src": "rot270",
            "tta8": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
            "tta12": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
            "ref_cls_counts": rec.get("ref_cls_counts", {}),
        }

    # Verifier & Specialist-6 score maps
    u8_r49 = _load_json(pathlib.Path(cf["r51_r49ver_tta4"]["path"]))["scores"]
    u8_r52 = _load_json(pathlib.Path(cf["r52_ver2_tta4"]["path"]))["scores"]
    z_ver = _load_json(pathlib.Path(cf["r53_z_ver4_tta4"]["path"]))["scores"]
    r54_ver = _load_json(pathlib.Path(cf["r54_ver4_tta4"]["path"]))["scores"]
    r55_ver = _load_json(pathlib.Path(cf["r55_ver3_tta4"]["path"]))["scores"]
    r57_ver = _load_json(pathlib.Path(cf["r57_ver384_tta4"]["path"]))["scores"]
    r58_ver = _load_json(pathlib.Path(cf["r58_ver8_tta4"]["path"]))["scores"]
    r59_ver = _load_json(pathlib.Path(cf["r59_ver8_tta4"]["path"]))["scores"]
    r60_ver = _load_json(pathlib.Path(cf["r60_ver8_tta4"]["path"]))["scores"]
    r62_ver = _load_json(pathlib.Path(cf["r62_ver10_tta4"]["path"]))["scores"]
    rot270_ver = _load_json(pathlib.Path(cf["r64_rot270_ver8_cls6_tta4"]["path"]))["ver8_scores"]
    r63_spec6 = _load_json(pathlib.Path(cf["r63_cls384_bal_tta4"]["path"]))["scores"]
    r64_ver6 = _load_json(pathlib.Path(cf["r64_ver6_halo_tta4"]["path"]))["scores"]
    r66_ver8 = _load_json(pathlib.Path(cf["r66_ver8_denoise_scores"]["path"]))["scores"]
    r67_ver9 = _load_json(CACHE_ROOT / "pcb-phase1-round67-20261129" / "raw" / "stage1_qwen3_r67_ver9_cleanpn_scores.json")["scores"]

    def get_all_probs(rk: str) -> Optional[Dict[str, Dict[str, float]]]:
        p64 = r64_ver6.get(rk, {}).get("tta4", {}).get("probs")
        p66 = r66_ver8.get(rk, {}).get("den2_tta4", {}).get("probs")
        p67 = r67_ver9.get(rk, {}).get("v9_tta4", {}).get("probs")
        p_spec6 = r63_spec6.get(rk, {}).get("tta4", {}).get("probs")
        p49 = p52 = p55 = p57 = None
        for vm in (rot270_ver, r62_ver, r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                p49 = rec["r49_tta4"]["probs"]
                p52 = rec["r52_tta4"]["probs"]
                p55 = rec["r55_tta4"]["probs"]
                p57 = rec["r57_tta4"]["probs"]
                break
        if p49 is None:
            if rk in r57_ver:
                p57 = r57_ver[rk]["tta4"]["probs"]
            if rk in r55_ver:
                p55 = r55_ver[rk]["tta4"]["probs"]
            if rk in r54_ver:
                p49 = r54_ver[rk]["r49_tta4"]["probs"]
                p52 = r54_ver[rk]["r52_tta4"]["probs"]
            elif rk in z_ver:
                p49 = z_ver[rk]["r49_tta4"]["probs"]
                p52 = z_ver[rk]["r52_tta4"]["probs"]
            elif rk in u8_r49 and rk in u8_r52:
                p49 = u8_r49[rk]["tta4"]["probs"]
                p52 = u8_r52[rk]["tta4"]["probs"]
        if p49 is None or p52 is None or p55 is None or p57 is None:
            return None
        ver8 = {c: 0.20 * p49[c] + 0.25 * p52[c] + 0.20 * p55[c] + 0.35 * p57[c] for c in CLASS_NAMES}
        out = {"ver8": ver8}
        if p64:
            out["r64_v6"] = p64
            out["ens10halo"] = {c: 0.80 * ver8[c] + 0.20 * p64[c] for c in CLASS_NAMES}
        if p66:
            out["r66_v8"] = p66
        if p67:
            out["r67_v9"] = p67
        if p64 and p66 and p67:
            out["ens14hr"] = {c: 0.13*p49[c] + 0.17*p52[c] + 0.13*p55[c] + 0.23*p57[c] + 0.10*p64[c] + 0.09*p66[c] + 0.15*p67[c] for c in CLASS_NAMES}
        if p_spec6:
            out["r63_spec6"] = {**p_spec6, "none": 0.0}
        return out

    # Load final locked predictions for R60, R63 (all 12), R64, R66, R67
    def load_locked_cfg(r: str, cfg: str) -> Dict[str, List[Dict[str, Any]]]:
        lp = _load_json(ART_ROOT / f"pcb-phase1-round{r}-20261129" / f"phase1_round{r}_pre_gt_lock.json")["files"]
        out: Dict[str, List[Dict[str, Any]]] = {}
        for sn in ("fics_dev6", "nat6", "fpic_extra6"):
            for row in _load_jsonl(pathlib.Path(lp[f"{cfg}:{sn}"]["path"])):
                if row.get("query_kind") == "six_class":
                    out[row["case_id"]] = row.get("predictions_in_scope", [])
        return out

    preds_r60 = load_locked_cfg("60", "r60_u14_v3_ens8_p48_a65_r58")
    preds_r64 = load_locked_cfg("64", "r64_ens10halo_u8only_v3_p50")
    preds_r66 = load_locked_cfg("66", "r66_ens12denhr_distinct12_u16strict_v3")
    preds_r67 = load_locked_cfg("67", "r67_ens14hr_distinct12_u14_v4")
    preds_r63_tri = load_locked_cfg("63", "r63_tta8_trispec_u14_hr_p48")
    preds_r63_bal = load_locked_cfg("63", "r63_tta8_tribal_u8_p55")
    preds_r45 = {
        row["case_id"]: row
        for sn in ("fics_dev6", "nat6", "fpic_extra6")
        for row in _load_jsonl(pathlib.Path(lk45["raw_inference_files"][f"r45_ms6_ce_cons2_{sn}"]["path"]))
        if row.get("query_kind") == "six_class"
    }

    # Index raw Stage-1 candidates by (suite, case_id)
    by_sc_base: Dict[str, List[Dict[str, Any]]] = {}
    for row in base_rows:
        if row.get("query_kind") == "six_class":
            by_sc_base[row["case_id"]] = row.get("predictions_in_scope", [])

    by_sc_fast5: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in fast_pools:
        by_sc_fast5[(c["suite"], c["case_id"])].append(c)

    by_sc_u8: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in u8_cands:
        by_sc_u8[(c["suite"], c["case_id"])].append(c)

    by_sc_z: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in z_cands:
        by_sc_z[(c["suite"], c["case_id"])].append(c)

    by_sc_rot: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in rot_cands:
        by_sc_rot[(c["suite"], c["case_id"])].append(c)

    by_sc_rot270: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in rot270_raw_cands:
        by_sc_rot270[(c["suite"], c["case_id"])].append(c)

    by_sc_heavy: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in heavy_pools.values():
        by_sc_heavy[(rec["suite"], rec["case_id"])].append(rec)

    # Trace every GT across fics_dev6 and fpic12_combined
    def trace_suite(sname_list: List[Tuple[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
        traced: List[Dict[str, Any]] = []
        for sname, gt_map in sname_list:
            for cid, gobj in sorted(gt_map.items()):
                if not cid.endswith("__six_class"):
                    continue
                wid = gobj.get("window_id", cid.split("__")[0])
                bid = _board_of_wid(wid)
                eff_sname = "nat6" if (cid in nat6_gt) else ("fpic_extra6" if wid.startswith("pcb_") else "fics_dev6")
                g_boxes = [{"id": b.get("id", i + 1), **b} for i, b in enumerate(gobj["boxes"])]

                # Final 1-to-1 strict matching per config so we know exact TP status
                m_r64 = cleanroom_match_case(g_boxes, preds_r64.get(cid, []), ignore_regions=gobj.get("ignore", []))
                m_r67 = cleanroom_match_case(g_boxes, preds_r67.get(cid, []), ignore_regions=gobj.get("ignore", []))
                m_r60 = cleanroom_match_case(g_boxes, preds_r60.get(cid, []), ignore_regions=gobj.get("ignore", []))
                m_r63t = cleanroom_match_case(g_boxes, preds_r63_tri.get(cid, []), ignore_regions=gobj.get("ignore", []))
                m_r63b = cleanroom_match_case(g_boxes, preds_r63_bal.get(cid, []), ignore_regions=gobj.get("ignore", []))

                r64_gt_tp = {gr["id"] for gr in m_r64["gt_rows"] if gr["match_status"] == "TP_GT"}
                r67_gt_tp = {gr["id"] for gr in m_r67["gt_rows"] if gr["match_status"] == "TP_GT"}
                r60_gt_tp = {gr["id"] for gr in m_r60["gt_rows"] if gr["match_status"] == "TP_GT"}
                r63t_gt_tp = {gr["id"] for gr in m_r63t["gt_rows"] if gr["match_status"] == "TP_GT"}
                r63b_gt_tp = {gr["id"] for gr in m_r63b["gt_rows"] if gr["match_status"] == "TP_GT"}

                c_base = by_sc_base.get(cid, [])
                c_fast5 = by_sc_fast5.get((eff_sname, cid), [])
                c_u8 = by_sc_u8.get((eff_sname, cid), [])
                c_u10 = c_u8 + by_sc_z.get((eff_sname, cid), [])
                c_u14 = c_u10 + by_sc_rot.get((eff_sname, cid), [])
                c_u16 = c_u14 + by_sc_rot270.get((eff_sname, cid), [])
                recs = by_sc_heavy.get((eff_sname, cid), [])

                for g in g_boxes:
                    bb = g["bbox_xyxy"]
                    gid = g["id"]
                    lbl = g["label"]
                    side_px = max(bb[2] - bb[0], bb[3] - bb[1])

                    def best_raw_iou(clist):
                        biou, blbl = 0.0, ""
                        for c in clist:
                            ov = cleanroom_box_iou(bb, c["bbox_xyxy"])
                            if ov > biou:
                                biou = ov
                                blbl = str(c.get("label", c.get("majority_label", "")))
                        return round(biou, 4), blbl

                    base_iou, base_lbl = best_raw_iou(c_base)
                    f5_iou, _ = best_raw_iou(c_fast5)
                    u8_iou, u8_lbl = best_raw_iou(c_u8)
                    u10_iou, _ = best_raw_iou(c_u10)
                    u14_iou, _ = best_raw_iou(c_u14)
                    u16_iou, _ = best_raw_iou(c_u16)

                    # Best refined boxes across u8, u14 (tta8/tta12), u16
                    best_ref_u8 = (0.0, 0, None, None)
                    best_ref_u14 = (0.0, 0, None, None)
                    best_ref_u16 = (0.0, 0, None, None)
                    best_ref_d12 = (0.0, 0, None, None)
                    for rec in recs:
                        src = rec["src"]
                        bb8, v8 = rec["tta8"]["cons_bb"], int(rec["tta8"]["ref_votes"])
                        if bb8 is not None:
                            ov = cleanroom_box_iou(bb, bb8)
                            if src == "u8" and ov > best_ref_u8[0]:
                                best_ref_u8 = (round(ov, 4), v8, bb8, rec)
                            if src in ("u8", "z", "rot") and ov > best_ref_u14[0]:
                                best_ref_u14 = (round(ov, 4), v8, bb8, rec)
                            if ov > best_ref_u16[0]:
                                best_ref_u16 = (round(ov, 4), v8, bb8, rec)
                        bb12, v12 = rec["tta12"]["cons_bb"], int(rec["tta12"]["ref_votes"])
                        if bb12 is not None and src in ("u8", "z", "rot"):
                            ov12 = cleanroom_box_iou(bb, bb12)
                            if ov12 > best_ref_d12[0]:
                                best_ref_d12 = (round(ov12, 4), v12, bb12, rec)

                    # Inspect Verifier & Specialist-6 probabilities at best refined u16 (fallback best d12)
                    probe_bb = best_ref_u16[2] or best_ref_d12[2]
                    probe_rec = best_ref_u16[3] or best_ref_d12[3]
                    probs_bundle = None
                    if probe_bb is not None:
                        rk = _box_key(eff_sname, cid, probe_bb)
                        probs_bundle = get_all_probs(rk)

                    # Extract diagnostic numbers for R64/R67 loss stage
                    e14_probs = probs_bundle.get("ens14hr") if probs_bundle else None
                    e10_probs = probs_bundle.get("ens10halo") if probs_bundle else None
                    v6_probs = probs_bundle.get("r64_v6") if probs_bundle else None
                    v9_probs = probs_bundle.get("r67_v9") if probs_bundle else None
                    s6_probs = probs_bundle.get("r63_spec6") if probs_bundle else None

                    e14_top_c = max(CLASS_NAMES, key=lambda c: e14_probs[c]) if e14_probs else "NA"
                    e14_top_p = round(e14_probs[e14_top_c], 4) if e14_probs else 0.0
                    e14_true_p = round(e14_probs[lbl], 4) if e14_probs else 0.0
                    e14_none_p = round(e14_probs["none"], 4) if e14_probs else 0.0
                    s6_top_c = max(CANONICAL_SIX, key=lambda c: s6_probs[c]) if s6_probs else "NA"
                    s6_top_p = round(s6_probs[s6_top_c], 4) if s6_probs else 0.0
                    s6_true_p = round(s6_probs[lbl], 4) if s6_probs else 0.0

                    # Check NMS suppression on final predictions (R67 & R64)
                    def final_overlap_info(plist):
                        best_ov, best_p = 0.0, None
                        for p in plist:
                            ov = cleanroom_box_iou(bb, p["bbox_xyxy"])
                            if ov > best_ov:
                                best_ov, best_p = ov, p
                        return round(best_ov, 4), (best_p["label"] if best_p else "NONE")

                    fin64_ov, fin64_lbl = final_overlap_info(preds_r64.get(cid, []))
                    fin67_ov, fin67_lbl = final_overlap_info(preds_r67.get(cid, []))

                    # Determine R67 loss stage (on u14) and R64 loss stage (on u8)
                    def classify_loss_stage(is_tp: bool, s1_iou: float, ref_tuple, fin_ov: float, fin_lbl: str, ver_probs: Optional[Dict[str, float]], min_v: int, th: float) -> str:
                        if is_tp:
                            return "SURVIVED_STRICT_TP"
                        if fin_ov >= 0.50 and fin_lbl != lbl:
                            return f"L5_final_box_wrong_class({fin_lbl})"
                        if s1_iou < 0.30:
                            return "L1_no_s1_proposal_iou_lt_0_30"
                        ref_ov, ref_v, _, _ = ref_tuple
                        if ref_ov < 0.50 or ref_v < min_v:
                            if s1_iou < 0.50 and ref_ov < 0.50:
                                return "L2_s1_near_miss_0_30_to_0_50_unrefined"
                            return "L3_dropped_or_degraded_by_refiner"
                        # Had refined box >= 0.50 & votes >= min_v
                        if ver_probs is None:
                            return "L4_verifier_missing_score"
                        top_c = max(CLASS_NAMES, key=lambda c: ver_probs[c])
                        top_p = ver_probs[top_c]
                        if top_c == "none":
                            return "L4_verifier_predicted_none"
                        if top_p < th:
                            return "L4_verifier_below_threshold"
                        if top_c != lbl:
                            return f"L5_verifier_misclassified({top_c})"
                        return "L6_killed_by_nms"

                    loss67 = classify_loss_stage(gid in r67_gt_tp, u14_iou, best_ref_u14, fin67_ov, fin67_lbl, e14_probs, 4, 0.45)
                    # For R64 check u8 specifically
                    u8_rk = _box_key(eff_sname, cid, best_ref_u8[2]) if best_ref_u8[2] is not None else None
                    u8_pb = get_all_probs(u8_rk) if u8_rk else None
                    loss64 = classify_loss_stage(gid in r64_gt_tp, u8_iou, best_ref_u8, fin64_ov, fin64_lbl, u8_pb.get("ens10halo") if u8_pb else None, 3, 0.50)

                    traced.append({
                        "suite": eff_sname,
                        "board_id": bid,
                        "window_id": wid,
                        "gt_id": gid,
                        "label": lbl,
                        "side_px_768": round(side_px, 1),
                        "bbox_xyxy": [round(x, 1) for x in bb],
                        "bf16_base_iou": base_iou,
                        "bf16_base_lbl": base_lbl,
                        "fast5_iou": f5_iou,
                        "u8_s1_iou": u8_iou,
                        "u10_s1_iou": u10_iou,
                        "u14_s1_iou": u14_iou,
                        "u16_s1_iou": u16_iou,
                        "ref_u8_iou": best_ref_u8[0],
                        "ref_u8_votes": best_ref_u8[1],
                        "ref_u14_iou": best_ref_u14[0],
                        "ref_u14_votes": best_ref_u14[1],
                        "ref_u16_iou": best_ref_u16[0],
                        "ref_u16_votes": best_ref_u16[1],
                        "ref_d12_iou": best_ref_d12[0],
                        "ref_d12_votes": best_ref_d12[1],
                        "ens14hr_top_cls": e14_top_c,
                        "ens14hr_top_p": e14_top_p,
                        "ens14hr_true_p": e14_true_p,
                        "ens14hr_none_p": e14_none_p,
                        "spec6_top_cls": s6_top_c,
                        "spec6_top_p": s6_top_p,
                        "spec6_true_p": s6_true_p,
                        "r60_tp": gid in r60_gt_tp,
                        "r64_tp": gid in r64_gt_tp,
                        "r67_tp": gid in r67_gt_tp,
                        "r63_trispec_tp": gid in r63t_gt_tp,
                        "r63_tribal_tp": gid in r63b_gt_tp,
                        "r64_loss_stage": loss64,
                        "r67_loss_stage": loss67,
                    })
        return traced

    all_fpic_traced = trace_suite([("fpic12_combined", fpic12_gt)])
    all_fics_traced = trace_suite([("fics_dev6", fics_gt)])

    # Export rare_class_funnel.csv (all rare-class GTs across fpic12 & fics_dev6)
    rare_rows = [r for r in (all_fpic_traced + all_fics_traced) if r["label"] in RARE_CLASSES]
    rare_cols = list(rare_rows[0].keys())
    with (ART_R68 / "rare_class_funnel.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rare_cols)
        w.writeheader()
        w.writerows(rare_rows)

    # Compute R68 Hypothesis Verdict Counts
    fpic_rare = [r for r in all_fpic_traced if r["label"] in RARE_CLASSES]
    rare_s1_u16_30 = sum(1 for r in fpic_rare if r["u16_s1_iou"] >= 0.30)
    rare_s1_u16_50 = sum(1 for r in fpic_rare if r["u16_s1_iou"] >= 0.50)
    rare_ref_u16_50 = sum(1 for r in fpic_rare if max(r["ref_u16_iou"], r["ref_d12_iou"]) >= 0.50)
    rare_ref_v3_50 = sum(1 for r in fpic_rare if (r["ref_u16_iou"] >= 0.50 and r["ref_u16_votes"] >= 3) or (r["ref_d12_iou"] >= 0.50 and r["ref_d12_votes"] >= 5))

    pcb4 = [r for r in all_fpic_traced if r["board_id"] == "pcb_4f_cc_10"]
    pcb4_r67_misses = [r for r in pcb4 if not r["r67_tp"]]
    pcb4_miss_u16_lt50 = sum(1 for r in pcb4_r67_misses if r["u16_s1_iou"] < 0.50)
    pcb4_miss_u16_lt30 = sum(1 for r in pcb4_r67_misses if r["u16_s1_iou"] < 0.30)

    # Per-board funnel stats across all 4 FPIC boards
    by_board_audit: Dict[str, Any] = {}
    for bid in ("pcb_33f_cc_11", "pcb_44f_cc_16", "pcb_32f_cc_12", "pcb_4f_cc_10"):
        brows = [r for r in all_fpic_traced if r["board_id"] == bid]
        trunc_r45 = sum(1 for wid in {r["window_id"] for r in brows} if preds_r45.get(f"{wid}__six_class", {}).get("truncated"))
        loss64_cnt = collections.Counter(r["r64_loss_stage"] for r in brows)
        loss67_cnt = collections.Counter(r["r67_loss_stage"] for r in brows)
        by_board_audit[bid] = {
            "gt_total": len(brows),
            "size_small_lt48": sum(1 for r in brows if r["side_px_768"] < 48.0),
            "size_med_48_96": sum(1 for r in brows if 48.0 <= r["side_px_768"] < 96.0),
            "size_large_ge96": sum(1 for r in brows if r["side_px_768"] >= 96.0),
            "r45_truncated_windows": trunc_r45,
            "s1_fast5_iou50": sum(1 for r in brows if r["fast5_iou"] >= 0.50),
            "s1_u8_iou30": sum(1 for r in brows if r["u8_s1_iou"] >= 0.30),
            "s1_u8_iou50": sum(1 for r in brows if r["u8_s1_iou"] >= 0.50),
            "s1_u14_iou50": sum(1 for r in brows if r["u14_s1_iou"] >= 0.50),
            "s1_u16_iou30": sum(1 for r in brows if r["u16_s1_iou"] >= 0.30),
            "s1_u16_iou50": sum(1 for r in brows if r["u16_s1_iou"] >= 0.50),
            "ref_u16_iou50_anyv": sum(1 for r in brows if max(r["ref_u16_iou"], r["ref_d12_iou"]) >= 0.50),
            "ref_u16_iou50_v3": sum(1 for r in brows if r["ref_u16_iou"] >= 0.50 and r["ref_u16_votes"] >= 3),
            "r60_tp": sum(1 for r in brows if r["r60_tp"]),
            "r64_tp": sum(1 for r in brows if r["r64_tp"]),
            "r67_tp": sum(1 for r in brows if r["r67_tp"]),
            "r64_loss_stages": dict(loss64_cnt),
            "r67_loss_stages": dict(loss67_cnt),
        }

    # R63 Extra-FP Forensics: compare r63_tta8_trispec_u14_hr_p48 FPs against R64 GTs and R64 preds
    r63_fp_forensics = {"recovered_rare_gts": [], "extra_fps_by_class": collections.Counter(), "extra_fps_sample": []}
    for r in fpic_rare:
        if r["r63_trispec_tp"] and not r["r64_tp"]:
            r63_fp_forensics["recovered_rare_gts"].append({
                "window_id": r["window_id"], "gt_id": r["gt_id"], "label": r["label"], "side_px_768": r["side_px_768"],
                "spec6_true_p": r["spec6_true_p"], "ens14hr_true_p": r["ens14hr_true_p"], "r67_loss_stage": r["r67_loss_stage"],
            })
    for cid, gobj in sorted(fpic12_gt.items()):
        if not cid.endswith("__six_class"):
            continue
        g_boxes = [{"id": b.get("id", i + 1), **b} for i, b in enumerate(gobj["boxes"])]
        m63 = cleanroom_match_case(g_boxes, preds_r63_tri.get(cid, []), ignore_regions=gobj.get("ignore", []))
        m64 = cleanroom_match_case(g_boxes, preds_r64.get(cid, []), ignore_regions=gobj.get("ignore", []))
        for pr in m63["pred_rows"]:
            if pr["match_status"] == "FP":
                # Check if matched/near any GT of ANY class
                best_any = max(((cleanroom_box_iou(pr["bbox_xyxy"], g["bbox_xyxy"]), g["label"]) for g in g_boxes), default=(0.0, "none"))
                in_r64 = any(cleanroom_box_iou(pr["bbox_xyxy"], p64["bbox_xyxy"]) >= 0.70 and p64["label"] == pr["label"] for p64 in preds_r64.get(cid, []))
                if not in_r64:
                    r63_fp_forensics["extra_fps_by_class"][pr["label"]] += 1
                    if len(r63_fp_forensics["extra_fps_sample"]) < 30:
                        r63_fp_forensics["extra_fps_sample"].append({
                            "case_id": cid, "pred_label": pr["label"], "bbox_xyxy": pr["bbox_xyxy"],
                            "best_gt_iou_any_class": round(best_any[0], 3), "nearest_gt_label": best_any[1],
                        })
    r63_fp_forensics["extra_fps_by_class"] = dict(r63_fp_forensics["extra_fps_by_class"])

    # Frozen-score Single-Step Counterfactuals on u14 (diagnostic_counterfactual_only = True)
    def clean_nms(cands: List[Dict[str, Any]], same_iou: float = 0.45, cross_iou: float = 0.65) -> List[Dict[str, Any]]:
        kept = []
        for c in sorted(cands, key=lambda x: x["score"], reverse=True):
            bb = c["bbox_xyxy"]
            if any(cleanroom_box_iou(bb, k["bbox_xyxy"]) >= (same_iou if c["label"] == k["label"] else cross_iou) for k in kept):
                continue
            kept.append({"label": c["label"], "bbox_xyxy": bb})
        return kept

    def run_cf_fpic12(variant: str) -> Dict[str, Any]:
        tot_tp = tot_fp = tot_fn = rare_tp = 0
        for cid, gobj in sorted(fpic12_gt.items()):
            if not cid.endswith("__six_class"):
                continue
            wid = gobj.get("window_id", cid.split("__")[0])
            eff_sn = "nat6" if (cid in nat6_gt) else "fpic_extra6"
            cands = []
            for rec in by_sc_heavy.get((eff_sn, cid), []):
                src = rec["src"]
                if src == "rot270":
                    continue
                bb, votes = rec["tta8"]["cons_bb"], int(rec["tta8"]["ref_votes"])
                mv = 2 if variant == "drop_ref_vote_gate_v2" else 3
                if bb is None or votes < mv:
                    continue
                rk = _box_key(eff_sn, cid, bb)
                pb = get_all_probs(rk)
                if not pb or "ens14hr" not in pb:
                    continue
                pv = dict(pb["ens14hr"])
                if variant == "specialist6_rare_rescue" and "r63_spec6" in pb:
                    # Diagnostic: replace class probs with spec6 for rare-class candidates where non-none mass >= 0.45
                    sp = pb["r63_spec6"]
                    non_none = 1.0 - pv["none"]
                    top_sp = max(RARE_CLASSES, key=lambda c: sp[c])
                    if non_none >= 0.40 and sp[top_sp] >= 0.55:
                        pv[top_sp] = max(pv[top_sp], non_none * sp[top_sp] + 0.10)
                bc = max(CLASS_NAMES, key=lambda c: pv[c])
                th = 0.35 if (variant == "lower_thresh_p35" and bc != "none") else {"u8": 0.48, "z": 0.65, "rot": 0.58}[src]
                if bc != "none" and pv[bc] >= th:
                    cands.append({"label": bc, "bbox_xyxy": bb, "score": pv[bc]})
            kept = clean_nms(cands, same_iou=0.45, cross_iou=1.0 if variant == "disable_cross_class_nms" else 0.65)
            g_boxes = [{"id": b.get("id", i + 1), **b} for i, b in enumerate(gobj["boxes"])]
            m = cleanroom_match_case(g_boxes, kept, ignore_regions=gobj.get("ignore", []))
            tot_tp += m["tp"]
            tot_fp += m["fp"]
            tot_fn += m["fn"]
            rare_tp += sum(1 for gr in m["gt_rows"] if gr["match_status"] == "TP_GT" and gr["label"] in RARE_CLASSES)
        prec = tot_tp / max(1, tot_tp + tot_fp)
        rec_r = tot_tp / max(1, tot_tp + tot_fn)
        f1 = 2 * prec * rec_r / max(1e-9, prec + rec_r)
        return {"variant": variant, "diagnostic_counterfactual_only": True, "tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "f1": round(f1, 4), "rare_tp_of_17": rare_tp}

    counterfactuals = [run_cf_fpic12(v) for v in ("baseline_ens14hr_u14_v3", "disable_cross_class_nms", "drop_ref_vote_gate_v2", "lower_thresh_p35", "specialist6_rare_rescue")]

    out_audit = {
        "schema_version": "phase1_round68_funnel_audit_v1",
        "r68_hypothesis_verdict": {
            "rare_class_total_fpic12": len(fpic_rare),
            "rare_class_s1_u16_iou30": rare_s1_u16_30,
            "rare_class_s1_u16_iou50": rare_s1_u16_50,
            "rare_class_refined_any_iou50": rare_ref_u16_50,
            "rare_class_refined_v3_iou50": rare_ref_v3_50,
            "hyp_part1_ge9_of_17_refined": rare_ref_u16_50 >= 9,
            "pcb_4f_cc_10_gt": len(pcb4),
            "pcb_4f_cc_10_r67_misses": len(pcb4_r67_misses),
            "pcb_4f_cc_10_miss_u16_lt50": pcb4_miss_u16_lt50,
            "pcb_4f_cc_10_miss_u16_lt30": pcb4_miss_u16_lt30,
            "hyp_part2_ge28_of_56_s1_u16_miss": pcb4_miss_u16_lt50 >= 28,
            "rare_class_loss_breakdown_r67": dict(collections.Counter(r["r67_loss_stage"] for r in fpic_rare)),
            "rare_class_loss_breakdown_r64": dict(collections.Counter(r["r64_loss_stage"] for r in fpic_rare)),
        },
        "per_board_funnel": by_board_audit,
        "r63_extra_fp_forensics": r63_fp_forensics,
        "frozen_score_counterfactuals": counterfactuals,
        "fics_dev6_rare_summary": [
            {k: r[k] for k in ("window_id", "label", "side_px_768", "u16_s1_iou", "ref_u16_iou", "r64_tp", "r67_tp", "r67_loss_stage")}
            for r in all_fics_traced if r["label"] in RARE_CLASSES
        ],
    }
    (ART_R68 / "dense_board_miss_audit.json").write_text(json.dumps(out_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    hv = out_audit["r68_hypothesis_verdict"]
    print("STEP4_OK rare_s1_u16_50=", hv["rare_class_s1_u16_iou50"], "/17 rare_ref_any_50=", hv["rare_class_refined_any_iou50"], "/17 rare_ref_v3_50=", hv["rare_class_refined_v3_iou50"])
    print("  hyp_part1(>=", 9, ")=", hv["hyp_part1_ge9_of_17_refined"], "| pcb_4f_miss_u16_lt50=", hv["pcb_4f_cc_10_miss_u16_lt50"], "/", hv["pcb_4f_cc_10_r67_misses"], "hyp_part2=", hv["hyp_part2_ge28_of_56_s1_u16_miss"])
    print("  rare R67 loss stages:", hv["rare_class_loss_breakdown_r67"])
    print("  rare R64 loss stages:", hv["rare_class_loss_breakdown_r64"])
    print("  R63 extra FPs by class:", r63_fp_forensics["extra_fps_by_class"])
    print("  Counterfactuals:", counterfactuals)


if __name__ == "__main__":
    main()
