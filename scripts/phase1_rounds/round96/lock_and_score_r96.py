"""Round 96 Step 4a: Pre-GT Lock & Dual-Scorer Evaluation of Qwen2-VL-2B Multi-Scale Hard-Mined Stage-2
(Crop7-v7) & Ensembles across full DSLR_DEV_6FAM (583 GT, 4,612 Rot4 views) and 5-fresh (472 GT):
- Arms (conf_thresh=0.0):
  1) qwen2_r96_t768_v7_rot4
  2) qwen2_r96_sub448_v7_rot4
  3) qwen2_r96_union_v7_rot4
  4) qwen2_r96_union_v6v7_8v   (0.5*v6 + 0.5*v7 probability blend per proposal across T768 & Sub448, then Union + NMS)
  5) qwen2_r96_union_v4v6v7_12v ((v4+v6+v7)/3 probability blend per proposal, then Union + NMS)
- Threshold sweep (0.0, 0.50, 0.70) for union_v7_rot4 and union_v6v7_8v.
- Exact FP cause decomposition (pure_bg_<0.10, low_iou_0.10_0.50, wrong_cls_>=0.50, dup_same_cls_>=0.50),
  COCO AP, 10-bin ECE, weak-class TP, and 10k paired family bootstrap vs R95 union_v6 and R85 t768_v4.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
R95_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS, R95_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _paired_family_stats  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R81_Q2_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")
R91_V6_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_v6_rot4_calls.jsonl")

R93_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw")
R93_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\inputs\r93_q2_s20_sub448_s2_rot4_inputs_only.json")
R94_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213\raw")
R94_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213\inputs\r94_q2_3boards_sub448_s2_rot4_inputs_only.json")
R95_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213\raw")
R95_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213\inputs\r95_q2_2boards_sub448_s2_rot4_inputs_only.json")

R96_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213")
R96_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213")
RAW_DIR = R96_CACHE / "raw"

FRESH_5 = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6 = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fp_breakdown(by_sid: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    fp_c: Counter = Counter()
    for sid in ALL_6:
        gts = [{"label": b["label"], "bbox": b["bbox_xyxy"]} for b in gt_map[sid]["boxes"]]
        preds = by_sid[sid]["predictions"]
        pairs = []
        for pi, p in enumerate(preds):
            for gi, g in enumerate(gts):
                if p["label"] == g["label"]:
                    iou = cleanroom_box_iou(p["bbox"], g["bbox"])
                    if iou >= 0.50:
                        pairs.append((iou, pi, gi))
        pairs.sort(reverse=True)
        used_p, used_g = set(), set()
        for _, pi, gi in pairs:
            if pi not in used_p and gi not in used_g:
                used_p.add(pi)
                used_g.add(gi)
        for pi, p in enumerate(preds):
            if pi in used_p:
                continue
            best_any = max((cleanroom_box_iou(p["bbox"], g["bbox"]) for g in gts), default=0.0)
            best_same = max((cleanroom_box_iou(p["bbox"], g["bbox"]) for g in gts if g["label"] == p["label"]), default=0.0)
            if best_any < 0.10:
                fp_c["pure_bg_lt01"] += 1
            elif best_any < 0.50:
                fp_c["low_iou_01_to_05"] += 1
            elif best_same >= 0.50:
                fp_c["dup_same_cls_ge05"] += 1
            else:
                fp_c["wrong_cls_ge05"] += 1
    return {k: int(fp_c.get(k, 0)) for k in ("pure_bg_lt01", "low_iou_01_to_05", "wrong_cls_ge05", "dup_same_cls_ge05")}


def _side_counts_for_boot(rmap: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], arm_tag: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for sid in ALL_6:
        m = _dual_score(rmap, gt_map, (sid,), f"boot_{arm_tag}/{sid}")["micro_iou50"]
        out[sid] = {"tp": int(m["tp"]), "fp": int(m["fp"]), "fn": int(m["fn"])}
    return out


def _weak_str(sc: Dict[str, Any]) -> str:
    pc = sc["per_class"]
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    R96_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R96_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    mine_p = RAW_DIR / "r96_q2_sub448_mine_calls.jsonl"
    t768_v7_p = RAW_DIR / "r96_q2_t768_v7_rot4_calls.jsonl"
    sub448_v7_p = RAW_DIR / "r96_q2_sub448_v7_rot4_calls.jsonl"
    mine_rows = _read_jsonl(mine_p)
    t768_v7_rows = _read_jsonl(t768_v7_p)
    sub448_v7_rows = _read_jsonl(sub448_v7_p)
    assert len(t768_v7_rows) == 2200 and len(sub448_v7_rows) == 2412

    t768_props = [p for p in json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"] if p["side_id"] in ALL_6]
    sub_props = (
        json.loads(R93_IN.read_text(encoding="utf-8"))["proposals"]
        + json.loads(R94_IN.read_text(encoding="utf-8"))["proposals"]
        + json.loads(R95_IN.read_text(encoding="utf-8"))["proposals"]
    )
    assert len(t768_props) == 550 and len(sub_props) == 603

    t768_cids = [p["crop_id"] for p in t768_props]
    sub_cids = [p["crop_id"] for p in sub_props]

    t768_v4_agg = _aggregate_rot4([r for r in _read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS) if r["side_id"] in ALL_6])
    t768_v6_agg = _aggregate_rot4([r for r in _read_jsonl(R91_V6_CALLS) if r["side_id"] in ALL_6])
    t768_v7_agg = _aggregate_rot4(t768_v7_rows)
    t768_v6v7_agg = _blend_rot4([(t768_v6_agg, 0.5), (t768_v7_agg, 0.5)], t768_cids)
    t768_v467_agg = _blend_rot4([(t768_v4_agg, 1.0), (t768_v6_agg, 1.0), (t768_v7_agg, 1.0)], t768_cids)

    sub_v4_agg = _aggregate_rot4(
        _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v4_rot4_calls.jsonl")
        + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v4_rot4_calls.jsonl")
        + _read_jsonl(R95_RAW / "r95_q2_2boards_s2_v4_rot4_calls.jsonl")
    )
    sub_v6_agg = _aggregate_rot4(
        _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v6_rot4_calls.jsonl")
        + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v6_rot4_calls.jsonl")
        + _read_jsonl(R95_RAW / "r95_q2_2boards_s2_v6_rot4_calls.jsonl")
    )
    sub_v7_agg = _aggregate_rot4(sub448_v7_rows)
    sub_v6v7_agg = _blend_rot4([(sub_v6_agg, 0.5), (sub_v7_agg, 0.5)], sub_cids)
    sub_v467_agg = _blend_rot4([(sub_v4_agg, 1.0), (sub_v6_agg, 1.0), (sub_v7_agg, 1.0)], sub_cids)

    def _build_subset(arm_id: str, props: List[Dict[str, Any]], cmap: Dict[str, Dict[str, Any]], min_conf: float = 0.0) -> Dict[str, Dict[str, Any]]:
        built: Dict[str, Dict[str, Any]] = {}
        for sid in ALL_6:
            sp = [p for p in props if p["side_id"] == sid]
            kept, dbg, dconf, relab = [], 0, 0, 0
            for p in sp:
                c = cmap[p["crop_id"]]
                lbl = c["pred_label"]
                if lbl not in CANONICAL_SIX:
                    dbg += 1
                    continue
                sc_v = float(c.get("p_pred_7", 1.0))
                if sc_v < min_conf:
                    dconf += 1
                    continue
                if lbl != p["orig_label"]:
                    relab += 1
                kept.append({"label": lbl, "bbox": p["bbox"], "score": sc_v, "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
            nms = same_class_nms(kept, iou_thresh=0.50)
            built[sid] = {
                "arm": arm_id, "sample_id": sid, "board_id": sid.split("_")[0],
                "input_proposals": len(sp), "dropped_background": dbg, "dropped_conf": dconf, "parse_fail": 0, "relabeled": relab,
                "post_nms_count": len(nms), "predictions": nms,
            }
        return built

    def _build_union(arm_id: str, tmap: Dict[str, Dict[str, Any]], smap: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for sid in ALL_6:
            uv = same_class_nms(tmap[sid]["predictions"] + smap[sid]["predictions"], iou_thresh=0.50)
            uin = tmap[sid]["input_proposals"] + smap[sid]["input_proposals"]
            out[sid] = {
                "arm": arm_id, "sample_id": sid, "board_id": sid.split("_")[0],
                "input_proposals": uin, "dropped_background": max(0, uin - len(uv)), "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
                "post_nms_count": len(uv), "predictions": uv,
            }
        return out

    t768_v4_m = _build_subset("ref_t768_v4", t768_props, t768_v4_agg)
    t768_v6_m = _build_subset("ref_t768_v6", t768_props, t768_v6_agg)
    sub_v6_m = _build_subset("ref_sub_v6", sub_props, sub_v6_agg)
    ref_union_v6 = _build_union("ref_union_v6", t768_v6_m, sub_v6_m)

    t768_v7_m = _build_subset("qwen2_r96_t768_v7_rot4", t768_props, t768_v7_agg)
    sub_v7_m = _build_subset("qwen2_r96_sub448_v7_rot4", sub_props, sub_v7_agg)
    union_v7_m = _build_union("qwen2_r96_union_v7_rot4", t768_v7_m, sub_v7_m)

    t768_v6v7_m = _build_subset("t768_v6v7", t768_props, t768_v6v7_agg)
    sub_v6v7_m = _build_subset("sub_v6v7", sub_props, sub_v6v7_agg)
    union_v6v7_m = _build_union("qwen2_r96_union_v6v7_8v", t768_v6v7_m, sub_v6v7_m)

    t768_v467_m = _build_subset("t768_v467", t768_props, t768_v467_agg)
    sub_v467_m = _build_subset("sub_v467", sub_props, sub_v467_agg)
    union_v467_m = _build_union("qwen2_r96_union_v4v6v7_12v", t768_v467_m, sub_v467_m)

    sweep_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for thr in (0.50, 0.70):
        tv7 = _build_subset(f"t768_v7_c{int(thr*100)}", t768_props, t768_v7_agg, min_conf=thr)
        sv7 = _build_subset(f"sub_v7_c{int(thr*100)}", sub_props, sub_v7_agg, min_conf=thr)
        sweep_arms[f"union_v7_conf{int(thr*100)}"] = _build_union(f"union_v7_conf{int(thr*100)}", tv7, sv7)
        t8 = _build_subset(f"t768_v6v7_c{int(thr*100)}", t768_props, t768_v6v7_agg, min_conf=thr)
        s8 = _build_subset(f"sub_v6v7_c{int(thr*100)}", sub_props, sub_v6v7_agg, min_conf=thr)
        sweep_arms[f"union_v6v7_conf{int(thr*100)}"] = _build_union(f"union_v6v7_conf{int(thr*100)}", t8, s8)

    arms_recs: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen2_r96_t768_v7_rot4": t768_v7_m,
        "qwen2_r96_sub448_v7_rot4": sub_v7_m,
        "qwen2_r96_union_v7_rot4": union_v7_m,
        "qwen2_r96_union_v6v7_8v": union_v6v7_m,
        "qwen2_r96_union_v4v6v7_12v": union_v467_m,
    }
    lock_files: Dict[str, Path] = {
        "r96_q2_sub448_mine_calls.jsonl": mine_p,
        "r96_q2_t768_v7_rot4_calls.jsonl": t768_v7_p,
        "r96_q2_sub448_v7_rot4_calls.jsonl": sub448_v7_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, by_sid in {**arms_recs, **sweep_arms}.items():
        rows = [by_sid[sid] for sid in ALL_6]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        if aid in arms_recs:
            all_pred_rows.extend(rows)

    all_new_calls = mine_rows + t768_v7_rows + sub448_v7_rows
    calls_out = R96_ARTIFACTS / "calls.jsonl"
    preds_out = R96_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r96_pre_gt_lock_v1",
        "round": "phase1_round96",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R96_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open GT strictly AFTER lock verification ==============
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        if b["side_id"] in ALL_6:
            assert_not_sealed_board(b["board_id"])
            gt_map[b["side_id"]] = {
                "width": b["image_w"], "height": b["image_h"],
                "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
                "ignore": [],
            }

    results_rows: List[Dict[str, Any]] = []
    arm_reports: Dict[str, Dict[str, Any]] = {}
    ece_6: Dict[str, float] = {}
    fp_6: Dict[str, Dict[str, int]] = {}
    for aid, by_sid in arms_recs.items():
        arm_reports[aid] = {}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(by_sid, gt_map, sides, f"{aid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(by_sid, gt_map, sides, score_key="score")
            arm_reports[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round96", "track": "qwen2_crop7v7_multiscale", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        ece_6[aid] = evaluate_ece_10bin(by_sid, gt_map, ALL_6)["ece_10bin"]
        fp_6[aid] = _fp_breakdown(by_sid, gt_map)

    ref_reports: Dict[str, Any] = {}
    ref_ece_6: Dict[str, float] = {}
    ref_fp_6: Dict[str, Dict[str, int]] = {}
    for rid, rmap in (("r85_t768_v4_rot4", t768_v4_m), ("r91_t768_v6_rot4", t768_v6_m), ("r95_union_v6_rot4", ref_union_v6)):
        ref_reports[rid] = {}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(rmap, gt_map, sides, f"{rid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(rmap, gt_map, sides, score_key="score")
            ref_reports[rid][sp_n] = sc
        ref_ece_6[rid] = evaluate_ece_10bin(rmap, gt_map, ALL_6)["ece_10bin"]
        ref_fp_6[rid] = _fp_breakdown(rmap, gt_map)

    sweep_reports: Dict[str, Any] = {
        "union_v7_conf0": {"DSLR_DEV_6FAM_583gt": arm_reports["qwen2_r96_union_v7_rot4"]["DSLR_DEV_6FAM_583gt"], "5fresh_472gt": arm_reports["qwen2_r96_union_v7_rot4"]["5fresh_472gt"]},
        "union_v6v7_conf0": {"DSLR_DEV_6FAM_583gt": arm_reports["qwen2_r96_union_v6v7_8v"]["DSLR_DEV_6FAM_583gt"], "5fresh_472gt": arm_reports["qwen2_r96_union_v6v7_8v"]["5fresh_472gt"]},
    }
    for skid, smap in sweep_arms.items():
        sweep_reports[skid] = {
            "DSLR_DEV_6FAM_583gt": _dual_score(smap, gt_map, ALL_6, f"{skid}/6fam"),
            "5fresh_472gt": _dual_score(smap, gt_map, FRESH_5, f"{skid}/5fresh"),
        }
        m6 = sweep_reports[skid]["DSLR_DEV_6FAM_583gt"]
        results_rows.append({"round": "phase1_round96", "track": "qwen2_v7_threshold_sweep", "split": "DSLR_DEV_6FAM_583gt", "arm": skid, "gt_total": m6["gt_total"], **m6["micro_iou50"], "macro_f1_6cls": m6["macro_f1"], "dual_match_exact": True})

    boot_counts = {
        "r85_t768_v4_rot4": _side_counts_for_boot(t768_v4_m, gt_map, "r85"),
        "r95_union_v6_rot4": _side_counts_for_boot(ref_union_v6, gt_map, "r95_u6"),
        "qwen2_r96_t768_v7_rot4": _side_counts_for_boot(t768_v7_m, gt_map, "t768_v7"),
        "qwen2_r96_union_v7_rot4": _side_counts_for_boot(union_v7_m, gt_map, "union_v7"),
        "qwen2_r96_union_v6v7_8v": _side_counts_for_boot(union_v6v7_m, gt_map, "union_v6v7"),
        "qwen2_r96_union_v4v6v7_12v": _side_counts_for_boot(union_v467_m, gt_map, "union_v467"),
    }
    paired_stats = {
        "union_v7_vs_r95_union_v6": _paired_family_stats(boot_counts["qwen2_r96_union_v7_rot4"], boot_counts["r95_union_v6_rot4"], seed=96),
        "union_v7_vs_r85_t768_v4": _paired_family_stats(boot_counts["qwen2_r96_union_v7_rot4"], boot_counts["r85_t768_v4_rot4"], seed=96),
        "union_v6v7_vs_r95_union_v6": _paired_family_stats(boot_counts["qwen2_r96_union_v6v7_8v"], boot_counts["r95_union_v6_rot4"], seed=96),
        "union_v6v7_vs_r85_t768_v4": _paired_family_stats(boot_counts["qwen2_r96_union_v6v7_8v"], boot_counts["r85_t768_v4_rot4"], seed=96),
        "union_v4v6v7_vs_r95_union_v6": _paired_family_stats(boot_counts["qwen2_r96_union_v4v6v7_12v"], boot_counts["r95_union_v6_rot4"], seed=96),
        "union_v4v6v7_vs_r85_t768_v4": _paired_family_stats(boot_counts["qwen2_r96_union_v4v6v7_12v"], boot_counts["r85_t768_v4_rot4"], seed=96),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps", m.get("tiles"))), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r96_q2_sub448_mine_meta.json", "qwen2_mine_sub448_115tiles"),
        _mcost(RAW_DIR / "r96_q2_crop7v7_train_meta.json", "qwen2_train_crop7v7_1680_140steps"),
        _mcost(RAW_DIR / "r96_q2_t768_v7_meta.json", "qwen2_infer_t768_v7_2200views"),
        _mcost(RAW_DIR / "r96_q2_sub448_v7_meta.json", "qwen2_infer_sub448_v7_2412views"),
    ]
    _write_csv(R96_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R96_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r96_score_report_v1",
        "round": "phase1_round96",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "ece_6family": ece_6,
        "fp_breakdown_6family": fp_6,
        "refs_matched": ref_reports,
        "refs_ece_6family": ref_ece_6,
        "refs_fp_breakdown_6family": ref_fp_6,
        "threshold_sweep": sweep_reports,
        "paired_family_bootstrap": paired_stats,
        "costs": costs_rows,
    }
    (R96_ARTIFACTS / "phase1_round96_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 96 — `Qwen2-VL-2B` Multi-Scale Hard-Mined `Crop7-v7` & Full 6-Family Union (`583 GT` / `5-fresh 472 GT`)",
        "",
        "| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure_bg/low_iou/wrong_cls` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for lbl, rdict, ev, fpv in [
        ("R85 Native T768 + v4 (ref)", ref_reports["r85_t768_v4_rot4"], ref_ece_6["r85_t768_v4_rot4"], ref_fp_6["r85_t768_v4_rot4"]),
        ("R95 Union + v6 Rot4 (ref)", ref_reports["r95_union_v6_rot4"], ref_ece_6["r95_union_v6_rot4"], ref_fp_6["r95_union_v6_rot4"]),
    ] + [(aid, arm_reports[aid], ece_6[aid], fp_6[aid]) for aid in arms_recs]:
        d6 = rdict["DSLR_DEV_6FAM_583gt"]
        d5 = rdict["5fresh_472gt"]
        lines.append(
            f"| `{lbl}` | **{d6['micro_iou50']['f1']:.4f}** ({d6['micro_iou50']['tp']}/{d6['micro_iou50']['fp']}) | "
            f"**{d5['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
            f"{d6['coco_ap']['micro_AP50']:.4f} | {d6['coco_ap']['macro_mAP50_95']:.4f} | {ev:.4f} | "
            f"{fpv['pure_bg_lt01']}/{fpv['low_iou_01_to_05']}/{fpv['wrong_cls_ge05']} | `{_weak_str(d6)}` |"
        )
    lines.extend(["", "## Per-Family Micro-F1 (`ALL_6`)", ""])
    for sid in ALL_6:
        r95f = ref_reports["r95_union_v6_rot4"][sid]["micro_iou50"]["f1"]
        u7f = arm_reports["qwen2_r96_union_v7_rot4"][sid]["micro_iou50"]["f1"]
        u8f = arm_reports["qwen2_r96_union_v6v7_8v"][sid]["micro_iou50"]["f1"]
        lines.append(f"- **`{sid}`**: R95_U6=`{r95f:.4f}` -> Union_v7=`{u7f:.4f}` (`{u7f-r95f:+.4f}`), Union_v6v7_8v=`{u8f:.4f}` (`{u8f-r95f:+.4f}`)")
    lines.extend(["", "## Threshold Sweep (`DSLR_DEV_6FAM_583gt`)", ""])
    for k, v in sweep_reports.items():
        d = v["DSLR_DEV_6FAM_583gt"]
        m = d["micro_iou50"]
        lines.append(f"- `{k}`: TP={m['tp']}/583, FP={m['fp']}, P={m['precision']:.4f}, R={m['recall']:.4f}, Micro-F1=`{m['f1']:.4f}`, Macro-F1=`{d['macro_f1']:.4f}`")
    lines.extend(["", "## Paired Family Bootstrap (`N=6`, 10,000 resamples)", ""])
    for pk, pv in paired_stats.items():
        lines.append(f"- `{pk}`: ΔMicro-F1=`{pv['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{pv['win_tie_loss']}`, 95% CI=`{pv['bootstrap_10000_ci95']}`, excludes_zero=`{pv['bootstrap_excludes_zero']}`")
    (R96_ARTIFACTS / "phase1_round96_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_u7 = arm_reports["qwen2_r96_union_v7_rot4"]["DSLR_DEV_6FAM_583gt"]
    b_8v = arm_reports["qwen2_r96_union_v6v7_8v"]["DSLR_DEV_6FAM_583gt"]
    b_12v = arm_reports["qwen2_r96_union_v4v6v7_12v"]["DSLR_DEV_6FAM_583gt"]
    (R96_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **6fam_union_v7_rot4**: Micro-F1={b_u7['micro_iou50']['f1']:.4f}, Macro-F1={b_u7['macro_f1']:.4f}, ECE={ece_6['qwen2_r96_union_v7_rot4']:.4f}",
            f"- **6fam_union_v6v7_8v**: Micro-F1={b_8v['micro_iou50']['f1']:.4f}, Macro-F1={b_8v['macro_f1']:.4f}, ECE={ece_6['qwen2_r96_union_v6v7_8v']:.4f}",
            f"- **6fam_union_v4v6v7_12v**: Micro-F1={b_12v['micro_iou50']['f1']:.4f}, Macro-F1={b_12v['macro_f1']:.4f}, ECE={ece_6['qwen2_r96_union_v4v6v7_12v']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R96_6FAM u_v7={b_u7['micro_iou50']['f1']:.4f} u_v6v7={b_8v['micro_iou50']['f1']:.4f} u_v467={b_12v['micro_iou50']['f1']:.4f}")
    print("LOCK_AND_SCORE_R96_OK")


if __name__ == "__main__":
    main()
