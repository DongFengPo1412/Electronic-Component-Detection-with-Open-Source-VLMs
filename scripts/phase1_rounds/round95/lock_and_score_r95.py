"""Round 95 Step 3a: Pre-GT Lock & Dual-Scorer Evaluation across full DSLR_DEV_6FAM (6 families, 583 GT)
and 5-fresh (472 GT), merging R95 (s1_front, s30_front) + R94 (s2/s3/s4_front) + R93 (s20_front):
- Arms (conf_thresh=0.0):
  1) qwen2_r95_sub448_s1
  2) qwen2_r95_sub448_v4_rot4
  3) qwen2_r95_sub448_v6_rot4
  4) qwen2_r95_union_v4_rot4 (T768 + Sub448 Pyramid -> Crop7-v4 Rot4)
  5) qwen2_r95_union_v6_rot4 (T768 + Sub448 Pyramid -> Crop7-v6 Rot4)
- Threshold sweep (0.0, 0.50, 0.70) for union_v4_rot4 and union_v6_rot4 (dual-scored).
- 10,000 paired family bootstrap (N=6), LOO deltas, size-bucket Stage-1 geometry recall + Oracle F1 ceiling,
  weak-class TP (ind/dio/tra), COCO AP, and 10-bin ECE vs matched R85 T768+v4_rot4 and R91 T768+v6_rot4.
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
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
R89_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS, R89_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _dual_score  # noqa: E402
from lock_and_score_r87 import _paired_family_stats  # noqa: E402
from lock_and_score_r89 import _q2_s20_size_geom  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R81_Q2_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")
R91_V6_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_v6_rot4_calls.jsonl")

R93_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw")
R93_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\inputs\r93_q2_s20_sub448_s2_rot4_inputs_only.json")
R93_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213\predictions.jsonl")

R94_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213\raw")
R94_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213\inputs\r94_q2_3boards_sub448_s2_rot4_inputs_only.json")

R95_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213")
R95_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213")
RAW_DIR = R95_CACHE / "raw"
INPUTS_DIR = R95_CACHE / "inputs"

SIDES_2 = ("s1_front", "s30_front")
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


def _union_side_props(t768_props: List[Dict[str, Any]], sub_props: List[Dict[str, Any]], iou_dedup: float = 0.70) -> List[Dict[str, Any]]:
    out = [{"label": p.get("orig_label", "resistor"), "bbox": p["bbox"], "score": 1.0, "source": "t768"} for p in t768_props]
    for sp in sub_props:
        if any(cleanroom_box_iou(sp["bbox"], tp["bbox"]) >= iou_dedup for tp in out):
            continue
        out.append({"label": sp.get("orig_label", "resistor"), "bbox": sp["bbox"], "score": 1.0, "source": "sub448"})
    return out


def _pooled_size_diag(props_by_side: Dict[str, List[Dict[str, Any]]], preds_by_side: Dict[str, List[Dict[str, Any]]], gt_map: Dict[str, Dict[str, Any]], sides: tuple[str, ...]) -> Dict[str, Any]:
    buckets = [("<64px", 0.0, 64.0), ("64_128px", 64.0, 128.0), ("128_256px", 128.0, 256.0), (">=256px", 256.0, 1e9)]
    bstats = {k: {"gt": 0, "stage1_geom_tp": 0} for k, _, _ in buckets}
    tot_props = tot_gt = tot_geom = 0
    for sid in sides:
        d = _q2_s20_size_geom(props_by_side[sid], preds_by_side[sid], gt_map[sid]["boxes"])
        tot_props += d["proposals"]
        tot_gt += len(gt_map[sid]["boxes"])
        tot_geom += d["stage1_geom_tp"]
        for bk, st in d["size_buckets"].items():
            bstats[bk]["gt"] += st["gt"]
            bstats[bk]["stage1_geom_tp"] += st["stage1_geom_tp"]
    for bk, st in bstats.items():
        st["geom_recall"] = round(st["stage1_geom_tp"] / st["gt"], 4) if st["gt"] > 0 else 0.0
    miss = tot_gt - tot_geom
    return {
        "proposals": tot_props, "gt_total": tot_gt, "stage1_geom_tp": tot_geom,
        "stage1_geom_recall": round(tot_geom / tot_gt, 4) if tot_gt > 0 else 0.0,
        "oracle_s2_f1_ceiling": round(2 * tot_geom / (2 * tot_geom + miss), 6) if (2 * tot_geom + miss) > 0 else 0.0,
        "size_buckets": bstats,
    }


def _side_counts_for_boot(rmap: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], arm_tag: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for sid in ALL_6:
        sc = _dual_score(rmap, gt_map, (sid,), f"boot_{arm_tag}/{sid}")
        m = sc["micro_iou50"]
        out[sid] = {"tp": int(m["tp"]), "fp": int(m["fp"]), "fn": int(m["fn"])}
    return out


def _weak_str(sc: Dict[str, Any]) -> str:
    pc = sc["per_class"]
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    R95_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R95_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw outputs and Pre-GT Lock ==============
    s1_raw_p = RAW_DIR / "r95_q2_2boards_sub448_s1_calls.jsonl"
    v4_raw_p = RAW_DIR / "r95_q2_2boards_s2_v4_rot4_calls.jsonl"
    v6_raw_p = RAW_DIR / "r95_q2_2boards_s2_v6_rot4_calls.jsonl"
    s1_rows = _read_jsonl(s1_raw_p)
    v4_rows = _read_jsonl(v4_raw_p)
    v6_rows = _read_jsonl(v6_raw_p)
    assert len(s1_rows) == 884

    recon_2 = json.loads((RAW_DIR / "r95_q2_2boards_sub448_proposals.json").read_text(encoding="utf-8"))
    s2_in_2 = json.loads((INPUTS_DIR / "r95_q2_2boards_sub448_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_in_2.get("gt_included") is False
    sub_props_2 = s2_in_2["proposals"]

    # R94 (s2/s3/s4) & R93 (s20)
    recon_3 = json.loads((R94_RAW / "r94_q2_3boards_sub448_proposals.json").read_text(encoding="utf-8"))
    r94_in = json.loads(R94_IN.read_text(encoding="utf-8"))
    assert r94_in.get("gt_included") is False
    sub_props_3 = r94_in["proposals"]

    r93_in = json.loads(R93_IN.read_text(encoding="utf-8"))
    assert r93_in.get("gt_included") is False
    sub_props_s20 = r93_in["proposals"]
    r93_pred_by_arm = {r["arm"]: r for r in _read_jsonl(R93_PREDS)}

    sub_props_6 = sub_props_2 + sub_props_3 + sub_props_s20
    agg_sub_v4_6 = _aggregate_rot4(v4_rows + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v4_rot4_calls.jsonl") + _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v4_rot4_calls.jsonl"))
    agg_sub_v6_6 = _aggregate_rot4(v6_rows + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v6_rot4_calls.jsonl") + _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v6_rot4_calls.jsonl"))

    t768_all_props = [p for p in json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"] if p["side_id"] in ALL_6]
    t768_v4_agg = _aggregate_rot4([r for r in _read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS) if r["side_id"] in ALL_6])
    t768_v6_agg = _aggregate_rot4([r for r in _read_jsonl(R91_V6_CALLS) if r["side_id"] in ALL_6])

    def _build_subset(arm_id: str, props: List[Dict[str, Any]], cmap: Dict[str, Dict[str, Any]], sides: tuple[str, ...], min_conf: float = 0.0) -> Dict[str, Dict[str, Any]]:
        sub_p = [p for p in props if p["side_id"] in sides]
        built: Dict[str, Dict[str, Any]] = {}
        for sid in sides:
            sp = [p for p in sub_p if p["side_id"] == sid]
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

    sub_props_by_side_6: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in ALL_6}
    for p in sub_props_6:
        sub_props_by_side_6[p["side_id"]].append(p)

    s1_recs_6: Dict[str, Dict[str, Any]] = {}
    for sid in SIDES_2:
        boxes = [{"label": p["label"], "bbox": p["bbox"], "score": float(p.get("score", 1.0))} for p in recon_2[sid]["post_nms_boxes"]]
        s1_recs_6[sid] = {"arm": "qwen2_r95_sub448_s1", "sample_id": sid, "board_id": sid.split("_")[0], "input_proposals": len(boxes), "dropped_background": 0, "dropped_conf": 0, "parse_fail": 0, "relabeled": 0, "post_nms_count": len(boxes), "predictions": boxes}
    for sid in ("s2_front", "s3_front", "s4_front"):
        boxes = [{"label": p["label"], "bbox": p["bbox"], "score": float(p.get("score", 1.0))} for p in recon_3[sid]["post_nms_boxes"]]
        s1_recs_6[sid] = {"arm": "qwen2_r95_sub448_s1", "sample_id": sid, "board_id": sid.split("_")[0], "input_proposals": len(boxes), "dropped_background": 0, "dropped_conf": 0, "parse_fail": 0, "relabeled": 0, "post_nms_count": len(boxes), "predictions": boxes}
    s1_recs_6["s20_front"] = dict(r93_pred_by_arm["qwen2_r93_s20_sub448_s1"], arm="qwen2_r95_sub448_s1")

    sub_v4_6 = _build_subset("qwen2_r95_sub448_v4_rot4", sub_props_6, agg_sub_v4_6, ALL_6, min_conf=0.0)
    sub_v6_6 = _build_subset("qwen2_r95_sub448_v6_rot4", sub_props_6, agg_sub_v6_6, ALL_6, min_conf=0.0)
    t768_v4_6 = _build_subset("ref_t768_v4_rot4", t768_all_props, t768_v4_agg, ALL_6, min_conf=0.0)
    t768_v6_6 = _build_subset("ref_t768_v6_rot4", t768_all_props, t768_v6_agg, ALL_6, min_conf=0.0)

    t768_props_by_side_6 = {sid: [p for p in t768_all_props if p["side_id"] == sid] for sid in ALL_6}
    union_props_by_side_6 = {sid: _union_side_props(t768_props_by_side_6[sid], sub_props_by_side_6[sid], iou_dedup=0.70) for sid in ALL_6}

    def _build_union(arm_id: str, t768_map: Dict[str, Dict[str, Any]], sub_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for sid in ALL_6:
            uv = same_class_nms(t768_map[sid]["predictions"] + sub_map[sid]["predictions"], iou_thresh=0.50)
            uin = len(union_props_by_side_6[sid])
            out[sid] = {
                "arm": arm_id, "sample_id": sid, "board_id": sid.split("_")[0],
                "input_proposals": uin, "dropped_background": max(0, uin - len(uv)), "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
                "post_nms_count": len(uv), "predictions": uv,
            }
        return out

    union_v4_6 = _build_union("qwen2_r95_union_v4_rot4", t768_v4_6, sub_v4_6)
    union_v6_6 = _build_union("qwen2_r95_union_v6_rot4", t768_v6_6, sub_v6_6)

    # Pre-built threshold sweep arm maps (locked prior to GT read)
    sweep_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for thr in (0.50, 0.70):
        t_v4 = _build_subset(f"t768_v4_c{int(thr*100)}", t768_all_props, t768_v4_agg, ALL_6, min_conf=thr)
        s_v4 = _build_subset(f"sub_v4_c{int(thr*100)}", sub_props_6, agg_sub_v4_6, ALL_6, min_conf=thr)
        sweep_arms[f"union_v4_conf{int(thr*100)}"] = _build_union(f"union_v4_conf{int(thr*100)}", t_v4, s_v4)
        t_v6 = _build_subset(f"t768_v6_c{int(thr*100)}", t768_all_props, t768_v6_agg, ALL_6, min_conf=thr)
        s_v6 = _build_subset(f"sub_v6_c{int(thr*100)}", sub_props_6, agg_sub_v6_6, ALL_6, min_conf=thr)
        sweep_arms[f"union_v6_conf{int(thr*100)}"] = _build_union(f"union_v6_conf{int(thr*100)}", t_v6, s_v6)

    arms_recs: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen2_r95_sub448_s1": s1_recs_6,
        "qwen2_r95_sub448_v4_rot4": sub_v4_6,
        "qwen2_r95_sub448_v6_rot4": sub_v6_6,
        "qwen2_r95_union_v4_rot4": union_v4_6,
        "qwen2_r95_union_v6_rot4": union_v6_6,
    }
    lock_files: Dict[str, Path] = {
        "r95_q2_2boards_sub448_s1_calls.jsonl": s1_raw_p,
        "r95_q2_2boards_s2_v4_rot4_calls.jsonl": v4_raw_p,
        "r95_q2_2boards_s2_v6_rot4_calls.jsonl": v6_raw_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, by_sid in {**arms_recs, **sweep_arms}.items():
        rows = [by_sid[sid] for sid in ALL_6]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        if aid in arms_recs:
            all_pred_rows.extend(rows)

    all_new_calls = s1_rows + v4_rows + v6_rows
    calls_out = R95_ARTIFACTS / "calls.jsonl"
    preds_out = R95_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r95_pre_gt_lock_v1",
        "round": "phase1_round95",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R95_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
    for aid, by_sid in arms_recs.items():
        arm_reports[aid] = {}
        props_map = union_props_by_side_6 if "union" in aid else sub_props_by_side_6
        preds_map = {sid: by_sid[sid]["predictions"] for sid in ALL_6}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(by_sid, gt_map, sides, f"{aid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(by_sid, gt_map, sides, score_key="score")
                sc["size_diag"] = _pooled_size_diag(props_map, preds_map, gt_map, sides)
            arm_reports[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round95", "track": "qwen2_full6fam_upgrade", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        ece_6[aid] = evaluate_ece_10bin(by_sid, gt_map, ALL_6)["ece_10bin"]

    ref_reports: Dict[str, Any] = {}
    ref_ece_6: Dict[str, float] = {}
    for rid, rmap in (("r85_t768_v4_rot4", t768_v4_6), ("r91_t768_v6_rot4", t768_v6_6)):
        ref_reports[rid] = {}
        preds_map = {sid: rmap[sid]["predictions"] for sid in ALL_6}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(rmap, gt_map, sides, f"{rid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(rmap, gt_map, sides, score_key="score")
                sc["size_diag"] = _pooled_size_diag(t768_props_by_side_6, preds_map, gt_map, sides)
            ref_reports[rid][sp_n] = sc
        ref_ece_6[rid] = evaluate_ece_10bin(rmap, gt_map, ALL_6)["ece_10bin"]

    # Threshold sweep (dual-scored)
    sweep_reports: Dict[str, Any] = {
        "union_v4_conf0": {"DSLR_DEV_6FAM_583gt": arm_reports["qwen2_r95_union_v4_rot4"]["DSLR_DEV_6FAM_583gt"], "5fresh_472gt": arm_reports["qwen2_r95_union_v4_rot4"]["5fresh_472gt"]},
        "union_v6_conf0": {"DSLR_DEV_6FAM_583gt": arm_reports["qwen2_r95_union_v6_rot4"]["DSLR_DEV_6FAM_583gt"], "5fresh_472gt": arm_reports["qwen2_r95_union_v6_rot4"]["5fresh_472gt"]},
    }
    for skid, smap in sweep_arms.items():
        sweep_reports[skid] = {
            "DSLR_DEV_6FAM_583gt": _dual_score(smap, gt_map, ALL_6, f"{skid}/6fam"),
            "5fresh_472gt": _dual_score(smap, gt_map, FRESH_5, f"{skid}/5fresh"),
        }
        m6 = sweep_reports[skid]["DSLR_DEV_6FAM_583gt"]
        results_rows.append({"round": "phase1_round95", "track": "qwen2_threshold_sweep", "split": "DSLR_DEV_6FAM_583gt", "arm": skid, "gt_total": m6["gt_total"], **m6["micro_iou50"], "macro_f1_6cls": m6["macro_f1"], "dual_match_exact": True})

    # 10k Paired Family Bootstrap (N=6)
    boot_counts = {
        "r85_t768_v4_rot4": _side_counts_for_boot(t768_v4_6, gt_map, "r85"),
        "r91_t768_v6_rot4": _side_counts_for_boot(t768_v6_6, gt_map, "r91"),
        "qwen2_r95_sub448_v6_rot4": _side_counts_for_boot(sub_v6_6, gt_map, "sub_v6"),
        "qwen2_r95_union_v4_rot4": _side_counts_for_boot(union_v4_6, gt_map, "union_v4"),
        "qwen2_r95_union_v6_rot4": _side_counts_for_boot(union_v6_6, gt_map, "union_v6"),
    }
    paired_stats = {
        "union_v4_vs_r85_t768_v4": _paired_family_stats(boot_counts["qwen2_r95_union_v4_rot4"], boot_counts["r85_t768_v4_rot4"], seed=95),
        "union_v6_vs_r85_t768_v4": _paired_family_stats(boot_counts["qwen2_r95_union_v6_rot4"], boot_counts["r85_t768_v4_rot4"], seed=95),
        "union_v6_vs_r91_t768_v6": _paired_family_stats(boot_counts["qwen2_r95_union_v6_rot4"], boot_counts["r91_t768_v6_rot4"], seed=95),
        "union_v6_vs_union_v4": _paired_family_stats(boot_counts["qwen2_r95_union_v6_rot4"], boot_counts["qwen2_r95_union_v4_rot4"], seed=95),
        "sub448_v6_vs_r91_t768_v6": _paired_family_stats(boot_counts["qwen2_r95_sub448_v6_rot4"], boot_counts["r91_t768_v6_rot4"], seed=95),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r95_q2_2boards_s1_meta.json", "qwen2_infer_s1_sub448_2boards_884tiles"),
        _mcost(RAW_DIR / "r95_q2_2boards_s2_v4_meta.json", "qwen2_infer_2boards_s2_v4_rot4"),
        _mcost(RAW_DIR / "r95_q2_2boards_s2_v6_meta.json", "qwen2_infer_2boards_s2_v6_rot4"),
    ]
    _write_csv(R95_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R95_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r95_score_report_v1",
        "round": "phase1_round95",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "ece_6family": ece_6,
        "refs_matched": ref_reports,
        "refs_ece_6family": ref_ece_6,
        "threshold_sweep": sweep_reports,
        "paired_family_bootstrap": paired_stats,
        "costs": costs_rows,
    }
    (R95_ARTIFACTS / "phase1_round95_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 95 — Full 6-Family `Qwen2-VL-2B` Sub-448 & Multi-Scale Pyramid Table C Upgrade (`583 GT` / `5-fresh 472 GT`)",
        "",
        "| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | 6-Fam Macro-F1 | AP50 | mAP50-95 | GeomTP/583 (`<64px`) | Oracle Ceiling | ECE | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for lbl, rdict, ev in [
        ("R85 Native T768 + v4 Rot4 (ref)", ref_reports["r85_t768_v4_rot4"], ref_ece_6["r85_t768_v4_rot4"]),
        ("R91 Native T768 + v6 Rot4 (ref)", ref_reports["r91_t768_v6_rot4"], ref_ece_6["r91_t768_v6_rot4"]),
    ] + [(aid, arm_reports[aid], ece_6[aid]) for aid in arms_recs]:
        d6 = rdict["DSLR_DEV_6FAM_583gt"]
        d5 = rdict["5fresh_472gt"]
        sd = d6["size_diag"]
        lines.append(
            f"| `{lbl}` | **{d6['micro_iou50']['f1']:.4f}** ({d6['micro_iou50']['tp']}/{d6['micro_iou50']['fp']}) | "
            f"**{d5['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
            f"{d6['coco_ap']['micro_AP50']:.4f} | {d6['coco_ap']['macro_mAP50_95']:.4f} | "
            f"{sd['stage1_geom_tp']}/583 ({sd['size_buckets']['<64px']['stage1_geom_tp']}/{sd['size_buckets']['<64px']['gt']}) | "
            f"{sd['oracle_s2_f1_ceiling']:.4f} | {ev:.4f} | `{_weak_str(d6)}` |"
        )
    lines.extend(["", "## Per-Family Micro-F1 (`ALL_6`)", ""])
    for sid in ALL_6:
        r85f = ref_reports["r85_t768_v4_rot4"][sid]["micro_iou50"]["f1"]
        u4f = arm_reports["qwen2_r95_union_v4_rot4"][sid]["micro_iou50"]["f1"]
        u6f = arm_reports["qwen2_r95_union_v6_rot4"][sid]["micro_iou50"]["f1"]
        lines.append(f"- **`{sid}`**: R85=`{r85f:.4f}` -> Union+v4=`{u4f:.4f}` (`{u4f-r85f:+.4f}`), Union+v6=`{u6f:.4f}` (`{u6f-r85f:+.4f}`)")
    lines.extend(["", "## Threshold Sweep (`DSLR_DEV_6FAM_583gt`)", ""])
    for k, v in sweep_reports.items():
        d = v["DSLR_DEV_6FAM_583gt"]
        m = d["micro_iou50"]
        lines.append(f"- `{k}`: TP={m['tp']}/583, FP={m['fp']}, P={m['precision']:.4f}, R={m['recall']:.4f}, Micro-F1=`{m['f1']:.4f}`, Macro-F1=`{d['macro_f1']:.4f}`")
    lines.extend(["", "## Paired Family Bootstrap (`N=6`, 10,000 resamples)", ""])
    for pk, pv in paired_stats.items():
        lines.append(f"- `{pk}`: ΔMicro-F1=`{pv['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{pv['win_tie_loss']}`, 95% CI=`{pv['bootstrap_10000_ci95']}`, excludes_zero=`{pv['bootstrap_excludes_zero']}`")
    (R95_ARTIFACTS / "phase1_round95_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_u4 = arm_reports["qwen2_r95_union_v4_rot4"]["DSLR_DEV_6FAM_583gt"]
    b_u6 = arm_reports["qwen2_r95_union_v6_rot4"]["DSLR_DEV_6FAM_583gt"]
    r_85 = ref_reports["r85_t768_v4_rot4"]["DSLR_DEV_6FAM_583gt"]
    (R95_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **6fam_r85_ref**: Micro-F1={r_85['micro_iou50']['f1']:.4f}, Macro-F1={r_85['macro_f1']:.4f}",
            f"- **6fam_union_v4_rot4**: Micro-F1={b_u4['micro_iou50']['f1']:.4f}, Macro-F1={b_u4['macro_f1']:.4f}, 5fresh={arm_reports['qwen2_r95_union_v4_rot4']['5fresh_472gt']['micro_iou50']['f1']:.4f}",
            f"- **6fam_union_v6_rot4**: Micro-F1={b_u6['micro_iou50']['f1']:.4f}, Macro-F1={b_u6['macro_f1']:.4f}, 5fresh={arm_reports['qwen2_r95_union_v6_rot4']['5fresh_472gt']['micro_iou50']['f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R95_6FAM R85={r_85['micro_iou50']['f1']:.4f} union_v4={b_u4['micro_iou50']['f1']:.4f} union_v6={b_u6['micro_iou50']['f1']:.4f} macro_v6={b_u6['macro_f1']:.4f}")
    print("LOCK_AND_SCORE_R95_OK")


if __name__ == "__main__":
    main()
