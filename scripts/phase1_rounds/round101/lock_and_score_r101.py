"""Round 101 Step 4: Pre-GT Lock & Dual-Scorer Evaluation for Qwen2-VL-2B Multi-Scale Crop7-v7
3-Seed Reproducibility (s101 / s202 / s303) & Multi-Seed Saturation Audit (12v / 16v / 20v)
across DSLR_DEV_6FAM (583 GT) and 5-fresh (472 GT).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
R96_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS, R96_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _paired_family_stats  # noqa: E402
from lock_and_score_r96 import _fp_breakdown, _side_counts_for_boot, _weak_str  # noqa: E402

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

R96_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\raw")
R101_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round101-20261213")
R101_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213")
RAW_DIR = R101_CACHE / "raw"

ALL_6 = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
FRESH_5 = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(mu, 4), "std": round(sd, 4)}


def main() -> None:
    R101_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R101_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    t768_props = [p for p in json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"] if p["side_id"] in ALL_6]
    sub_props = (
        json.loads(R93_IN.read_text(encoding="utf-8"))["proposals"]
        + json.loads(R94_IN.read_text(encoding="utf-8"))["proposals"]
        + json.loads(R95_IN.read_text(encoding="utf-8"))["proposals"]
    )
    for p in t768_props + sub_props:
        assert_not_sealed_board(p["board_id"])
    assert len(t768_props) == 550 and len(sub_props) == 603
    t768_cids = [p["crop_id"] for p in t768_props]
    sub_cids = [p["crop_id"] for p in sub_props]

    t_s202_p = RAW_DIR / "r101_q2_t768_v7_s202_rot4_calls.jsonl"
    s_s202_p = RAW_DIR / "r101_q2_sub448_v7_s202_rot4_calls.jsonl"
    t_s303_p = RAW_DIR / "r101_q2_t768_v7_s303_rot4_calls.jsonl"
    s_s303_p = RAW_DIR / "r101_q2_sub448_v7_s303_rot4_calls.jsonl"

    t_s202_rows, s_s202_rows = _read_jsonl(t_s202_p), _read_jsonl(s_s202_p)
    t_s303_rows, s_s303_rows = _read_jsonl(t_s303_p), _read_jsonl(s_s303_p)
    assert len(t_s202_rows) == 2200 and len(s_s202_rows) == 2412
    assert len(t_s303_rows) == 2200 and len(s_s303_rows) == 2412

    t_v4 = _aggregate_rot4([r for r in _read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS) if r["side_id"] in ALL_6])
    t_v6 = _aggregate_rot4([r for r in _read_jsonl(R91_V6_CALLS) if r["side_id"] in ALL_6])
    t_v7_101 = _aggregate_rot4(_read_jsonl(R96_RAW / "r96_q2_t768_v7_rot4_calls.jsonl"))
    t_v7_202 = _aggregate_rot4(t_s202_rows)
    t_v7_303 = _aggregate_rot4(t_s303_rows)

    sub_v4 = _aggregate_rot4(
        _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v4_rot4_calls.jsonl")
        + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v4_rot4_calls.jsonl")
        + _read_jsonl(R95_RAW / "r95_q2_2boards_s2_v4_rot4_calls.jsonl")
    )
    sub_v6 = _aggregate_rot4(
        _read_jsonl(R93_RAW / "r93_q2_sub448_s2_v6_rot4_calls.jsonl")
        + _read_jsonl(R94_RAW / "r94_q2_3boards_s2_v6_rot4_calls.jsonl")
        + _read_jsonl(R95_RAW / "r95_q2_2boards_s2_v6_rot4_calls.jsonl")
    )
    sub_v7_101 = _aggregate_rot4(_read_jsonl(R96_RAW / "r96_q2_sub448_v7_rot4_calls.jsonl"))
    sub_v7_202 = _aggregate_rot4(s_s202_rows)
    sub_v7_303 = _aggregate_rot4(s_s303_rows)

    def _build_subset(arm_id: str, props: List[Dict[str, Any]], cmap: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        built: Dict[str, Dict[str, Any]] = {}
        for sid in ALL_6:
            sp = [p for p in props if p["side_id"] == sid]
            kept, dbg, relab = [], 0, 0
            for p in sp:
                c = cmap[p["crop_id"]]
                lbl = c["pred_label"]
                if lbl not in CANONICAL_SIX:
                    dbg += 1
                    continue
                if lbl != p["orig_label"]:
                    relab += 1
                kept.append({"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
            nms = same_class_nms(kept, iou_thresh=0.50)
            built[sid] = {
                "arm": arm_id, "sample_id": sid, "board_id": sid.split("_")[0],
                "input_proposals": len(sp), "dropped_background": dbg, "dropped_conf": 0, "parse_fail": 0, "relabeled": relab,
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

    t_v7_3s = _blend_rot4([(t_v7_101, 1.0), (t_v7_202, 1.0), (t_v7_303, 1.0)], t768_cids)
    sub_v7_3s = _blend_rot4([(sub_v7_101, 1.0), (sub_v7_202, 1.0), (sub_v7_303, 1.0)], sub_cids)

    t_16v = _blend_rot4([(t_v6, 1.0), (t_v7_101, 1.0), (t_v7_202, 1.0), (t_v7_303, 1.0)], t768_cids)
    sub_16v = _blend_rot4([(sub_v6, 1.0), (sub_v7_101, 1.0), (sub_v7_202, 1.0), (sub_v7_303, 1.0)], sub_cids)

    t_20v = _blend_rot4([(t_v4, 1.0), (t_v6, 1.0), (t_v7_101, 1.0), (t_v7_202, 1.0), (t_v7_303, 1.0)], t768_cids)
    sub_20v = _blend_rot4([(sub_v4, 1.0), (sub_v6, 1.0), (sub_v7_101, 1.0), (sub_v7_202, 1.0), (sub_v7_303, 1.0)], sub_cids)

    t_202_m = _build_subset("qwen2_r101_t768_v7_s202_rot4", t768_props, t_v7_202)
    s_202_m = _build_subset("qwen2_r101_sub448_v7_s202_rot4", sub_props, sub_v7_202)
    u_202_m = _build_union("qwen2_r101_union_v7_s202_rot4", t_202_m, s_202_m)

    t_303_m = _build_subset("qwen2_r101_t768_v7_s303_rot4", t768_props, t_v7_303)
    s_303_m = _build_subset("qwen2_r101_sub448_v7_s303_rot4", sub_props, sub_v7_303)
    u_303_m = _build_union("qwen2_r101_union_v7_s303_rot4", t_303_m, s_303_m)

    t_3s_m = _build_subset("qwen2_r101_t768_v7_3seed_12v", t768_props, t_v7_3s)
    s_3s_m = _build_subset("qwen2_r101_sub448_v7_3seed_12v", sub_props, sub_v7_3s)
    u_3s_m = _build_union("qwen2_r101_union_v7_3seed_12v", t_3s_m, s_3s_m)

    t_16v_m = _build_subset("t768_16v", t768_props, t_16v)
    s_16v_m = _build_subset("sub448_16v", sub_props, sub_16v)
    u_16v_m = _build_union("qwen2_r101_union_v6_v7_3seed_16v", t_16v_m, s_16v_m)

    t_20v_m = _build_subset("t768_20v", t768_props, t_20v)
    s_20v_m = _build_subset("sub448_20v", sub_props, sub_20v)
    u_20v_m = _build_union("qwen2_r101_union_v4_v6_v7_3seed_20v", t_20v_m, s_20v_m)

    arms_recs: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen2_r101_t768_v7_s202_rot4": t_202_m,
        "qwen2_r101_sub448_v7_s202_rot4": s_202_m,
        "qwen2_r101_union_v7_s202_rot4": u_202_m,
        "qwen2_r101_t768_v7_s303_rot4": t_303_m,
        "qwen2_r101_sub448_v7_s303_rot4": s_303_m,
        "qwen2_r101_union_v7_s303_rot4": u_303_m,
        "qwen2_r101_t768_v7_3seed_12v": t_3s_m,
        "qwen2_r101_sub448_v7_3seed_12v": s_3s_m,
        "qwen2_r101_union_v7_3seed_12v": u_3s_m,
        "qwen2_r101_union_v6_v7_3seed_16v": u_16v_m,
        "qwen2_r101_union_v4_v6_v7_3seed_20v": u_20v_m,
    }

    ref_t_v4 = _build_subset("ref_r85_t768_v4", t768_props, t_v4)
    ref_t_v6 = _build_subset("ref_r91_t768_v6", t768_props, t_v6)
    ref_s_v6 = _build_subset("ref_r95_sub448_v6", sub_props, sub_v6)
    ref_u_v6 = _build_union("ref_r95_union_v6", ref_t_v6, ref_s_v6)
    ref_t_101 = _build_subset("ref_r96_t768_v7_s101", t768_props, t_v7_101)
    ref_s_101 = _build_subset("ref_r96_sub448_v7_s101", sub_props, sub_v7_101)
    ref_u_101 = _build_union("ref_r96_union_v7_s101", ref_t_101, ref_s_101)

    built_refs: Dict[str, Dict[str, Dict[str, Any]]] = {
        "ref_r85_t768_v4": ref_t_v4,
        "ref_r95_union_v6": ref_u_v6,
        "ref_r96_t768_v7_s101": ref_t_101,
        "ref_r96_sub448_v7_s101": ref_s_101,
        "ref_r96_union_v7_s101": ref_u_101,
    }

    lock_files: Dict[str, Path] = {
        t_s202_p.name: t_s202_p,
        s_s202_p.name: s_s202_p,
        t_s303_p.name: t_s303_p,
        s_s303_p.name: s_s303_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, by_sid in arms_recs.items():
        rows = [by_sid[sid] for sid in ALL_6]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_new_calls = t_s202_rows + s_s202_rows + t_s303_rows + s_s303_rows
    calls_out = R101_ARTIFACTS / "calls.jsonl"
    preds_out = R101_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r101_pre_gt_lock_v1",
        "round": "phase1_round101",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R101_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
            results_rows.append({"round": "phase1_round101", "track": "qwen2_crop7v7_3seed", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        ece_6[aid] = evaluate_ece_10bin(by_sid, gt_map, ALL_6)["ece_10bin"]
        fp_6[aid] = _fp_breakdown(by_sid, gt_map)

    ref_reports: Dict[str, Any] = {}
    ref_ece_6: Dict[str, float] = {}
    ref_fp_6: Dict[str, Dict[str, int]] = {}
    for rid, rmap in built_refs.items():
        ref_reports[rid] = {}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(rmap, gt_map, sides, f"{rid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(rmap, gt_map, sides, score_key="score")
            ref_reports[rid][sp_n] = sc
        ref_ece_6[rid] = evaluate_ece_10bin(rmap, gt_map, ALL_6)["ece_10bin"]
        ref_fp_6[rid] = _fp_breakdown(rmap, gt_map)

    # Sanity check against R96 s101 verified numbers
    r96_u_f1 = ref_reports["ref_r96_union_v7_s101"]["DSLR_DEV_6FAM_583gt"]["micro_iou50"]["f1"]
    assert abs(r96_u_f1 - 0.5567) <= 1e-4, f"Expected R96 s101 Union+v7 Micro-F1 ~0.5567, got {r96_u_f1}"

    def _summarize_3seed(d6_list: List[Dict[str, Any]], d5_list: List[Dict[str, Any]], eces: List[float], fps: List[Dict[str, int]]) -> Dict[str, Any]:
        return {
            "micro_f1": _mean_std([x["micro_iou50"]["f1"] for x in d6_list]),
            "5fresh_micro_f1": _mean_std([x["micro_iou50"]["f1"] for x in d5_list]),
            "macro_f1": _mean_std([x["macro_f1"] for x in d6_list]),
            "ap50": _mean_std([x["coco_ap"]["micro_AP50"] for x in d6_list]),
            "map50_95": _mean_std([x["coco_ap"]["macro_mAP50_95"] for x in d6_list]),
            "ece": _mean_std(eces),
            "tp": _mean_std([float(x["micro_iou50"]["tp"]) for x in d6_list]),
            "fp": _mean_std([float(x["micro_iou50"]["fp"]) for x in d6_list]),
            "pure_bg_fp": _mean_std([float(f["pure_bg_lt01"]) for f in fps]),
            "low_iou_fp": _mean_std([float(f["low_iou_01_to_05"]) for f in fps]),
        }

    seed_summary = {
        "t768_v7_3seed": _summarize_3seed(
            [ref_reports["ref_r96_t768_v7_s101"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_t768_v7_s202_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_t768_v7_s303_rot4"]["DSLR_DEV_6FAM_583gt"]],
            [ref_reports["ref_r96_t768_v7_s101"]["5fresh_472gt"], arm_reports["qwen2_r101_t768_v7_s202_rot4"]["5fresh_472gt"], arm_reports["qwen2_r101_t768_v7_s303_rot4"]["5fresh_472gt"]],
            [ref_ece_6["ref_r96_t768_v7_s101"], ece_6["qwen2_r101_t768_v7_s202_rot4"], ece_6["qwen2_r101_t768_v7_s303_rot4"]],
            [ref_fp_6["ref_r96_t768_v7_s101"], fp_6["qwen2_r101_t768_v7_s202_rot4"], fp_6["qwen2_r101_t768_v7_s303_rot4"]],
        ),
        "sub448_v7_3seed": _summarize_3seed(
            [ref_reports["ref_r96_sub448_v7_s101"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_sub448_v7_s202_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_sub448_v7_s303_rot4"]["DSLR_DEV_6FAM_583gt"]],
            [ref_reports["ref_r96_sub448_v7_s101"]["5fresh_472gt"], arm_reports["qwen2_r101_sub448_v7_s202_rot4"]["5fresh_472gt"], arm_reports["qwen2_r101_sub448_v7_s303_rot4"]["5fresh_472gt"]],
            [ref_ece_6["ref_r96_sub448_v7_s101"], ece_6["qwen2_r101_sub448_v7_s202_rot4"], ece_6["qwen2_r101_sub448_v7_s303_rot4"]],
            [ref_fp_6["ref_r96_sub448_v7_s101"], fp_6["qwen2_r101_sub448_v7_s202_rot4"], fp_6["qwen2_r101_sub448_v7_s303_rot4"]],
        ),
        "union_v7_3seed": {
            **_summarize_3seed(
                [ref_reports["ref_r96_union_v7_s101"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_union_v7_s202_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_union_v7_s303_rot4"]["DSLR_DEV_6FAM_583gt"]],
                [ref_reports["ref_r96_union_v7_s101"]["5fresh_472gt"], arm_reports["qwen2_r101_union_v7_s202_rot4"]["5fresh_472gt"], arm_reports["qwen2_r101_union_v7_s303_rot4"]["5fresh_472gt"]],
                [ref_ece_6["ref_r96_union_v7_s101"], ece_6["qwen2_r101_union_v7_s202_rot4"], ece_6["qwen2_r101_union_v7_s303_rot4"]],
                [ref_fp_6["ref_r96_union_v7_s101"], fp_6["qwen2_r101_union_v7_s202_rot4"], fp_6["qwen2_r101_union_v7_s303_rot4"]],
            ),
            "all_3_seeds_beat_r85_t768_v4": all(
                x["micro_iou50"]["f1"] > ref_reports["ref_r85_t768_v4"]["DSLR_DEV_6FAM_583gt"]["micro_iou50"]["f1"]
                for x in (ref_reports["ref_r96_union_v7_s101"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_union_v7_s202_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen2_r101_union_v7_s303_rot4"]["DSLR_DEV_6FAM_583gt"])
            ),
        },
    }

    boot_counts = {
        "ref_r85_t768_v4": _side_counts_for_boot(ref_t_v4, gt_map, "r85"),
        "ref_r95_union_v6": _side_counts_for_boot(ref_u_v6, gt_map, "r95_u6"),
        "ref_r96_union_v7_s101": _side_counts_for_boot(ref_u_101, gt_map, "r96_s101"),
        "r101_union_v7_3seed_12v": _side_counts_for_boot(u_3s_m, gt_map, "u_v7_3s"),
        "r101_union_v6_v7_3seed_16v": _side_counts_for_boot(u_16v_m, gt_map, "u_16v"),
        "r101_union_v4_v6_v7_3seed_20v": _side_counts_for_boot(u_20v_m, gt_map, "u_20v"),
    }
    paired_stats = {
        "r101_union_v7_3seed_12v_vs_r95_union_v6": _paired_family_stats(boot_counts["r101_union_v7_3seed_12v"], boot_counts["ref_r95_union_v6"], seed=101),
        "r101_union_v7_3seed_12v_vs_r85_t768_v4": _paired_family_stats(boot_counts["r101_union_v7_3seed_12v"], boot_counts["ref_r85_t768_v4"], seed=101),
        "r101_union_v7_3seed_12v_vs_r96_union_v7_s101": _paired_family_stats(boot_counts["r101_union_v7_3seed_12v"], boot_counts["ref_r96_union_v7_s101"], seed=101),
        "r101_union_v6_v7_3seed_16v_vs_r95_union_v6": _paired_family_stats(boot_counts["r101_union_v6_v7_3seed_16v"], boot_counts["ref_r95_union_v6"], seed=101),
        "r101_union_v4_v6_v7_3seed_20v_vs_r95_union_v6": _paired_family_stats(boot_counts["r101_union_v4_v6_v7_3seed_20v"], boot_counts["ref_r95_union_v6"], seed=101),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r101_q2_crop7v7_s202_train_meta.json", "qwen2_train_crop7v7_s202_140steps"),
        _mcost(RAW_DIR / "r101_q2_t768_v7_s202_meta.json", "qwen2_infer_t768_v7_s202_2200views"),
        _mcost(RAW_DIR / "r101_q2_sub448_v7_s202_meta.json", "qwen2_infer_sub448_v7_s202_2412views"),
        _mcost(RAW_DIR / "r101_q2_crop7v7_s303_train_meta.json", "qwen2_train_crop7v7_s303_140steps"),
        _mcost(RAW_DIR / "r101_q2_t768_v7_s303_meta.json", "qwen2_infer_t768_v7_s303_2200views"),
        _mcost(RAW_DIR / "r101_q2_sub448_v7_s303_meta.json", "qwen2_infer_sub448_v7_s303_2412views"),
    ]
    _write_csv(R101_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R101_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r101_score_report_v1",
        "round": "phase1_round101",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "ece_6family": ece_6,
        "fp_breakdown_6family": fp_6,
        "refs_matched": ref_reports,
        "refs_ece_6family": ref_ece_6,
        "refs_fp_breakdown_6family": ref_fp_6,
        "seed_summary": seed_summary,
        "paired_family_bootstrap": paired_stats,
        "costs": costs_rows,
    }
    (R101_ARTIFACTS / "phase1_round101_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 101 — `Qwen2-VL-2B` Multi-Scale `Crop7-v7` 3-Seed Reproducibility & Saturation Audit",
        "",
        "| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure/low_iou/wrong` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for lbl, rdict, ev, fpv in [
        ("R85 Native T768+v4 (ref)", ref_reports["ref_r85_t768_v4"], ref_ece_6["ref_r85_t768_v4"], ref_fp_6["ref_r85_t768_v4"]),
        ("R95 Union+v6 (ref)", ref_reports["ref_r95_union_v6"], ref_ece_6["ref_r95_union_v6"], ref_fp_6["ref_r95_union_v6"]),
        ("R96 Union+v7 s101 (seed1)", ref_reports["ref_r96_union_v7_s101"], ref_ece_6["ref_r96_union_v7_s101"], ref_fp_6["ref_r96_union_v7_s101"]),
    ] + [(aid, arm_reports[aid], ece_6[aid], fp_6[aid]) for aid in arms_recs]:
        d6 = rdict["DSLR_DEV_6FAM_583gt"]
        d5 = rdict["5fresh_472gt"]
        lines.append(
            f"| `{lbl}` | **{d6['micro_iou50']['f1']:.4f}** ({d6['micro_iou50']['tp']}/{d6['micro_iou50']['fp']}) | "
            f"**{d5['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
            f"{d6['coco_ap']['micro_AP50']:.4f} | {d6['coco_ap']['macro_mAP50_95']:.4f} | {ev:.4f} | "
            f"{fpv['pure_bg_lt01']}/{fpv['low_iou_01_to_05']}/{fpv['wrong_cls_ge05']} | `{_weak_str(d6)}` |"
        )
    su = seed_summary["union_v7_3seed"]
    st = seed_summary["t768_v7_3seed"]
    ss = seed_summary["sub448_v7_3seed"]
    lines.extend([
        "", "## 3-Seed Mean ± Std (`s101 / s202 / s303`, `DSLR_DEV_6FAM 583 GT`)",
        f"- **T768 `v7` Rot4**: Micro=`{st['micro_f1']['mean']:.4f} ± {st['micro_f1']['std']:.4f}`, Macro=`{st['macro_f1']['mean']:.4f} ± {st['macro_f1']['std']:.4f}`, ECE=`{st['ece']['mean']:.4f} ± {st['ece']['std']:.4f}`",
        f"- **Sub-448 `v7` Rot4**: Micro=`{ss['micro_f1']['mean']:.4f} ± {ss['micro_f1']['std']:.4f}`, Macro=`{ss['macro_f1']['mean']:.4f} ± {ss['macro_f1']['std']:.4f}`, ECE=`{ss['ece']['mean']:.4f} ± {ss['ece']['std']:.4f}`",
        f"- **Multi-Scale Union `v7` Rot4**: Micro=`{su['micro_f1']['mean']:.4f} ± {su['micro_f1']['std']:.4f}`, 5-fresh=`{su['5fresh_micro_f1']['mean']:.4f} ± {su['5fresh_micro_f1']['std']:.4f}`, Macro=`{su['macro_f1']['mean']:.4f} ± {su['macro_f1']['std']:.4f}`, AP50=`{su['ap50']['mean']:.4f} ± {su['ap50']['std']:.4f}`, ECE=`{su['ece']['mean']:.4f} ± {su['ece']['std']:.4f}`, `3/3` beat R85? `{su['all_3_seeds_beat_r85_t768_v4']}`",
        "", "## Paired Family Bootstrap (`N=6`, 10,000 resamples)",
    ])
    for pk, pv in paired_stats.items():
        lines.append(f"- `{pk}`: ΔMicro-F1=`{pv['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{pv['win_tie_loss']}`, 95% CI=`{pv['bootstrap_10000_ci95']}`, excludes_zero=`{pv['bootstrap_excludes_zero']}`")
    (R101_ARTIFACTS / "phase1_round101_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b12 = arm_reports["qwen2_r101_union_v7_3seed_12v"]["DSLR_DEV_6FAM_583gt"]
    b16 = arm_reports["qwen2_r101_union_v6_v7_3seed_16v"]["DSLR_DEV_6FAM_583gt"]
    b20 = arm_reports["qwen2_r101_union_v4_v6_v7_3seed_20v"]["DSLR_DEV_6FAM_583gt"]
    (R101_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **qwen2_union_v7_3seed_mean**: Micro={su['micro_f1']['mean']:.4f}±{su['micro_f1']['std']:.4f}, Macro={su['macro_f1']['mean']:.4f}±{su['macro_f1']['std']:.4f}, ECE={su['ece']['mean']:.4f}±{su['ece']['std']:.4f}",
            f"- **qwen2_r101_union_v7_3seed_12v**: Micro={b12['micro_iou50']['f1']:.4f}, Macro={b12['macro_f1']:.4f}, ECE={ece_6['qwen2_r101_union_v7_3seed_12v']:.4f}",
            f"- **qwen2_r101_union_v6_v7_3seed_16v**: Micro={b16['micro_iou50']['f1']:.4f}, Macro={b16['macro_f1']:.4f}, ECE={ece_6['qwen2_r101_union_v6_v7_3seed_16v']:.4f}",
            f"- **qwen2_r101_union_v4_v6_v7_3seed_20v**: Micro={b20['micro_iou50']['f1']:.4f}, Macro={b20['macro_f1']:.4f}, ECE={ece_6['qwen2_r101_union_v4_v6_v7_3seed_20v']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R101_3SEED union_v7={su['micro_f1']['mean']:.4f}±{su['micro_f1']['std']:.4f} 12v={b12['micro_iou50']['f1']:.4f} 16v={b16['micro_iou50']['f1']:.4f} 20v={b20['micro_iou50']['f1']:.4f}")
    print("LOCK_AND_SCORE_R101_OK all_dual_scorers_exact=True")


if __name__ == "__main__":
    main()
