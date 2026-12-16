"""Round 94 Step 3a: Pre-GT Lock & Dual-Scorer Evaluation across 3 Fresh Boards (s2/s3/s4, 162 GT)
and Combined 4 Physical Families (+ R93 s20_front, 273 GT):
- Arms:
  1) qwen2_r94_sub448_s1
  2) qwen2_r94_sub448_v4_rot4
  3) qwen2_r94_sub448_v6_rot4
  4) qwen2_r94_union_v4_rot4 (T768 + Sub448 Pyramid -> Crop7-v4 Rot4)
  5) qwen2_r94_union_v6_rot4 (T768 + Sub448 Pyramid -> Crop7-v6 Rot4)
- Compares vs matched R85 T768+v4_rot4 and R91 T768+v6_rot4 with size-bucket geometry recall, Oracle ceiling,
  COCO AP, 10-bin ECE, and per-family deltas.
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
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402
from lock_and_score_r89 import _q2_s20_size_geom  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R81_Q2_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")
R91_V6_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_v6_rot4_calls.jsonl")

R93_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw")
R93_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\inputs\r93_q2_s20_sub448_s2_rot4_inputs_only.json")
R93_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213\predictions.jsonl")

R94_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213")
R94_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round94-20261213")
RAW_DIR = R94_CACHE / "raw"
INPUTS_DIR = R94_CACHE / "inputs"

SIDES_3 = ("s2_front", "s3_front", "s4_front")
SIDES_4 = ("s2_front", "s3_front", "s4_front", "s20_front")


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


def main() -> None:
    R94_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R94_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw outputs and Pre-GT Lock ==============
    s1_raw_p = RAW_DIR / "r94_q2_3boards_sub448_s1_calls.jsonl"
    v4_raw_p = RAW_DIR / "r94_q2_3boards_s2_v4_rot4_calls.jsonl"
    v6_raw_p = RAW_DIR / "r94_q2_3boards_s2_v6_rot4_calls.jsonl"
    s1_rows = _read_jsonl(s1_raw_p)
    v4_rows = _read_jsonl(v4_raw_p)
    v6_rows = _read_jsonl(v6_raw_p)
    assert len(s1_rows) == 1000

    recon_3 = json.loads((RAW_DIR / "r94_q2_3boards_sub448_proposals.json").read_text(encoding="utf-8"))
    s2_in = json.loads((INPUTS_DIR / "r94_q2_3boards_sub448_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_in.get("gt_included") is False
    sub_props_3 = s2_in["proposals"]

    # R93 s20_front proposals & calls (merged into 4-family combined cohort)
    r93_sub_in = json.loads(R93_IN.read_text(encoding="utf-8"))
    r93_sub_props = r93_sub_in["proposals"]
    r93_v4_agg = _aggregate_rot4(_read_jsonl(R93_RAW / "r93_q2_sub448_s2_v4_rot4_calls.jsonl"))
    r93_v6_agg = _aggregate_rot4(_read_jsonl(R93_RAW / "r93_q2_sub448_s2_v6_rot4_calls.jsonl"))
    r93_pred_by_arm = {r["arm"]: r for r in _read_jsonl(R93_PREDS)}

    agg_v4_3 = _aggregate_rot4(v4_rows)
    agg_v6_3 = _aggregate_rot4(v6_rows)

    # Filter T768 props & calls across SIDES_4
    t768_all_props = [p for p in json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"] if p["side_id"] in SIDES_4]
    t768_v4_agg = _aggregate_rot4([r for r in _read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS) if r["side_id"] in SIDES_4])
    t768_v6_agg = _aggregate_rot4([r for r in _read_jsonl(R91_V6_CALLS) if r["side_id"] in SIDES_4])

    # Helper to build Stage-2 per-side dicts over arbitrary side subset
    def _build_subset(arm_id: str, props: List[Dict[str, Any]], cmap: Dict[str, Dict[str, Any]], sides: tuple[str, ...]) -> Dict[str, Dict[str, Any]]:
        sub_p = [p for p in props if p["side_id"] in sides]
        built: Dict[str, Dict[str, Any]] = {}
        for sid in sides:
            sp = [p for p in sub_p if p["side_id"] == sid]
            kept, dbg = [], 0
            for idx, p in enumerate(sp):
                c = cmap[p["crop_id"]]
                lbl = c["pred_label"]
                if lbl not in CANONICAL_SIX:
                    dbg += 1
                    continue
                kept.append({"label": lbl, "bbox": p["bbox"], "score": float(c.get("p_pred_7", 1.0)), "orig_label": p["orig_label"], "crop_id": p["crop_id"]})
            nms = same_class_nms(kept, iou_thresh=0.50)
            built[sid] = {
                "arm": arm_id, "sample_id": sid, "board_id": sid.split("_")[0],
                "input_proposals": len(sp), "dropped_background": dbg, "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
                "post_nms_count": len(nms), "predictions": nms,
            }
        return built

    s1_recs_4: Dict[str, Dict[str, Any]] = {}
    sub_props_by_side_4: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in SIDES_4}
    for p in sub_props_3:
        sub_props_by_side_4[p["side_id"]].append(p)
    sub_props_by_side_4["s20_front"] = r93_sub_props

    for sid in SIDES_3:
        boxes = [{"label": p["label"], "bbox": p["bbox"], "score": float(p.get("score", 1.0))} for p in recon_3[sid]["post_nms_boxes"]]
        s1_recs_4[sid] = {
            "arm": "qwen2_r94_sub448_s1", "sample_id": sid, "board_id": sid.split("_")[0],
            "input_proposals": len(boxes), "dropped_background": 0, "dropped_conf": 0, "parse_fail": 0, "relabeled": 0,
            "post_nms_count": len(boxes), "predictions": boxes,
        }
    s1_recs_4["s20_front"] = dict(r93_pred_by_arm["qwen2_r93_s20_sub448_s1"], arm="qwen2_r94_sub448_s1")

    sub_v4_3 = _build_subset("qwen2_r94_sub448_v4_rot4", sub_props_3, agg_v4_3, SIDES_3)
    sub_v4_4 = {**sub_v4_3, "s20_front": dict(_build_subset("qwen2_r94_sub448_v4_rot4", r93_sub_props, r93_v4_agg, ("s20_front",))["s20_front"])}
    sub_v6_3 = _build_subset("qwen2_r94_sub448_v6_rot4", sub_props_3, agg_v6_3, SIDES_3)
    sub_v6_4 = {**sub_v6_3, "s20_front": dict(_build_subset("qwen2_r94_sub448_v6_rot4", r93_sub_props, r93_v6_agg, ("s20_front",))["s20_front"])}

    t768_v4_4 = _build_subset("ref_t768_v4_rot4", t768_all_props, t768_v4_agg, SIDES_4)
    t768_v6_4 = _build_subset("ref_t768_v6_rot4", t768_all_props, t768_v6_agg, SIDES_4)

    t768_props_by_side_4 = {sid: [p for p in t768_all_props if p["side_id"] == sid] for sid in SIDES_4}
    union_props_by_side_4 = {sid: _union_side_props(t768_props_by_side_4[sid], sub_props_by_side_4[sid], iou_dedup=0.70) for sid in SIDES_4}

    union_v4_4: Dict[str, Dict[str, Any]] = {}
    union_v6_4: Dict[str, Dict[str, Any]] = {}
    for sid in SIDES_4:
        uv4 = same_class_nms(t768_v4_4[sid]["predictions"] + sub_v4_4[sid]["predictions"], iou_thresh=0.50)
        uv6 = same_class_nms(t768_v6_4[sid]["predictions"] + sub_v6_4[sid]["predictions"], iou_thresh=0.50)
        uin = len(union_props_by_side_4[sid])
        union_v4_4[sid] = {"arm": "qwen2_r94_union_v4_rot4", "sample_id": sid, "board_id": sid.split("_")[0], "input_proposals": uin, "dropped_background": max(0, uin - len(uv4)), "dropped_conf": 0, "parse_fail": 0, "relabeled": 0, "post_nms_count": len(uv4), "predictions": uv4}
        union_v6_4[sid] = {"arm": "qwen2_r94_union_v6_rot4", "sample_id": sid, "board_id": sid.split("_")[0], "input_proposals": uin, "dropped_background": max(0, uin - len(uv6)), "dropped_conf": 0, "parse_fail": 0, "relabeled": 0, "post_nms_count": len(uv6), "predictions": uv6}

    arms_recs: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen2_r94_sub448_s1": s1_recs_4,
        "qwen2_r94_sub448_v4_rot4": sub_v4_4,
        "qwen2_r94_sub448_v6_rot4": sub_v6_4,
        "qwen2_r94_union_v4_rot4": union_v4_4,
        "qwen2_r94_union_v6_rot4": union_v6_4,
    }
    lock_files: Dict[str, Path] = {
        "r94_q2_3boards_sub448_s1_calls.jsonl": s1_raw_p,
        "r94_q2_3boards_s2_v4_rot4_calls.jsonl": v4_raw_p,
        "r94_q2_3boards_s2_v6_rot4_calls.jsonl": v6_raw_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid, by_sid in arms_recs.items():
        rows = [by_sid[sid] for sid in SIDES_4]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_new_calls = s1_rows + v4_rows + v6_rows
    calls_out = R94_ARTIFACTS / "calls.jsonl"
    preds_out = R94_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r94_pre_gt_lock_v1",
        "round": "phase1_round94",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R94_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open GT strictly AFTER lock verification ==============
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        if b["side_id"] in SIDES_4:
            assert_not_sealed_board(b["board_id"])
            gt_map[b["side_id"]] = {
                "width": b["image_w"], "height": b["image_h"],
                "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
                "ignore": [],
            }

    results_rows: List[Dict[str, Any]] = []
    arm_reports: Dict[str, Dict[str, Any]] = {}
    ece_4: Dict[str, float] = {}
    for aid, by_sid in arms_recs.items():
        arm_reports[aid] = {}
        props_map = union_props_by_side_4 if "union" in aid else sub_props_by_side_4
        preds_map = {sid: by_sid[sid]["predictions"] for sid in SIDES_4}
        for sp_n, sides in (("3board_fresh_162gt", SIDES_3), ("4family_combined_273gt", SIDES_4)) + tuple((sid, (sid,)) for sid in SIDES_4):
            sc = _dual_score(by_sid, gt_map, sides, f"{aid}/{sp_n}")
            if sp_n in ("3board_fresh_162gt", "4family_combined_273gt"):
                sc["coco_ap"] = evaluate_coco_ap(by_sid, gt_map, sides, score_key="score")
                sc["size_diag"] = _pooled_size_diag(props_map, preds_map, gt_map, sides)
            arm_reports[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round94", "track": "qwen2_sub448_3boards", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
        ece_4[aid] = evaluate_ece_10bin(by_sid, gt_map, SIDES_4)["ece_10bin"]

    # Matched R85 & R91 T768 refs across exact same 3-board & 4-family splits
    ref_reports: Dict[str, Any] = {}
    ref_ece_4: Dict[str, float] = {}
    for rid, rmap in (("r85_t768_v4_rot4", t768_v4_4), ("r91_t768_v6_rot4", t768_v6_4)):
        ref_reports[rid] = {}
        preds_map = {sid: rmap[sid]["predictions"] for sid in SIDES_4}
        for sp_n, sides in (("3board_fresh_162gt", SIDES_3), ("4family_combined_273gt", SIDES_4)) + tuple((sid, (sid,)) for sid in SIDES_4):
            sc = _dual_score(rmap, gt_map, sides, f"{rid}/{sp_n}")
            if sp_n in ("3board_fresh_162gt", "4family_combined_273gt"):
                sc["coco_ap"] = evaluate_coco_ap(rmap, gt_map, sides, score_key="score")
                sc["size_diag"] = _pooled_size_diag(t768_props_by_side_4, preds_map, gt_map, sides)
            ref_reports[rid][sp_n] = sc
        ref_ece_4[rid] = evaluate_ece_10bin(rmap, gt_map, SIDES_4)["ece_10bin"]

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r94_q2_3boards_s1_meta.json", "qwen2_infer_s1_sub448_3boards_1000tiles"),
        _mcost(RAW_DIR / "r94_q2_3boards_s2_v4_meta.json", "qwen2_infer_3boards_s2_v4_rot4"),
        _mcost(RAW_DIR / "r94_q2_3boards_s2_v6_meta.json", "qwen2_infer_3boards_s2_v6_rot4"),
    ]
    _write_csv(R94_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R94_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r94_score_report_v1",
        "round": "phase1_round94",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "ece_4family": ece_4,
        "refs_matched": ref_reports,
        "refs_ece_4family": ref_ece_4,
        "costs": costs_rows,
    }
    (R94_ARTIFACTS / "phase1_round94_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 94 — `Qwen2-VL-2B` Sub-448 & Multi-Scale Pyramid Scaling (`s2/s3/s4` + 4-Family Generalization)",
        "",
        "| Arm | 3-Board Fresh (`162 GT`) | 4-Family (`273 GT`) | 4-Fam Macro-F1 | 4-Fam AP50 | GeomTP/273 (`<64px`) | Oracle Ceiling | 4-Fam ECE |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for lbl, rdict, ev in [
        ("R85 Native T768 + v4 Rot4 (ref)", ref_reports["r85_t768_v4_rot4"], ref_ece_4["r85_t768_v4_rot4"]),
        ("R91 Native T768 + v6 Rot4 (ref)", ref_reports["r91_t768_v6_rot4"], ref_ece_4["r91_t768_v6_rot4"]),
    ] + [(aid, arm_reports[aid], ece_4[aid]) for aid in arms_recs]:
        d3 = rdict["3board_fresh_162gt"]
        d4 = rdict["4family_combined_273gt"]
        sd = d4["size_diag"]
        lines.append(
            f"| `{lbl}` | **{d3['micro_iou50']['f1']:.4f}** | **{d4['micro_iou50']['f1']:.4f}** | "
            f"**{d4['macro_f1']:.4f}** | {d4['coco_ap']['micro_AP50']:.4f} | "
            f"{sd['stage1_geom_tp']}/273 ({sd['size_buckets']['<64px']['stage1_geom_tp']}/{sd['size_buckets']['<64px']['gt']}) | "
            f"{sd['oracle_s2_f1_ceiling']:.4f} | {ev:.4f} |"
        )
    lines.extend(["", "## Per-Family Micro-F1 (`qwen2_r94_union_v6_rot4` vs `R85 T768+v4`)"])
    for sid in SIDES_4:
        uf = arm_reports["qwen2_r94_union_v6_rot4"][sid]["micro_iou50"]["f1"]
        uv4 = arm_reports["qwen2_r94_union_v4_rot4"][sid]["micro_iou50"]["f1"]
        rf = ref_reports["r85_t768_v4_rot4"][sid]["micro_iou50"]["f1"]
        lines.append(f"- **`{sid}`**: R85=`{rf:.4f}` -> Union+v4=`{uv4:.4f}` (`{uv4-rf:+.4f}`), Union+v6=`{uf:.4f}` (`{uf-rf:+.4f}`)")
    (R94_ARTIFACTS / "phase1_round94_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_u4 = arm_reports["qwen2_r94_union_v4_rot4"]["4family_combined_273gt"]
    b_u6 = arm_reports["qwen2_r94_union_v6_rot4"]["4family_combined_273gt"]
    r_85 = ref_reports["r85_t768_v4_rot4"]["4family_combined_273gt"]
    (R94_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **4fam_r85_ref**: Micro-F1={r_85['micro_iou50']['f1']:.4f}, Macro-F1={r_85['macro_f1']:.4f}",
            f"- **4fam_union_v4_rot4**: Micro-F1={b_u4['micro_iou50']['f1']:.4f}, Macro-F1={b_u4['macro_f1']:.4f}, 3board_fresh={arm_reports['qwen2_r94_union_v4_rot4']['3board_fresh_162gt']['micro_iou50']['f1']:.4f}",
            f"- **4fam_union_v6_rot4**: Micro-F1={b_u6['micro_iou50']['f1']:.4f}, Macro-F1={b_u6['macro_f1']:.4f}, 3board_fresh={arm_reports['qwen2_r94_union_v6_rot4']['3board_fresh_162gt']['micro_iou50']['f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R94_4FAM R85={r_85['micro_iou50']['f1']:.4f} union_v4={b_u4['micro_iou50']['f1']:.4f} union_v6={b_u6['micro_iou50']['f1']:.4f} macro_v6={b_u6['macro_f1']:.4f}")
    print("LOCK_AND_SCORE_R94_OK")


if __name__ == "__main__":
    main()
