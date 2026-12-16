"""Round 97 Step 4a: Pre-GT Lock & Dual-Scorer Evaluation for Wide-Context Self-Hard-Mined
Crop7-v8 and Multi-Context Ensembles on frozen 607 R83 Qwen3 proposals (DSLR_DEV_6FAM 583 GT, 5-fresh 472 GT):
- Arms:
  1) qwen3_r97_v8_wide_rot4
  2) qwen3_r97_v6s101_v8wide_8v
  3) qwen3_r97_v6s101_v7_v8wide_12v
  4) qwen3_r97_v6_3seed_v8wide_16v
  5) qwen3_r97_v6_3seed_v7_v8wide_20v
- Full per-class breakdown, FP cause decomposition, COCO AP, 10-bin ECE, weak-class probability shift
  diagnostics (v6 -> v7 -> v8_wide on 34 covered weak GT), and 10k paired family bootstrap vs R92 & R88.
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
R96_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS, R96_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import cleanroom_box_iou, file_sha256  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _paired_family_stats  # noqa: E402
from lock_and_score_r96 import _fp_breakdown, _side_counts_for_boot, _weak_str  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R88_V6_S101_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\raw\r88_v6_rot4_calls.jsonl")
R90_V6_S202_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213\raw\r90_v6_s202_rot4_calls.jsonl")
R90_V6_S303_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213\raw\r90_v6_s303_rot4_calls.jsonl")
R92_V7_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\raw\r92_v7_rot4_calls.jsonl")

R97_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213")
R97_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213")
RAW_DIR = R97_CACHE / "raw"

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


def _weak_prob_shift_diag(
    props_607: List[Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    agg_v6: Dict[str, Dict[str, Any]],
    agg_v7: Dict[str, Dict[str, Any]],
    agg_v8: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    props_by_s: Dict[str, List[Dict[str, Any]]] = {}
    for p in props_607:
        props_by_s.setdefault(p["side_id"], []).append(p)
    out: Dict[str, Any] = {}
    for cls in ("inductor", "diode", "transistor"):
        p6_list, p7_list, p8_list, ic6_list, ic8_list = [], [], [], [], []
        tp6 = tp7 = tp8 = 0
        for sid in ALL_6:
            for g in gt_map[sid]["boxes"]:
                if g["label"] != cls:
                    continue
                cands = [(cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]), p) for p in props_by_s.get(sid, []) if cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]) >= 0.50]
                if not cands:
                    continue
                _, bp = max(cands, key=lambda x: x[0])
                cid = bp["crop_id"]
                c6, c7, c8 = agg_v6[cid], agg_v7[cid], agg_v8[cid]
                p6_list.append(float(c6["probs_7"][cls]))
                p7_list.append(float(c7["probs_7"][cls]))
                p8_list.append(float(c8["probs_7"][cls]))
                ic6_list.append(float(c6["probs_7"]["ic"]))
                ic8_list.append(float(c8["probs_7"]["ic"]))
                tp6 += int(c6["pred_label"] == cls)
                tp7 += int(c7["pred_label"] == cls)
                tp8 += int(c8["pred_label"] == cls)
        n = max(1, len(p6_list))
        out[cls] = {
            "covered_gt": len(p6_list),
            "tp_v6": tp6, "tp_v7": tp7, "tp_v8": tp8,
            "mean_p_true_v6": round(sum(p6_list) / n, 4),
            "mean_p_true_v7": round(sum(p7_list) / n, 4),
            "mean_p_true_v8": round(sum(p8_list) / n, 4),
            "mean_p_ic_v6": round(sum(ic6_list) / n, 4),
            "mean_p_ic_v8": round(sum(ic8_list) / n, 4),
        }
    return out


def main() -> None:
    R97_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R97_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    in_doc = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert in_doc.get("gt_included") is False
    props_607 = in_doc["proposals"]
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
    assert len(props_607) == 607
    cids_607 = [p["crop_id"] for p in props_607]

    mine_calls_p = RAW_DIR / "r97_q3_s2_weak_mine_calls.jsonl"
    v8_calls_p = RAW_DIR / "r97_v8_wide_rot4_calls.jsonl"
    mine_rows = _read_jsonl(mine_calls_p)
    v8_rows = _read_jsonl(v8_calls_p)
    assert len(v8_rows) == 2428

    agg_v8 = _aggregate_rot4(v8_rows)
    agg_v7 = _aggregate_rot4(_read_jsonl(R92_V7_CALLS))
    agg_v6_s101 = _aggregate_rot4(_read_jsonl(R88_V6_S101_CALLS))
    agg_v6_s202 = _aggregate_rot4(_read_jsonl(R90_V6_S202_CALLS))
    agg_v6_s303 = _aggregate_rot4(_read_jsonl(R90_V6_S303_CALLS))

    arm_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen3_r97_v8_wide_rot4": agg_v8,
        "qwen3_r97_v6s101_v8wide_8v": _blend_rot4([(agg_v6_s101, 0.5), (agg_v8, 0.5)], cids_607),
        "qwen3_r97_v6s101_v7_v8wide_12v": _blend_rot4([(agg_v6_s101, 1.0), (agg_v7, 1.0), (agg_v8, 1.0)], cids_607),
        "qwen3_r97_v6_3seed_v8wide_16v": _blend_rot4([(agg_v6_s101, 1.0), (agg_v6_s202, 1.0), (agg_v6_s303, 1.0), (agg_v8, 1.0)], cids_607),
        "qwen3_r97_v6_3seed_v7_v8wide_20v": _blend_rot4([(agg_v6_s101, 1.0), (agg_v6_s202, 1.0), (agg_v6_s303, 1.0), (agg_v7, 1.0), (agg_v8, 1.0)], cids_607),
    }
    ref_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "r88_v6_s101": agg_v6_s101,
        "r92_v7_rot4": agg_v7,
        "r92_v6s101_v7_8v": _blend_rot4([(agg_v6_s101, 0.5), (agg_v7, 0.5)], cids_607),
    }
    built_arms = {aid: _build_arm_recs(aid, props_607, cm, min_conf=0.0) for aid, cm in arm_maps.items()}
    built_refs = {rid: _build_arm_recs(rid, props_607, cm, min_conf=0.0) for rid, cm in ref_maps.items()}

    lock_files: Dict[str, Path] = {
        "r97_q3_s2_weak_mine_calls.jsonl": mine_calls_p,
        "r97_v8_wide_rot4_calls.jsonl": v8_calls_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_arms[aid][sid] for sid in ALL_6]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_new_calls = mine_rows + v8_rows
    calls_out = R97_ARTIFACTS / "calls.jsonl"
    preds_out = R97_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r97_pre_gt_lock_v1",
        "round": "phase1_round97",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R97_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
    for aid, by_sid in built_arms.items():
        arm_reports[aid] = {}
        for sp_n, sides in (("DSLR_DEV_6FAM_583gt", ALL_6), ("5fresh_472gt", FRESH_5)) + tuple((sid, (sid,)) for sid in ALL_6):
            sc = _dual_score(by_sid, gt_map, sides, f"{aid}/{sp_n}")
            if sp_n in ("DSLR_DEV_6FAM_583gt", "5fresh_472gt"):
                sc["coco_ap"] = evaluate_coco_ap(by_sid, gt_map, sides, score_key="score")
            arm_reports[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round97", "track": "qwen3_weak_wide_crop7v8", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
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

    prob_shift = _weak_prob_shift_diag(props_607, gt_map, agg_v6_s101, agg_v7, agg_v8)

    boot_counts = {
        "r88_v6_s101": _side_counts_for_boot(built_refs["r88_v6_s101"], gt_map, "r88"),
        "r92_v6s101_v7_8v": _side_counts_for_boot(built_refs["r92_v6s101_v7_8v"], gt_map, "r92_8v"),
        **{aid: _side_counts_for_boot(built_arms[aid], gt_map, aid) for aid in arm_maps},
    }
    paired_stats = {
        "v8_wide_vs_r92_8v": _paired_family_stats(boot_counts["qwen3_r97_v8_wide_rot4"], boot_counts["r92_v6s101_v7_8v"], seed=97),
        "v6s101_v8wide_vs_r92_8v": _paired_family_stats(boot_counts["qwen3_r97_v6s101_v8wide_8v"], boot_counts["r92_v6s101_v7_8v"], seed=97),
        "v6s101_v7_v8wide_vs_r92_8v": _paired_family_stats(boot_counts["qwen3_r97_v6s101_v7_v8wide_12v"], boot_counts["r92_v6s101_v7_8v"], seed=97),
        "v6_3seed_v8wide_vs_r92_8v": _paired_family_stats(boot_counts["qwen3_r97_v6_3seed_v8wide_16v"], boot_counts["r92_v6s101_v7_8v"], seed=97),
        "v6_3seed_v7_v8wide_vs_r92_8v": _paired_family_stats(boot_counts["qwen3_r97_v6_3seed_v7_v8wide_20v"], boot_counts["r92_v6s101_v7_8v"], seed=97),
        "v6s101_v7_v8wide_vs_r88_s101": _paired_family_stats(boot_counts["qwen3_r97_v6s101_v7_v8wide_12v"], boot_counts["r88_v6_s101"], seed=97),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps", m.get("total"))), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r97_q3_s2_weak_mine_meta.json", "qwen3_self_mine_s2_355weak_ic"),
        _mcost(RAW_DIR / "r97_crop7v8_wide_train_meta.json", "qwen3_train_crop7v8_wide_1680_140steps"),
        _mcost(RAW_DIR / "r97_v8_wide_rot4_meta.json", "qwen3_infer_v8_wide_2428views"),
    ]
    _write_csv(R97_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R97_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r97_score_report_v1",
        "round": "phase1_round97",
        "all_dual_scorers_exact": True,
        "arms": arm_reports,
        "ece_6family": ece_6,
        "fp_breakdown_6family": fp_6,
        "refs_matched": ref_reports,
        "refs_ece_6family": ref_ece_6,
        "refs_fp_breakdown_6family": ref_fp_6,
        "weak_prob_shift": prob_shift,
        "paired_family_bootstrap": paired_stats,
        "costs": costs_rows,
    }
    (R97_ARTIFACTS / "phase1_round97_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 97 — `Qwen3-VL-2B` Weak-Class Self-Hard-Mined Wide-Context `Crop7-v8` (`504px, ctx=2.6`)",
        "",
        "| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure/low_iou/wrong` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for lbl, rdict, ev, fpv in [
        ("R88 v6_s101 (ref)", ref_reports["r88_v6_s101"], ref_ece_6["r88_v6_s101"], ref_fp_6["r88_v6_s101"]),
        ("R92 v7 504px (ref)", ref_reports["r92_v7_rot4"], ref_ece_6["r92_v7_rot4"], ref_fp_6["r92_v7_rot4"]),
        ("R92 v6s101+v7 8v (ref)", ref_reports["r92_v6s101_v7_8v"], ref_ece_6["r92_v6s101_v7_8v"], ref_fp_6["r92_v6s101_v7_8v"]),
    ] + [(aid, arm_reports[aid], ece_6[aid], fp_6[aid]) for aid in arm_maps]:
        d6 = rdict["DSLR_DEV_6FAM_583gt"]
        d5 = rdict["5fresh_472gt"]
        lines.append(
            f"| `{lbl}` | **{d6['micro_iou50']['f1']:.4f}** ({d6['micro_iou50']['tp']}/{d6['micro_iou50']['fp']}) | "
            f"**{d5['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
            f"{d6['coco_ap']['micro_AP50']:.4f} | {d6['coco_ap']['macro_mAP50_95']:.4f} | {ev:.4f} | "
            f"{fpv['pure_bg_lt01']}/{fpv['low_iou_01_to_05']}/{fpv['wrong_cls_ge05']} | `{_weak_str(d6)}` |"
        )
    lines.extend(["", "## Weak-Class Probability Shift (`34` Covered GT: `v6 -> v7 -> v8_wide`)", ""])
    for cls, pd in prob_shift.items():
        lines.append(f"- **`{cls}` ({pd['covered_gt']} cov)**: TP `{pd['tp_v6']} -> {pd['tp_v7']} -> {pd['tp_v8']}`, mean `p(true)` `{pd['mean_p_true_v6']} -> {pd['mean_p_true_v7']} -> {pd['mean_p_true_v8']}`, mean `p(ic)` `{pd['mean_p_ic_v6']} -> {pd['mean_p_ic_v8']}`")
    lines.extend(["", "## Paired Family Bootstrap (`N=6`, 10,000 resamples)", ""])
    for pk, pv in paired_stats.items():
        lines.append(f"- `{pk}`: ΔMicro-F1=`{pv['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{pv['win_tie_loss']}`, 95% CI=`{pv['bootstrap_10000_ci95']}`, excludes_zero=`{pv['bootstrap_excludes_zero']}`")
    (R97_ARTIFACTS / "phase1_round97_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    best_macro_aid = max(arm_maps.keys(), key=lambda a: (arm_reports[a]["DSLR_DEV_6FAM_583gt"]["macro_f1"], arm_reports[a]["DSLR_DEV_6FAM_583gt"]["micro_iou50"]["f1"]))
    bm = arm_reports[best_macro_aid]["DSLR_DEV_6FAM_583gt"]
    b_v8 = arm_reports["qwen3_r97_v8_wide_rot4"]["DSLR_DEV_6FAM_583gt"]
    (R97_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **v8_wide_rot4**: Micro-F1={b_v8['micro_iou50']['f1']:.4f}, Macro-F1={b_v8['macro_f1']:.4f}, weak=`{_weak_str(b_v8)}`",
            f"- **best_macro ({best_macro_aid})**: Micro-F1={bm['micro_iou50']['f1']:.4f}, Macro-F1={bm['macro_f1']:.4f}, weak=`{_weak_str(bm)}`",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R97_6FAM v8={b_v8['micro_iou50']['f1']:.4f}/{b_v8['macro_f1']:.4f} best={best_macro_aid}:{bm['micro_iou50']['f1']:.4f}/{bm['macro_f1']:.4f}")
    print("LOCK_AND_SCORE_R97_OK")


if __name__ == "__main__":
    main()
