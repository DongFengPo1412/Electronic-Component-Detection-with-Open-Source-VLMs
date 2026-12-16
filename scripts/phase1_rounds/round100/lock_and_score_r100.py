"""Round 100 Step 3a: Pre-GT Lock & Dual-Scorer Evaluation for Qwen3-VL-2B Crop7-v8 Wide
3-Seed Reproducibility (s97 / s202 / s303) & 24/28-View Dual-Context Saturation Audit (583 GT, 5-fresh 472 GT).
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
from dual_scorers_r68 import file_sha256  # noqa: E402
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
R97_V8_S97_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213\raw\r97_v8_wide_rot4_calls.jsonl")

R100_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round100-20261213")
R100_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213")
RAW_DIR = R100_CACHE / "raw"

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
    R100_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R100_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load GT-free inputs & raw calls and Pre-GT Lock ==============
    in_doc = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert in_doc.get("gt_included") is False
    props_607 = in_doc["proposals"]
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
    assert len(props_607) == 607
    cids_607 = [p["crop_id"] for p in props_607]

    s202_p = RAW_DIR / "r100_v8_s202_rot4_calls.jsonl"
    s303_p = RAW_DIR / "r100_v8_s303_rot4_calls.jsonl"
    s202_rows = _read_jsonl(s202_p)
    s303_rows = _read_jsonl(s303_p)
    assert len(s202_rows) == 2428 and len(s303_rows) == 2428

    agg_v8_97 = _aggregate_rot4(_read_jsonl(R97_V8_S97_CALLS))
    agg_v8_202 = _aggregate_rot4(s202_rows)
    agg_v8_303 = _aggregate_rot4(s303_rows)

    agg_v6_101 = _aggregate_rot4(_read_jsonl(R88_V6_S101_CALLS))
    agg_v6_202 = _aggregate_rot4(_read_jsonl(R90_V6_S202_CALLS))
    agg_v6_303 = _aggregate_rot4(_read_jsonl(R90_V6_S303_CALLS))
    agg_v7 = _aggregate_rot4(_read_jsonl(R92_V7_CALLS))

    arm_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen3_r100_v8_s202_rot4": agg_v8_202,
        "qwen3_r100_v8_s303_rot4": agg_v8_303,
        "qwen3_r100_pair2_v6s202_v8s202_8v": _blend_rot4([(agg_v6_202, 0.5), (agg_v8_202, 0.5)], cids_607),
        "qwen3_r100_pair3_v6s303_v8s303_8v": _blend_rot4([(agg_v6_303, 0.5), (agg_v8_303, 0.5)], cids_607),
        "qwen3_r100_v8_3seed_12v": _blend_rot4([(agg_v8_97, 1.0), (agg_v8_202, 1.0), (agg_v8_303, 1.0)], cids_607),
        "qwen3_r100_v6_3seed_v8_3seed_24v": _blend_rot4(
            [(agg_v6_101, 1.0), (agg_v6_202, 1.0), (agg_v6_303, 1.0), (agg_v8_97, 1.0), (agg_v8_202, 1.0), (agg_v8_303, 1.0)],
            cids_607,
        ),
        "qwen3_r100_v6_3seed_v7_v8_3seed_28v": _blend_rot4(
            [(agg_v6_101, 1.0), (agg_v6_202, 1.0), (agg_v6_303, 1.0), (agg_v7, 1.0), (agg_v8_97, 1.0), (agg_v8_202, 1.0), (agg_v8_303, 1.0)],
            cids_607,
        ),
    }
    ref_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "ref_r97_v8_s97_rot4": agg_v8_97,
        "ref_r97_pair1_v6s101_v8s97_8v": _blend_rot4([(agg_v6_101, 0.5), (agg_v8_97, 0.5)], cids_607),
        "ref_r88_v6_s101": agg_v6_101,
        "ref_r90_v6_s202": agg_v6_202,
        "ref_r90_v6_s303": agg_v6_303,
        "ref_r90_v6_3seed_12v": _blend_rot4([(agg_v6_101, 1.0), (agg_v6_202, 1.0), (agg_v6_303, 1.0)], cids_607),
        "ref_r92_v6_3seed_v7_16v": _blend_rot4([(agg_v6_101, 1.0), (agg_v6_202, 1.0), (agg_v6_303, 1.0), (agg_v7, 1.0)], cids_607),
    }
    built_arms = {aid: _build_arm_recs(aid, props_607, cm, min_conf=0.0) for aid, cm in arm_maps.items()}
    built_refs = {rid: _build_arm_recs(rid, props_607, cm, min_conf=0.0) for rid, cm in ref_maps.items()}

    lock_files: Dict[str, Path] = {"r100_v8_s202_rot4_calls.jsonl": s202_p, "r100_v8_s303_rot4_calls.jsonl": s303_p}
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_arms[aid][sid] for sid in ALL_6]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    all_new_calls = s202_rows + s303_rows
    calls_out = R100_ARTIFACTS / "calls.jsonl"
    preds_out = R100_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r100_pre_gt_lock_v1", "round": "phase1_round100",
        "gt_read_during_inference": False, "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R100_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
            results_rows.append({"round": "phase1_round100", "track": "qwen3_v8wide_3seed", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "dual_match_exact": True})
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

    # 3-seed summary stats
    v8_3 = [ref_reports["ref_r97_v8_s97_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen3_r100_v8_s202_rot4"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen3_r100_v8_s303_rot4"]["DSLR_DEV_6FAM_583gt"]]
    v8_3_5f = [ref_reports["ref_r97_v8_s97_rot4"]["5fresh_472gt"], arm_reports["qwen3_r100_v8_s202_rot4"]["5fresh_472gt"], arm_reports["qwen3_r100_v8_s303_rot4"]["5fresh_472gt"]]
    pair_3 = [ref_reports["ref_r97_pair1_v6s101_v8s97_8v"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen3_r100_pair2_v6s202_v8s202_8v"]["DSLR_DEV_6FAM_583gt"], arm_reports["qwen3_r100_pair3_v6s303_v8s303_8v"]["DSLR_DEV_6FAM_583gt"]]
    v6_3 = [ref_reports["ref_r88_v6_s101"]["DSLR_DEV_6FAM_583gt"], ref_reports["ref_r90_v6_s202"]["DSLR_DEV_6FAM_583gt"], ref_reports["ref_r90_v6_s303"]["DSLR_DEV_6FAM_583gt"]]

    seed_summary = {
        "v8_standalone_3seed": {
            "micro_f1": _mean_std([x["micro_iou50"]["f1"] for x in v8_3]),
            "5fresh_micro_f1": _mean_std([x["micro_iou50"]["f1"] for x in v8_3_5f]),
            "macro_f1": _mean_std([x["macro_f1"] for x in v8_3]),
            "ap50": _mean_std([x["coco_ap"]["micro_AP50"] for x in v8_3]),
        },
        "paired_v6_plus_v8_8v_3seed": {
            "micro_f1": _mean_std([x["micro_iou50"]["f1"] for x in pair_3]),
            "macro_f1": _mean_std([x["macro_f1"] for x in pair_3]),
            "ap50": _mean_std([x["coco_ap"]["micro_AP50"] for x in pair_3]),
            "paired_gain_over_v6_micro": _mean_std([p["micro_iou50"]["f1"] - v["micro_iou50"]["f1"] for p, v in zip(pair_3, v6_3)]),
            "paired_gain_over_v6_macro": _mean_std([p["macro_f1"] - v["macro_f1"] for p, v in zip(pair_3, v6_3)]),
            "all_3_pairs_beat_v6_both": all(p["micro_iou50"]["f1"] > v["micro_iou50"]["f1"] and p["macro_f1"] > v["macro_f1"] for p, v in zip(pair_3, v6_3)),
        },
    }

    boot_counts = {
        "r90_v6_3seed_12v": _side_counts_for_boot(built_refs["ref_r90_v6_3seed_12v"], gt_map, "r90_12v"),
        "r92_v6_3seed_v7_16v": _side_counts_for_boot(built_refs["ref_r92_v6_3seed_v7_16v"], gt_map, "r92_16v"),
        "r97_pair1_8v": _side_counts_for_boot(built_refs["ref_r97_pair1_v6s101_v8s97_8v"], gt_map, "r97_8v"),
        "r100_v8_3seed_12v": _side_counts_for_boot(built_arms["qwen3_r100_v8_3seed_12v"], gt_map, "r100_v8_12v"),
        "r100_24v": _side_counts_for_boot(built_arms["qwen3_r100_v6_3seed_v8_3seed_24v"], gt_map, "r100_24v"),
        "r100_28v": _side_counts_for_boot(built_arms["qwen3_r100_v6_3seed_v7_v8_3seed_28v"], gt_map, "r100_28v"),
    }
    paired_stats = {
        "r100_24v_vs_r90_12v": _paired_family_stats(boot_counts["r100_24v"], boot_counts["r90_v6_3seed_12v"], seed=100),
        "r100_24v_vs_r92_16v": _paired_family_stats(boot_counts["r100_24v"], boot_counts["r92_v6_3seed_v7_16v"], seed=100),
        "r100_24v_vs_r97_8v": _paired_family_stats(boot_counts["r100_24v"], boot_counts["r97_pair1_8v"], seed=100),
        "r100_28v_vs_r92_16v": _paired_family_stats(boot_counts["r100_28v"], boot_counts["r92_v6_3seed_v7_16v"], seed=100),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r100_crop7v8_s202_train_meta.json", "qwen3_train_crop7v8_s202"),
        _mcost(RAW_DIR / "r100_v8_s202_rot4_meta.json", "qwen3_infer_v8_s202_2428views"),
        _mcost(RAW_DIR / "r100_crop7v8_s303_train_meta.json", "qwen3_train_crop7v8_s303"),
        _mcost(RAW_DIR / "r100_v8_s303_rot4_meta.json", "qwen3_infer_v8_s303_2428views"),
    ]
    _write_csv(R100_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R100_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r100_score_report_v1", "round": "phase1_round100", "all_dual_scorers_exact": True,
        "arms": arm_reports, "ece_6family": ece_6, "fp_breakdown_6family": fp_6,
        "refs_matched": ref_reports, "refs_ece_6family": ref_ece_6, "refs_fp_breakdown_6family": ref_fp_6,
        "seed_summary": seed_summary, "paired_family_bootstrap": paired_stats, "costs": costs_rows,
    }
    (R100_ARTIFACTS / "phase1_round100_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 100 — `Qwen3-VL-2B` `Crop7-v8 Wide` 3-Seed Reproducibility & 24-View Saturation Audit",
        "",
        "| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure/low_iou/wrong` | Weak (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for lbl, rdict, ev, fpv in [
        ("R90 v6_3seed_12v (ref)", ref_reports["ref_r90_v6_3seed_12v"], ref_ece_6["ref_r90_v6_3seed_12v"], ref_fp_6["ref_r90_v6_3seed_12v"]),
        ("R92 v6_3seed+v7_16v (ref)", ref_reports["ref_r92_v6_3seed_v7_16v"], ref_ece_6["ref_r92_v6_3seed_v7_16v"], ref_fp_6["ref_r92_v6_3seed_v7_16v"]),
        ("R97 v8_s97_rot4 (seed1)", ref_reports["ref_r97_v8_s97_rot4"], ref_ece_6["ref_r97_v8_s97_rot4"], ref_fp_6["ref_r97_v8_s97_rot4"]),
        ("R97 pair1 v6s101+v8s97 (seed1)", ref_reports["ref_r97_pair1_v6s101_v8s97_8v"], ref_ece_6["ref_r97_pair1_v6s101_v8s97_8v"], ref_fp_6["ref_r97_pair1_v6s101_v8s97_8v"]),
    ] + [(aid, arm_reports[aid], ece_6[aid], fp_6[aid]) for aid in arm_maps]:
        d6 = rdict["DSLR_DEV_6FAM_583gt"]
        d5 = rdict["5fresh_472gt"]
        lines.append(
            f"| `{lbl}` | **{d6['micro_iou50']['f1']:.4f}** ({d6['micro_iou50']['tp']}/{d6['micro_iou50']['fp']}) | "
            f"**{d5['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
            f"{d6['coco_ap']['micro_AP50']:.4f} | {d6['coco_ap']['macro_mAP50_95']:.4f} | {ev:.4f} | "
            f"{fpv['pure_bg_lt01']}/{fpv['low_iou_01_to_05']}/{fpv['wrong_cls_ge05']} | `{_weak_str(d6)}` |"
        )
    s8, sp = seed_summary["v8_standalone_3seed"], seed_summary["paired_v6_plus_v8_8v_3seed"]
    lines.extend([
        "", "## 3-Seed Mean ± Std (`s97 / s202 / s303`, `DSLR_DEV_6FAM 583 GT`)",
        f"- **Standalone `v8_wide Rot4`**: Micro=`{s8['micro_f1']['mean']:.4f} ± {s8['micro_f1']['std']:.4f}`, 5-fresh=`{s8['5fresh_micro_f1']['mean']:.4f} ± {s8['5fresh_micro_f1']['std']:.4f}`, Macro=`{s8['macro_f1']['mean']:.4f} ± {s8['macro_f1']['std']:.4f}`, AP50=`{s8['ap50']['mean']:.4f} ± {s8['ap50']['std']:.4f}`",
        f"- **Matched `v6 + v8 8-view` (3 pairs)**: Micro=`{sp['micro_f1']['mean']:.4f} ± {sp['micro_f1']['std']:.4f}`, Macro=`{sp['macro_f1']['mean']:.4f} ± {sp['macro_f1']['std']:.4f}`, paired gain over `v6`: ΔMicro=`{sp['paired_gain_over_v6_micro']['mean']:+.4f} ± {sp['paired_gain_over_v6_micro']['std']:.4f}`, ΔMacro=`{sp['paired_gain_over_v6_macro']['mean']:+.4f} ± {sp['paired_gain_over_v6_macro']['std']:.4f}`, `3/3` beat `v6` on both? `{sp['all_3_pairs_beat_v6_both']}`",
        "", "## Paired Family Bootstrap (`N=6`, 10,000 resamples)",
    ])
    for pk, pv in paired_stats.items():
        lines.append(f"- `{pk}`: ΔMicro-F1=`{pv['pooled_delta_micro_f1']:+.4f}`, win/tie/loss=`{pv['win_tie_loss']}`, 95% CI=`{pv['bootstrap_10000_ci95']}`, excludes_zero=`{pv['bootstrap_excludes_zero']}`")
    (R100_ARTIFACTS / "phase1_round100_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b24 = arm_reports["qwen3_r100_v6_3seed_v8_3seed_24v"]["DSLR_DEV_6FAM_583gt"]
    b28 = arm_reports["qwen3_r100_v6_3seed_v7_v8_3seed_28v"]["DSLR_DEV_6FAM_583gt"]
    (R100_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **v8_3seed_mean**: Micro={s8['micro_f1']['mean']:.4f}±{s8['micro_f1']['std']:.4f}, Macro={s8['macro_f1']['mean']:.4f}±{s8['macro_f1']['std']:.4f}",
            f"- **pair_8v_3seed_mean**: Micro={sp['micro_f1']['mean']:.4f}±{sp['micro_f1']['std']:.4f}, Macro={sp['macro_f1']['mean']:.4f}±{sp['macro_f1']['std']:.4f}",
            f"- **r100_24v**: Micro={b24['micro_iou50']['f1']:.4f}, Macro={b24['macro_f1']:.4f}, ECE={ece_6['qwen3_r100_v6_3seed_v8_3seed_24v']:.4f}",
            f"- **r100_28v**: Micro={b28['micro_iou50']['f1']:.4f}, Macro={b28['macro_f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R100_3SEED v8_macro={s8['macro_f1']['mean']:.4f}±{s8['macro_f1']['std']:.4f} 24v={b24['micro_iou50']['f1']:.4f}/{b24['macro_f1']:.4f} 28v={b28['micro_iou50']['f1']:.4f}/{b28['macro_f1']:.4f}")
    print("LOCK_AND_SCORE_R100_OK")


if __name__ == "__main__":
    main()
