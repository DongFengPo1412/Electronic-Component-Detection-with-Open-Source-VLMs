"""Round 92 Step 3a: Pre-GT Lock & Dual-Scorer Evaluation for 504px Crop7-v7 & Clean Dual-Scale Ensembles:
- Arms (all on frozen 607 R83 proposals, 583 GT):
  1) qwen3_r92_v7_1v (orig 504px view)
  2) qwen3_r92_v7_rot4 (Rot4 TTA at 504px unoccluded hard-mined)
  3) qwen3_r92_v6s101_v7_dualscale_8v (0.5 R88 v6_s101 + 0.5 R92 v7, clean hard-mined 8-view)
  4) qwen3_r92_v6_3seed_plus_v7_16v (0.25 each: R88 v6_s101, R90 v6_s202, R90 v6_s303, R92 v7, clean hard-mined 16-view)
- Compares 2x2 Scale x Hard-Mining Factorial against R84 v4/v5, R88 v6_s101, R90 v6_3seed_12v, R90 v6_3seed + old v5_16v
  with dual scorers, 10k paired family bootstrap (N=6), ECE, COCO AP, and 3-bucket Error Decomposition.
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
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _oracle_decomposition, _paired_family_stats  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R84_V4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v4_rot4_calls.jsonl")
R84_V5_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v5_rot4_calls.jsonl")
R87_V4_S202_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\raw\r87_v4_s202_rot4_calls.jsonl")
R87_V4_S303_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\raw\r87_v4_s303_rot4_calls.jsonl")
R88_V6_S101_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\raw\r88_v6_rot4_calls.jsonl")
R90_V6_S202_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213\raw\r90_v6_s202_rot4_calls.jsonl")
R90_V6_S303_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213\raw\r90_v6_s303_rot4_calls.jsonl")

R92_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213")
R92_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round92-20261213")
RAW_DIR = R92_CACHE / "raw"

ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _side_counts(sc_dict: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    return {sid: {k: sc_dict[sid]["micro_iou50"][k] for k in ("tp", "fp", "fn")} for sid in ALL_6_SIDES}


def main() -> None:
    R92_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R92_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load frozen inputs & raw calls (NO GT READ) ==============
    in_doc = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert in_doc.get("gt_included") is False
    props_607 = in_doc["proposals"]
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
    assert len(props_607) == 607
    cids_607 = [p["crop_id"] for p in props_607]

    v7_calls_p = RAW_DIR / "r92_v7_rot4_calls.jsonl"
    v7_rows = _read_jsonl(v7_calls_p)
    assert len(v7_rows) == 2428

    agg_v7 = _aggregate_rot4(v7_rows)
    v7_1v = {r["crop_id"]: r for r in v7_rows if r["view"] == "orig"}
    assert len(v7_1v) == 607

    agg_v6_s101 = _aggregate_rot4(_read_jsonl(R88_V6_S101_CALLS))
    agg_v6_s202 = _aggregate_rot4(_read_jsonl(R90_V6_S202_CALLS))
    agg_v6_s303 = _aggregate_rot4(_read_jsonl(R90_V6_S303_CALLS))
    agg_v4 = _aggregate_rot4(_read_jsonl(R84_V4_CALLS))
    agg_v5 = _aggregate_rot4(_read_jsonl(R84_V5_CALLS))
    agg_v4_s202 = _aggregate_rot4(_read_jsonl(R87_V4_S202_CALLS))
    agg_v4_s303 = _aggregate_rot4(_read_jsonl(R87_V4_S303_CALLS))

    arm_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen3_r92_v7_1v": v7_1v,
        "qwen3_r92_v7_rot4": agg_v7,
        "qwen3_r92_v6s101_v7_dualscale_8v": _blend_rot4([(agg_v6_s101, 0.5), (agg_v7, 0.5)], cids_607),
        "qwen3_r92_v6_3seed_plus_v7_16v": _blend_rot4([(agg_v6_s101, 0.25), (agg_v6_s202, 0.25), (agg_v6_s303, 0.25), (agg_v7, 0.25)], cids_607),
    }
    built_arms = {aid: _build_arm_recs(aid, props_607, cm, min_conf=0.0) for aid, cm in arm_maps.items()}

    lock_files: Dict[str, Path] = {"r92_v7_rot4_calls.jsonl": v7_calls_p}
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_arms[aid][sid] for sid in ALL_6_SIDES]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    calls_out = R92_ARTIFACTS / "calls.jsonl"
    preds_out = R92_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v7_rows) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r92_pre_gt_lock_v1",
        "round": "phase1_round92",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(v7_rows),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R92_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open GT strictly AFTER lock verification ==============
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

    results_rows: List[Dict[str, Any]] = []
    arms_summary: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}

    for aid in arm_maps:
        arms_summary[aid] = {}
        for sp_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(built_arms[aid], gt_map, sides, f"{aid}/{sp_n}")
            sc["coco_ap"] = evaluate_coco_ap(built_arms[aid], gt_map, sides, score_key="score")
            arms_summary[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({
                "round": "phase1_round92", "track": "track_a_v7_dualscale", "split": sp_n, "arm": aid,
                "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"],
                "micro_AP50": sc["coco_ap"]["micro_AP50"], "dual_match_exact": True,
            })
        ece_stats[aid] = evaluate_ece_10bin(built_arms[aid], gt_map, ALL_6_SIDES)
        conf_sweep[aid] = []
        for tau in (0.0, 0.50, 0.70):
            b_tau = _build_arm_recs(aid, props_607, arm_maps[aid], min_conf=tau)
            sc = _dual_score(b_tau, gt_map, ALL_6_SIDES, f"{aid}@tau{tau}")
            conf_sweep[aid].append({"tau": tau, "final_preds": sc["counts"]["final_preds"], **sc["micro_iou50"], "macro_f1": sc["macro_f1"]})

    err_decomp = _oracle_decomposition(
        props_607, gt_map,
        arm_preds_by_arm={aid: {sid: built_arms[aid][sid]["predictions"] for sid in ALL_6_SIDES} for aid in arm_maps},
        arm_calls_by_arm=arm_maps,
    )

    # Matched references on identical scorer
    ref_maps = {
        "r84_v4_s101_rot4": agg_v4,
        "r84_v5_rot4": agg_v5,
        "r88_v6_s101_rot4": agg_v6_s101,
        "r90_v6_3seed_12v": _blend_rot4([(agg_v6_s101, 1.0), (agg_v6_s202, 1.0), (agg_v6_s303, 1.0)], cids_607),
        "r90_v6_3seed_plus_old_v5_16v": _blend_rot4([(agg_v6_s101, 0.25), (agg_v6_s202, 0.25), (agg_v6_s303, 0.25), (agg_v5, 0.25)], cids_607),
        "r87_v4_3seed_plus_v5_16v": _blend_rot4([(agg_v4, 0.25), (agg_v4_s202, 0.25), (agg_v4_s303, 0.25), (agg_v5, 0.25)], cids_607),
    }
    ref_built = {rid: _build_arm_recs(rid, props_607, cm, min_conf=0.0) for rid, cm in ref_maps.items()}
    ref_scores: Dict[str, Dict[str, Any]] = {}
    ref_ece: Dict[str, float] = {}
    for rid in ref_maps:
        ref_scores[rid] = {}
        for sp_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(ref_built[rid], gt_map, sides, f"ref_{rid}/{sp_n}")
            if sp_n in ("5board_fresh_472gt", "6board_dslr_dev_6fam_583gt"):
                sc["coco_ap"] = evaluate_coco_ap(ref_built[rid], gt_map, sides, score_key="score")
            ref_scores[rid][sp_n] = sc
        ref_ece[rid] = evaluate_ece_10bin(ref_built[rid], gt_map, ALL_6_SIDES)["ece_10bin"]
    ref_decomp = _oracle_decomposition(
        props_607, gt_map,
        arm_preds_by_arm={rid: {sid: ref_built[rid][sid]["predictions"] for sid in ALL_6_SIDES} for rid in ref_maps},
        arm_calls_by_arm=ref_maps,
    )["arm_error_decomposition"]

    paired_boot = {
        "r92_v7_rot4_vs_r84_v5_rot4": _paired_family_stats(
            _side_counts(arms_summary["qwen3_r92_v7_rot4"]), _side_counts(ref_scores["r84_v5_rot4"]), seed=92, n_boot=10000,
        ),
        "r92_v6_3seed_v7_16v_vs_r90_v6_3seed_old_v5_16v": _paired_family_stats(
            _side_counts(arms_summary["qwen3_r92_v6_3seed_plus_v7_16v"]), _side_counts(ref_scores["r90_v6_3seed_plus_old_v5_16v"]), seed=92, n_boot=10000,
        ),
        "r92_v6_3seed_v7_16v_vs_r90_v6_3seed_12v": _paired_family_stats(
            _side_counts(arms_summary["qwen3_r92_v6_3seed_plus_v7_16v"]), _side_counts(ref_scores["r90_v6_3seed_12v"]), seed=92, n_boot=10000,
        ),
        "r92_v6s101_v7_8v_vs_r88_v6_s101": _paired_family_stats(
            _side_counts(arms_summary["qwen3_r92_v6s101_v7_dualscale_8v"]), _side_counts(ref_scores["r88_v6_s101_rot4"]), seed=92, n_boot=10000,
        ),
        "r92_v6_3seed_v7_16v_vs_r87_v4_3seed_v5_16v": _paired_family_stats(
            _side_counts(arms_summary["qwen3_r92_v6_3seed_plus_v7_16v"]), _side_counts(ref_scores["r87_v4_3seed_plus_v5_16v"]), seed=92, n_boot=10000,
        ),
    }

    # 2x2 Scale x Hard-Mining Factorial Table
    def _cell(sc_all: Dict[str, Any], ev: float, ed: Dict[str, Any], label: str) -> Dict[str, Any]:
        d6 = sc_all["6board_dslr_dev_6fam_583gt"]
        pc = d6["per_class"]
        return {
            "label": label,
            "tp": d6["micro_iou50"]["tp"], "fp": d6["micro_iou50"]["fp"],
            "micro_f1": d6["micro_iou50"]["f1"], "macro_f1": d6["macro_f1"],
            "micro_ap50": d6["coco_ap"]["micro_AP50"], "ece": ev,
            "pure_bg_fp": ed["fp_causes"].get("pure_background_lt01", 0),
            "weak_tp": {"ind": pc["inductor"]["tp"], "dio": pc["diode"]["tp"], "tra": pc["transistor"]["tp"]},
        }

    factorial_2x2 = {
        "448px_synthetic_r84_v4_s101": _cell(ref_scores["r84_v4_s101_rot4"], ref_ece["r84_v4_s101_rot4"], ref_decomp["r84_v4_s101_rot4"], "R84 v4 448px Synth"),
        "448px_hardmined_r88_v6_s101": _cell(ref_scores["r88_v6_s101_rot4"], ref_ece["r88_v6_s101_rot4"], ref_decomp["r88_v6_s101_rot4"], "R88 v6 448px Hard-Mined"),
        "504px_synthetic_r84_v5": _cell(ref_scores["r84_v5_rot4"], ref_ece["r84_v5_rot4"], ref_decomp["r84_v5_rot4"], "R84 v5 504px Synth"),
        "504px_hardmined_r92_v7": _cell(arms_summary["qwen3_r92_v7_rot4"], ece_stats["qwen3_r92_v7_rot4"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r92_v7_rot4"], "R92 v7 504px Hard-Mined"),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r92_crop7v7_train_meta.json", "qwen3_train_crop7v7"),
        _mcost(RAW_DIR / "r92_v7_rot4_meta.json", "qwen3_infer_v7_rot4"),
    ]
    _write_csv(R92_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R92_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r92_score_report_v1",
        "round": "phase1_round92",
        "all_dual_scorers_exact": True,
        "arms": arms_summary,
        "ece_10bin": ece_stats,
        "conf_sweep": conf_sweep,
        "error_decomposition": err_decomp,
        "factorial_2x2": factorial_2x2,
        "paired_family_bootstrap_10k": paired_boot,
        "costs": costs_rows,
    }
    (R92_ARTIFACTS / "phase1_round92_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 92 — `Qwen3` Real Stage-1 Hard-Mined `504px` Unoccluded `Crop7-v7` & Clean Dual-Scale Ensembles",
        "",
        "## 1. 2×2 Scale × Hard-Mining Factorial & Clean Dual-Scale Ensembles (`DSLR_DEV_6FAM`, `583 GT`)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    show_arms = [
        ("r84_v5_rot4 (504px synth ref)", ref_scores["r84_v5_rot4"], ref_ece["r84_v5_rot4"], ref_decomp["r84_v5_rot4"]),
        ("qwen3_r92_v7_1v (504px hard-mined)", arms_summary["qwen3_r92_v7_1v"], ece_stats["qwen3_r92_v7_1v"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r92_v7_1v"]),
        ("qwen3_r92_v7_rot4 (504px hard-mined)", arms_summary["qwen3_r92_v7_rot4"], ece_stats["qwen3_r92_v7_rot4"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r92_v7_rot4"]),
        ("r88_v6_s101_rot4 (448px hard-mined ref)", ref_scores["r88_v6_s101_rot4"], ref_ece["r88_v6_s101_rot4"], ref_decomp["r88_v6_s101_rot4"]),
        ("qwen3_r92_v6s101_v7_dualscale_8v", arms_summary["qwen3_r92_v6s101_v7_dualscale_8v"], ece_stats["qwen3_r92_v6s101_v7_dualscale_8v"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r92_v6s101_v7_dualscale_8v"]),
        ("qwen3_r92_v6_3seed_plus_v7_16v", arms_summary["qwen3_r92_v6_3seed_plus_v7_16v"], ece_stats["qwen3_r92_v6_3seed_plus_v7_16v"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r92_v6_3seed_plus_v7_16v"]),
    ]
    for lbl, sc_all, ev, ed in show_arms:
        d6 = sc_all["6board_dslr_dev_6fam_583gt"]
        d5 = sc_all["5board_fresh_472gt"]
        pc = d6["per_class"]
        pbg = ed["fp_causes"].get("pure_background_lt01", 0)
        wstr = f"{pc['inductor']['tp']}/18, {pc['diode']['tp']}/20, {pc['transistor']['tp']}/6"
        lines.append(
            f"| `{lbl}` | {d6['micro_iou50']['tp']} | {d6['micro_iou50']['fp']} | **{d6['micro_iou50']['f1']:.4f}** | "
            f"{d5['micro_iou50']['f1']:.4f} | **{d6['macro_f1']:.4f}** | {d6['coco_ap']['micro_AP50']:.4f} | {ev:.4f} | {pbg} | {wstr} |"
        )

    lines.extend(["", "## 2. 10,000-Resample Paired Family Bootstrap (`N=6`)"])
    for bk, bv in paired_boot.items():
        lines.append(f"- **`{bk}`**: `delta={bv['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bv['win_tie_loss']}`, `LOO=[{bv['loo_min_delta']:+.4f}, {bv['loo_max_delta']:+.4f}]`, `95% CI={bv['bootstrap_10000_ci95']}` (`excludes_zero={bv['bootstrap_excludes_zero']}`).")
    (R92_ARTIFACTS / "phase1_round92_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_v7 = arms_summary["qwen3_r92_v7_rot4"]["6board_dslr_dev_6fam_583gt"]
    b_8v = arms_summary["qwen3_r92_v6s101_v7_dualscale_8v"]["6board_dslr_dev_6fam_583gt"]
    b_16v = arms_summary["qwen3_r92_v6_3seed_plus_v7_16v"]["6board_dslr_dev_6fam_583gt"]
    bt_v7 = paired_boot["r92_v7_rot4_vs_r84_v5_rot4"]
    bt_16 = paired_boot["r92_v6_3seed_v7_16v_vs_r90_v6_3seed_old_v5_16v"]
    (R92_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **v7_rot4 (504px hard-mined)**: Micro-F1={b_v7['micro_iou50']['f1']:.4f}, Macro-F1={b_v7['macro_f1']:.4f}, vs_v5={bt_v7['pooled_delta_micro_f1']:+.4f} CI95={bt_v7['bootstrap_10000_ci95']}",
            f"- **v6s101_v7_dualscale_8v**: Micro-F1={b_8v['micro_iou50']['f1']:.4f}, Macro-F1={b_8v['macro_f1']:.4f}",
            f"- **v6_3seed_v7_16v**: Micro-F1={b_16v['micro_iou50']['f1']:.4f}, Macro-F1={b_16v['macro_f1']:.4f}, vs_old16v={bt_16['pooled_delta_micro_f1']:+.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R92_V7 rot4={b_v7['micro_iou50']['f1']:.4f} 8v={b_8v['micro_iou50']['f1']:.4f} 16v={b_16v['micro_iou50']['f1']:.4f}")
    print("LOCK_AND_SCORE_R92_OK")


if __name__ == "__main__":
    main()
