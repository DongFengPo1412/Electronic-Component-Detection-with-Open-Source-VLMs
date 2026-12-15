"""Round 90 Pre-GT Lock & Dual-Scorer Evaluation:
- Reconstruct & Pre-GT lock 6 Qwen3 Crop7-v6 arms on frozen 607 R83 proposals (583 GT):
  1) qwen3_r90_v6_s202_1v
  2) qwen3_r90_v6_s202_rot4
  3) qwen3_r90_v6_s303_1v
  4) qwen3_r90_v6_s303_rot4
  5) qwen3_r90_v6_3seed_rot4_ens (12-view: s101 [R88] + s202 + s303)
  6) qwen3_r90_v6_3seed_plus_v5_ens (16-view: 3-seed v6 [12v] + R84 v5 [4v])
- Compute 3-seed mean +/- sample std, matched v6-v4 paired deltas, 10k paired family bootstrap CIs,
  ECE, COCO AP, threshold sweep, and Oracle Error Decomposition.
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
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS, R84_SCRIPTS, R87_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _oracle_decomposition, _paired_family_stats  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R83_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213\predictions.jsonl")

R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R84_V4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v4_rot4_calls.jsonl")
R84_V5_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v5_rot4_calls.jsonl")
R87_V4_S202_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\raw\r87_v4_s202_rot4_calls.jsonl")
R87_V4_S303_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\raw\r87_v4_s303_rot4_calls.jsonl")
R87_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213\predictions.jsonl")
R88_V6_S101_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\raw\r88_v6_rot4_calls.jsonl")

R90_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213")
R90_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213")
RAW_DIR = R90_CACHE / "raw"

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


def _mean_std(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(mu, 6), "sample_std": round(sd, 6), "values": [round(v, 6) for v in vals]}


def main() -> None:
    R90_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R90_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Load frozen inputs & raw model outputs (NO GT READ) ==============
    in_doc = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert in_doc.get("gt_included") is False and len(in_doc["views"]) == 2428
    props_607 = in_doc["proposals"]
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
    assert len(props_607) == 607
    cids_607 = [p["crop_id"] for p in props_607]

    s202_calls_p = RAW_DIR / "r90_v6_s202_rot4_calls.jsonl"
    s303_calls_p = RAW_DIR / "r90_v6_s303_rot4_calls.jsonl"
    s101_rows = _read_jsonl(R88_V6_S101_CALLS)
    s202_rows = _read_jsonl(s202_calls_p)
    s303_rows = _read_jsonl(s303_calls_p)
    v5_rows = _read_jsonl(R84_V5_CALLS)
    assert len(s101_rows) == 2428 and len(s202_rows) == 2428 and len(s303_rows) == 2428 and len(v5_rows) == 2428

    agg_s101 = _aggregate_rot4(s101_rows)
    agg_s202 = _aggregate_rot4(s202_rows)
    agg_s303 = _aggregate_rot4(s303_rows)
    agg_v5 = _aggregate_rot4(v5_rows)

    s202_1v = {r["crop_id"]: r for r in s202_rows if r["view"] == "orig"}
    s303_1v = {r["crop_id"]: r for r in s303_rows if r["view"] == "orig"}
    ens_3seed = _blend_rot4([(agg_s101, 1.0), (agg_s202, 1.0), (agg_s303, 1.0)], cids_607)
    ens_3seed_v5 = _blend_rot4([(agg_s101, 0.25), (agg_s202, 0.25), (agg_s303, 0.25), (agg_v5, 0.25)], cids_607)

    arm_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen3_r90_v6_s202_1v": s202_1v,
        "qwen3_r90_v6_s202_rot4": agg_s202,
        "qwen3_r90_v6_s303_1v": s303_1v,
        "qwen3_r90_v6_s303_rot4": agg_s303,
        "qwen3_r90_v6_3seed_rot4_ens": ens_3seed,
        "qwen3_r90_v6_3seed_plus_v5_ens": ens_3seed_v5,
    }
    built_arms: Dict[str, Dict[str, Dict[str, Any]]] = {
        aid: _build_arm_recs(aid, props_607, cm, min_conf=0.0) for aid, cm in arm_maps.items()
    }

    lock_files: Dict[str, Path] = {
        "r90_v6_s202_rot4_calls.jsonl": s202_calls_p,
        "r90_v6_s303_rot4_calls.jsonl": s303_calls_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_arms[aid][sid] for sid in ALL_6_SIDES]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    calls_out = R90_ARTIFACTS / "calls.jsonl"
    preds_out = R90_ARTIFACTS / "predictions.jsonl"
    all_new_calls = s202_rows + s303_rows
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_new_calls) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r90_pre_gt_lock_v1",
        "round": "phase1_round90",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "new_calls_locked": len(all_new_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R90_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Step 2: Open sealed GT strictly AFTER pre-GT lock verification ==============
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
                "round": "phase1_round90", "track": "track_a_v6_3seed", "split": sp_n, "arm": aid,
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

    # ============== Step 3: Matched v4 & R88 s101 v6 evaluation on identical scorer ==============
    agg_v4_s101 = _aggregate_rot4(_read_jsonl(R84_V4_CALLS))
    agg_v4_s202 = _aggregate_rot4(_read_jsonl(R87_V4_S202_CALLS))
    agg_v4_s303 = _aggregate_rot4(_read_jsonl(R87_V4_S303_CALLS))
    v4_ens_3seed = _blend_rot4([(agg_v4_s101, 1.0), (agg_v4_s202, 1.0), (agg_v4_s303, 1.0)], cids_607)
    v4_ens_3seed_v5 = _blend_rot4([(agg_v4_s101, 0.25), (agg_v4_s202, 0.25), (agg_v4_s303, 0.25), (agg_v5, 0.25)], cids_607)

    ref_maps = {
        "r88_v6_s101_rot4": agg_s101,
        "r84_v4_s101_rot4": agg_v4_s101,
        "r87_v4_s202_rot4": agg_v4_s202,
        "r87_v4_s303_rot4": agg_v4_s303,
        "r87_v4_3seed_rot4_ens": v4_ens_3seed,
        "r87_v4_3seed_plus_v5_ens": v4_ens_3seed_v5,
    }
    ref_built: Dict[str, Dict[str, Dict[str, Any]]] = {rid: _build_arm_recs(rid, props_607, cm, min_conf=0.0) for rid, cm in ref_maps.items()}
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

    # R83 NF4 1v for paired family comparison
    r83_by_side = {r["sample_id"]: r for r in _read_jsonl(R83_PREDS) if r.get("sample_id") in ALL_6_SIDES}
    r83_scores = {sid: _dual_score(r83_by_side, gt_map, (sid,), f"r83/{sid}")["micro_iou50"] for sid in ALL_6_SIDES}

    def _side_counts_from_summary(sc_dict: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
        return {sid: {k: sc_dict[sid]["micro_iou50"][k] for k in ("tp", "fp", "fn")} for sid in ALL_6_SIDES}

    # Assemble 3-seed v6 summary + seed-matched paired delta vs v4
    v6_seed_records = [
        ("s101", 101, ref_scores["r88_v6_s101_rot4"], ref_ece["r88_v6_s101_rot4"], ref_decomp["r88_v6_s101_rot4"],
         ref_scores["r84_v4_s101_rot4"], ref_ece["r84_v4_s101_rot4"], ref_decomp["r84_v4_s101_rot4"]),
        ("s202", 202, arms_summary["qwen3_r90_v6_s202_rot4"], ece_stats["qwen3_r90_v6_s202_rot4"]["ece_10bin"],
         err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s202_rot4"],
         ref_scores["r87_v4_s202_rot4"], ref_ece["r87_v4_s202_rot4"], ref_decomp["r87_v4_s202_rot4"]),
        ("s303", 303, arms_summary["qwen3_r90_v6_s303_rot4"], ece_stats["qwen3_r90_v6_s303_rot4"]["ece_10bin"],
         err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s303_rot4"],
         ref_scores["r87_v4_s303_rot4"], ref_ece["r87_v4_s303_rot4"], ref_decomp["r87_v4_s303_rot4"]),
    ]

    per_seed_rows = []
    for tag, s_num, v6_sc, v6_ece, v6_ed, v4_sc, v4_ece, v4_ed in v6_seed_records:
        d6 = v6_sc["6board_dslr_dev_6fam_583gt"]
        d5 = v6_sc["5board_fresh_472gt"]
        v4_d6 = v4_sc["6board_dslr_dev_6fam_583gt"]
        pc = d6["per_class"]
        v6_pbg = v6_ed["fp_causes"].get("pure_background_lt01", 0)
        v4_pbg = v4_ed["fp_causes"].get("pure_background_lt01", 0)
        per_seed_rows.append({
            "seed_tag": tag, "seed": s_num,
            "v6_tp": d6["micro_iou50"]["tp"], "v6_fp": d6["micro_iou50"]["fp"],
            "v6_f1_6fam": d6["micro_iou50"]["f1"], "v6_f1_5fresh": d5["micro_iou50"]["f1"],
            "v6_macro_f1": d6["macro_f1"], "v6_micro_ap50": d6["coco_ap"]["micro_AP50"],
            "v6_macro_map50_95": d6["coco_ap"]["macro_mAP50_95"], "v6_ece": v6_ece,
            "v6_pure_bg_fp": v6_pbg,
            "v6_weak_tp": {"inductor": pc["inductor"]["tp"], "diode": pc["diode"]["tp"], "transistor": pc["transistor"]["tp"]},
            "v4_f1_6fam": v4_d6["micro_iou50"]["f1"], "v4_macro_f1": v4_d6["macro_f1"],
            "v4_ece": v4_ece, "v4_pure_bg_fp": v4_pbg,
            "delta_f1_vs_v4": round(d6["micro_iou50"]["f1"] - v4_d6["micro_iou50"]["f1"], 6),
            "delta_macro_vs_v4": round(d6["macro_f1"] - v4_d6["macro_f1"], 6),
            "delta_pure_bg_fp": v6_pbg - v4_pbg,
            "pure_bg_fp_reduction_pct": round(100.0 * (v4_pbg - v6_pbg) / max(1, v4_pbg), 2),
        })

    summary_3seed_v6 = {
        "f1_6fam": _mean_std([r["v6_f1_6fam"] for r in per_seed_rows]),
        "f1_5fresh": _mean_std([r["v6_f1_5fresh"] for r in per_seed_rows]),
        "macro_f1": _mean_std([r["v6_macro_f1"] for r in per_seed_rows]),
        "micro_ap50": _mean_std([r["v6_micro_ap50"] for r in per_seed_rows]),
        "macro_map50_95": _mean_std([r["v6_macro_map50_95"] for r in per_seed_rows]),
        "ece": _mean_std([r["v6_ece"] for r in per_seed_rows]),
        "fp": _mean_std([float(r["v6_fp"]) for r in per_seed_rows]),
        "pure_bg_fp": _mean_std([float(r["v6_pure_bg_fp"]) for r in per_seed_rows]),
        "delta_f1_vs_matched_v4": _mean_std([r["delta_f1_vs_v4"] for r in per_seed_rows]),
        "delta_macro_vs_matched_v4": _mean_std([r["delta_macro_vs_v4"] for r in per_seed_rows]),
        "all_3_seeds_beat_v4_by_015": all(r["delta_f1_vs_v4"] > 0.015 for r in per_seed_rows),
        "all_3_seeds_cut_pure_bg_40pct": all(r["pure_bg_fp_reduction_pct"] >= 40.0 for r in per_seed_rows),
        "all_3_seeds_ece_lt_008": all(r["v6_ece"] < 0.08 for r in per_seed_rows),
    }

    paired_boot = {
        "r90_v6_3seed_ens_vs_r87_v4_3seed_ens": _paired_family_stats(
            _side_counts_from_summary(arms_summary["qwen3_r90_v6_3seed_rot4_ens"]),
            _side_counts_from_summary(ref_scores["r87_v4_3seed_rot4_ens"]), seed=90, n_boot=10000,
        ),
        "r90_v6_3seed_plus_v5_vs_r87_v4_3seed_plus_v5": _paired_family_stats(
            _side_counts_from_summary(arms_summary["qwen3_r90_v6_3seed_plus_v5_ens"]),
            _side_counts_from_summary(ref_scores["r87_v4_3seed_plus_v5_ens"]), seed=90, n_boot=10000,
        ),
        "r90_v6_3seed_ens_vs_r83_nf4_1v": _paired_family_stats(
            _side_counts_from_summary(arms_summary["qwen3_r90_v6_3seed_rot4_ens"]),
            r83_scores, seed=90, n_boot=10000,
        ),
        "r90_v6_3seed_ens_vs_r88_s101_v6_rot4": _paired_family_stats(
            _side_counts_from_summary(arms_summary["qwen3_r90_v6_3seed_rot4_ens"]),
            _side_counts_from_summary(ref_scores["r88_v6_s101_rot4"]), seed=90, n_boot=10000,
        ),
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("steps")), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r90_crop7v6_s202_train_meta.json", "qwen3_train_crop7v6_s202"),
        _mcost(RAW_DIR / "r90_v6_s202_rot4_meta.json", "qwen3_infer_v6_s202_rot4"),
        _mcost(RAW_DIR / "r90_crop7v6_s303_train_meta.json", "qwen3_train_crop7v6_s303"),
        _mcost(RAW_DIR / "r90_v6_s303_rot4_meta.json", "qwen3_infer_v6_s303_rot4"),
    ]
    _write_csv(R90_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R90_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r90_score_report_v1",
        "round": "phase1_round90",
        "all_dual_scorers_exact": True,
        "arms": arms_summary,
        "ece_10bin": ece_stats,
        "conf_sweep": conf_sweep,
        "error_decomposition": err_decomp,
        "three_seed_v6_reproducibility": {"per_seed": per_seed_rows, "summary": summary_3seed_v6},
        "matched_ref_summary": {
            rid: {
                "f1_6fam": ref_scores[rid]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
                "macro_f1": ref_scores[rid]["6board_dslr_dev_6fam_583gt"]["macro_f1"],
                "ece_10bin": ref_ece[rid],
            }
            for rid in ref_maps
        },
        "paired_family_bootstrap_10k": paired_boot,
        "costs": costs_rows,
    }
    (R90_ARTIFACTS / "phase1_round90_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary & Handoff Markdown
    lines = [
        "# Phase 1 Round 90 — Qwen3 `Crop7-v6` 3-Seed Reproducibility, 12/16-View Ensembles & Saturation Audit",
        "",
        "## 1. Per-Seed & Ensemble Performance (`DSLR_DEV_6FAM`, `583 GT` / `607` Frozen Proposals)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | Micro-AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    all_rows_to_show = [
        ("qwen3_r88_v6_s101_rot4 (ref)", ref_scores["r88_v6_s101_rot4"], ref_ece["r88_v6_s101_rot4"], ref_decomp["r88_v6_s101_rot4"]),
        ("qwen3_r90_v6_s202_1v", arms_summary["qwen3_r90_v6_s202_1v"], ece_stats["qwen3_r90_v6_s202_1v"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s202_1v"]),
        ("qwen3_r90_v6_s202_rot4", arms_summary["qwen3_r90_v6_s202_rot4"], ece_stats["qwen3_r90_v6_s202_rot4"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s202_rot4"]),
        ("qwen3_r90_v6_s303_1v", arms_summary["qwen3_r90_v6_s303_1v"], ece_stats["qwen3_r90_v6_s303_1v"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s303_1v"]),
        ("qwen3_r90_v6_s303_rot4", arms_summary["qwen3_r90_v6_s303_rot4"], ece_stats["qwen3_r90_v6_s303_rot4"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_s303_rot4"]),
        ("qwen3_r90_v6_3seed_rot4_ens", arms_summary["qwen3_r90_v6_3seed_rot4_ens"], ece_stats["qwen3_r90_v6_3seed_rot4_ens"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_3seed_rot4_ens"]),
        ("qwen3_r90_v6_3seed_plus_v5_ens", arms_summary["qwen3_r90_v6_3seed_plus_v5_ens"], ece_stats["qwen3_r90_v6_3seed_plus_v5_ens"]["ece_10bin"], err_decomp["arm_error_decomposition"]["qwen3_r90_v6_3seed_plus_v5_ens"]),
    ]
    for label, sc_all, ece_v, ed in all_rows_to_show:
        d6 = sc_all["6board_dslr_dev_6fam_583gt"]
        d5 = sc_all["5board_fresh_472gt"]
        pc = d6["per_class"]
        pbg = ed["fp_causes"].get("pure_background_lt01", 0)
        wstr = f"{pc['inductor']['tp']}/18, {pc['diode']['tp']}/20, {pc['transistor']['tp']}/6"
        lines.append(
            f"| `{label}` | {d6['micro_iou50']['tp']} | {d6['micro_iou50']['fp']} | **{d6['micro_iou50']['f1']:.4f}** | "
            f"{d5['micro_iou50']['f1']:.4f} | **{d6['macro_f1']:.4f}** | {d6['coco_ap']['micro_AP50']:.4f} | {ece_v:.4f} | {pbg} | {wstr} |"
        )

    lines.extend([
        "",
        "## 2. 3-Seed Reproducibility & Seed-Matched `v6 - v4` Deltas",
        f"- **3-Seed `Crop7-v6 Rot4` (`s101/s202/s303`)**: `Micro-F1 = {summary_3seed_v6['f1_6fam']['mean']:.4f} +/- {summary_3seed_v6['f1_6fam']['sample_std']:.4f}`, "
        f"`5-fresh = {summary_3seed_v6['f1_5fresh']['mean']:.4f} +/- {summary_3seed_v6['f1_5fresh']['sample_std']:.4f}`, "
        f"`Macro-F1 = {summary_3seed_v6['macro_f1']['mean']:.4f} +/- {summary_3seed_v6['macro_f1']['sample_std']:.4f}`, "
        f"`Micro-AP50 = {summary_3seed_v6['micro_ap50']['mean']:.4f} +/- {summary_3seed_v6['micro_ap50']['sample_std']:.4f}`, "
        f"`ECE = {summary_3seed_v6['ece']['mean']:.4f} +/- {summary_3seed_v6['ece']['sample_std']:.4f}`.",
        f"- **Matched Paired Gain (`v6 - v4` across 3 seeds)**: `Delta Micro-F1 = {summary_3seed_v6['delta_f1_vs_matched_v4']['mean']:+.4f} +/- {summary_3seed_v6['delta_f1_vs_matched_v4']['sample_std']:.4f}` (`values={summary_3seed_v6['delta_f1_vs_matched_v4']['values']}`), `H1 checks`: `beat>0.015={summary_3seed_v6['all_3_seeds_beat_v4_by_015']}`, `pure_bg_cut>=40%={summary_3seed_v6['all_3_seeds_cut_pure_bg_40pct']}`, `ece<0.08={summary_3seed_v6['all_3_seeds_ece_lt_008']}`.",
        "",
        "## 3. 10,000-Resample Paired Family Bootstrap (`N=6` Families)",
    ])
    for bk, bv in paired_boot.items():
        lines.append(
            f"- **`{bk}`**: `delta={bv['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bv['win_tie_loss']}`, "
            f"`LOO=[{bv['loo_min_delta']:+.4f}, {bv['loo_max_delta']:+.4f}]`, `95% CI={bv['bootstrap_10000_ci95']}` (`excludes_zero={bv['bootstrap_excludes_zero']}`)."
        )

    (R90_ARTIFACTS / "phase1_round90_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b12 = arms_summary["qwen3_r90_v6_3seed_rot4_ens"]["6board_dslr_dev_6fam_583gt"]
    b16 = arms_summary["qwen3_r90_v6_3seed_plus_v5_ens"]["6board_dslr_dev_6fam_583gt"]
    bt_12 = paired_boot["r90_v6_3seed_ens_vs_r87_v4_3seed_ens"]
    (R90_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **v6_3seed_mean**: Micro-F1={summary_3seed_v6['f1_6fam']['mean']:.4f}+/-{summary_3seed_v6['f1_6fam']['sample_std']:.4f}, Macro-F1={summary_3seed_v6['macro_f1']['mean']:.4f}, ECE={summary_3seed_v6['ece']['mean']:.4f}",
            f"- **v6_matched_gain_vs_v4**: {summary_3seed_v6['delta_f1_vs_matched_v4']['mean']:+.4f} values={summary_3seed_v6['delta_f1_vs_matched_v4']['values']}",
            f"- **v6_3seed_12v_ens**: Micro-F1={b12['micro_iou50']['f1']:.4f}, Macro-F1={b12['macro_f1']:.4f}, vs_R87_v4_ens={bt_12['pooled_delta_micro_f1']:+.4f} CI95={bt_12['bootstrap_10000_ci95']} excl0={bt_12['bootstrap_excludes_zero']}",
            f"- **v6_3seed_v5_16v_ens**: Micro-F1={b16['micro_iou50']['f1']:.4f}, Macro-F1={b16['macro_f1']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )

    print(
        f"R90_V6_3SEED mean={summary_3seed_v6['f1_6fam']['mean']:.4f} std={summary_3seed_v6['f1_6fam']['sample_std']:.4f} "
        f"s202={arms_summary['qwen3_r90_v6_s202_rot4']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f} "
        f"s303={arms_summary['qwen3_r90_v6_s303_rot4']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f}"
    )
    print(f"R90_V6_ENSEMBLES 12v={b12['micro_iou50']['f1']:.4f} 16v={b16['micro_iou50']['f1']:.4f} vs_r87_delta={bt_12['pooled_delta_micro_f1']:+.4f} excl0={bt_12['bootstrap_excludes_zero']}")
    print("LOCK_AND_SCORE_R90_OK")


if __name__ == "__main__":
    main()
