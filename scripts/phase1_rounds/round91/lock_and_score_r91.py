"""Round 91 Step 4a: Pre-GT Lock & Dual-Scorer Evaluation for Qwen2-VL-2B Crop7-v6:
- Reconstruct & Pre-GT lock 3 arms over frozen 550 Stage-1 proposals (R81):
  1) qwen2_r91_v6_1v (orig view)
  2) qwen2_r91_v6_rot4 (Rot4 TTA)
  3) qwen2_r91_v4_v6_blend (0.5 R81+R85 v4 rot4 + 0.5 R91 v6 rot4)
- Compare against matched R81 v4 1v (0.4118) and R85 v4 rot4 (0.4117) on DSLR_DEV_6FAM (583 GT) & 5-fresh (472 GT),
  compute 10k paired family bootstrap (N=6), 3-bucket FP decomposition, ECE, COCO AP,
  and a Cross-Model Hard-Mining Mechanism Transfer Table (Qwen3 vs Qwen2).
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
R81_Q2_550_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")

R84_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213\phase1_round84_score_report.json")
R88_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\phase1_round88_score_report.json")
R90_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213\phase1_round90_score_report.json")

R91_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213")
R91_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213")
RAW_DIR = R91_CACHE / "raw"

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
    R91_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R91_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ============== Step 1: Reconstruct & Lock BEFORE loading ANY GT ==============
    q2_in = json.loads(R81_Q2_550_IN.read_text(encoding="utf-8"))
    assert q2_in.get("gt_included") is False
    props_550 = q2_in["proposals"]
    assert len(props_550) == 550
    for p in props_550:
        assert_not_sealed_board(p["board_id"])
    cids_550 = [p["crop_id"] for p in props_550]

    v6_calls_p = RAW_DIR / "r91_q2_v6_rot4_calls.jsonl"
    v6_rows = _read_jsonl(v6_calls_p)
    assert len(v6_rows) == 2200

    v4_1v_rows = _read_jsonl(R81_Q2_1V_CALLS)
    v4_rot3_rows = _read_jsonl(R85_Q2_ROT3_CALLS)
    assert len(v4_1v_rows) == 550 and len(v4_rot3_rows) == 1650

    agg_v4 = _aggregate_rot4(v4_1v_rows + v4_rot3_rows)
    agg_v6 = _aggregate_rot4(v6_rows)
    v6_1v = {r["crop_id"]: r for r in v6_rows if r["view"] == "orig"}
    v4_1v = {r["crop_id"]: r for r in v4_1v_rows}
    assert len(v6_1v) == 550 and len(v4_1v) == 550

    arm_maps: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen2_r91_v6_1v": v6_1v,
        "qwen2_r91_v6_rot4": agg_v6,
        "qwen2_r91_v4_v6_blend": _blend_rot4([(agg_v4, 0.5), (agg_v6, 0.5)], cids_550),
    }
    built_arms: Dict[str, Dict[str, Dict[str, Any]]] = {
        aid: _build_arm_recs(aid, props_550, cm, min_conf=0.0) for aid, cm in arm_maps.items()
    }

    lock_files: Dict[str, Path] = {"r91_q2_v6_rot4_calls.jsonl": v6_calls_p}
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_arms[aid][sid] for sid in ALL_6_SIDES]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    calls_out = R91_ARTIFACTS / "calls.jsonl"
    preds_out = R91_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v6_rows) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r91_pre_gt_lock_v1",
        "round": "phase1_round91",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(v6_rows),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R91_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
                "round": "phase1_round91", "track": "track_a_q2_v6", "split": sp_n, "arm": aid,
                "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"],
                "micro_AP50": sc["coco_ap"]["micro_AP50"], "dual_match_exact": True,
            })
        ece_stats[aid] = evaluate_ece_10bin(built_arms[aid], gt_map, ALL_6_SIDES)
        conf_sweep[aid] = []
        for tau in (0.0, 0.50, 0.70):
            b_tau = _build_arm_recs(aid, props_550, arm_maps[aid], min_conf=tau)
            sc = _dual_score(b_tau, gt_map, ALL_6_SIDES, f"{aid}@tau{tau}")
            conf_sweep[aid].append({"tau": tau, "final_preds": sc["counts"]["final_preds"], **sc["micro_iou50"], "macro_f1": sc["macro_f1"]})

    q2_err_decomp = _oracle_decomposition(
        props_550, gt_map,
        arm_preds_by_arm={aid: {sid: built_arms[aid][sid]["predictions"] for sid in ALL_6_SIDES} for aid in arm_maps},
        arm_calls_by_arm=arm_maps,
    )

    # Matched R81 1v & R85 rot4 refs on identical scorer
    ref_maps = {"qwen2_r81_v4_1v_ref": v4_1v, "qwen2_r85_v4_rot4_ref": agg_v4}
    ref_built = {rid: _build_arm_recs(rid, props_550, cm, min_conf=0.0) for rid, cm in ref_maps.items()}
    ref_scores: Dict[str, Dict[str, Any]] = {}
    ref_ece: Dict[str, float] = {}
    for rid in ref_maps:
        ref_scores[rid] = {}
        for sp_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(ref_built[rid], gt_map, sides, f"{rid}/{sp_n}")
            if sp_n in ("5board_fresh_472gt", "6board_dslr_dev_6fam_583gt"):
                sc["coco_ap"] = evaluate_coco_ap(ref_built[rid], gt_map, sides, score_key="score")
            ref_scores[rid][sp_n] = sc
        ref_ece[rid] = evaluate_ece_10bin(ref_built[rid], gt_map, ALL_6_SIDES)["ece_10bin"]
    ref_decomp = _oracle_decomposition(
        props_550, gt_map,
        arm_preds_by_arm={rid: {sid: ref_built[rid][sid]["predictions"] for sid in ALL_6_SIDES} for rid in ref_maps},
        arm_calls_by_arm=ref_maps,
    )["arm_error_decomposition"]

    paired_boot = {
        "qwen2_r91_v6_rot4_vs_r85_v4_rot4": _paired_family_stats(
            _side_counts(arms_summary["qwen2_r91_v6_rot4"]),
            _side_counts(ref_scores["qwen2_r85_v4_rot4_ref"]), seed=91, n_boot=10000,
        ),
        "qwen2_r91_v4_v6_blend_vs_r85_v4_rot4": _paired_family_stats(
            _side_counts(arms_summary["qwen2_r91_v4_v6_blend"]),
            _side_counts(ref_scores["qwen2_r85_v4_rot4_ref"]), seed=91, n_boot=10000,
        ),
    }

    # Cross-Model Hard-Mining Mechanism Transfer Table (Qwen3 R84->R88/R90 vs Qwen2 R85->R91)
    r88 = json.loads(R88_REPORT.read_text(encoding="utf-8"))
    r90 = json.loads(R90_REPORT.read_text(encoding="utf-8"))
    q3_v4_s101 = r90["matched_ref_summary"]["r84_v4_s101_rot4"]
    q3_v6_s101_d6 = r88["track_b_crop7v6"]["splits"]["qwen3_r88_v6_rot4"]["6board_dslr_dev_6fam_583gt"]
    q3_v6_s101_ed = r88["track_b_crop7v6"]["error_decomposition"]["arm_error_decomposition"]["qwen3_r88_v6_rot4"]
    q3_v6_s101_ece = r88["track_b_crop7v6"]["ece_10bin"]["qwen3_r88_v6_rot4"]["ece_10bin"]
    q3_v6_mean = r90["three_seed_v6_reproducibility"]["summary"]

    q2_v4_d6 = ref_scores["qwen2_r85_v4_rot4_ref"]["6board_dslr_dev_6fam_583gt"]
    q2_v4_ed = ref_decomp["qwen2_r85_v4_rot4_ref"]
    q2_v6_d6 = arms_summary["qwen2_r91_v6_rot4"]["6board_dslr_dev_6fam_583gt"]
    q2_v6_ed = q2_err_decomp["arm_error_decomposition"]["qwen2_r91_v6_rot4"]
    q2_v6_ece = ece_stats["qwen2_r91_v6_rot4"]["ece_10bin"]

    transfer_table = {
        "qwen3_s101_v4_to_v6": {
            "v4_f1": q3_v4_s101["f1_6fam"],
            "v6_f1": q3_v6_s101_d6["micro_iou50"]["f1"],
            "delta_f1": round(q3_v6_s101_d6["micro_iou50"]["f1"] - q3_v4_s101["f1_6fam"], 6),
            "v6_3seed_paired_delta": q3_v6_mean["delta_f1_vs_matched_v4"]["mean"],
            "v6_ece": q3_v6_s101_ece,
            "v6_pure_bg_fp": q3_v6_s101_ed["fp_causes"].get("pure_background_lt01", 0),
        },
        "qwen2_v4_to_v6": {
            "v4_f1": q2_v4_d6["micro_iou50"]["f1"],
            "v6_f1": q2_v6_d6["micro_iou50"]["f1"],
            "delta_f1": round(q2_v6_d6["micro_iou50"]["f1"] - q2_v4_d6["micro_iou50"]["f1"], 6),
            "v4_macro_f1": q2_v4_d6["macro_f1"],
            "v6_macro_f1": q2_v6_d6["macro_f1"],
            "v4_ece": ref_ece["qwen2_r85_v4_rot4_ref"],
            "v6_ece": q2_v6_ece,
            "v4_pure_bg_fp": q2_v4_ed["fp_causes"].get("pure_background_lt01", 0),
            "v6_pure_bg_fp": q2_v6_ed["fp_causes"].get("pure_background_lt01", 0),
            "v4_low_iou_fp": q2_v4_ed["fp_causes"].get("low_iou_01_to_05", 0),
            "v6_low_iou_fp": q2_v6_ed["fp_causes"].get("low_iou_01_to_05", 0),
            "stage1_oracle_ceiling": q2_err_decomp["oracle_stage2_f1_ceiling_at_frozen_proposals"],
        },
    }

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("tiles", m.get("steps"))), "wall_s": m.get("total_infer_s", m.get("train_wall_s")), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r91_q2_train_s1_mine_meta.json", "qwen2_train_s1_hard_mine"),
        _mcost(RAW_DIR / "r91_q2_crop7v6_train_meta.json", "qwen2_train_crop7v6"),
        _mcost(RAW_DIR / "r91_q2_v6_rot4_meta.json", "qwen2_infer_v6_rot4"),
    ]
    _write_csv(R91_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R91_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r91_score_report_v1",
        "round": "phase1_round91",
        "all_dual_scorers_exact": True,
        "arms": arms_summary,
        "ece_10bin": ece_stats,
        "conf_sweep": conf_sweep,
        "error_decomposition": q2_err_decomp,
        "matched_refs": {
            rid: {"f1_6fam": ref_scores[rid]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"], "macro_f1": ref_scores[rid]["6board_dslr_dev_6fam_583gt"]["macro_f1"], "ece_10bin": ref_ece[rid], "err_decomp": ref_decomp[rid]}
            for rid in ref_maps
        },
        "paired_family_bootstrap_10k": paired_boot,
        "cross_model_transfer": transfer_table,
        "costs": costs_rows,
    }
    (R91_ARTIFACTS / "phase1_round91_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    lines = [
        "# Phase 1 Round 91 — Symmetric `Qwen2-VL-2B` Real Stage-1 Hard-Mined `Crop7-v6` & Cross-Model Transfer",
        "",
        "## 1. `Qwen2-VL-2B` `Crop7-v6` vs `Crop7-v4` (`DSLR_DEV_6FAM`, `583 GT` / `550` Frozen Proposals)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | AP50 | ECE | Pure-BG / Low-IoU FP | `ind/dio/tra` TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    show_list = [
        ("qwen2_r85_v4_rot4 (ref)", ref_scores["qwen2_r85_v4_rot4_ref"], ref_ece["qwen2_r85_v4_rot4_ref"], ref_decomp["qwen2_r85_v4_rot4_ref"]),
        ("qwen2_r91_v6_1v", arms_summary["qwen2_r91_v6_1v"], ece_stats["qwen2_r91_v6_1v"]["ece_10bin"], q2_err_decomp["arm_error_decomposition"]["qwen2_r91_v6_1v"]),
        ("qwen2_r91_v6_rot4", arms_summary["qwen2_r91_v6_rot4"], q2_v6_ece, q2_v6_ed),
        ("qwen2_r91_v4_v6_blend", arms_summary["qwen2_r91_v4_v6_blend"], ece_stats["qwen2_r91_v4_v6_blend"]["ece_10bin"], q2_err_decomp["arm_error_decomposition"]["qwen2_r91_v4_v6_blend"]),
    ]
    for lbl, sc_all, ev, ed in show_list:
        d6 = sc_all["6board_dslr_dev_6fam_583gt"]
        d5 = sc_all["5board_fresh_472gt"]
        pc = d6["per_class"]
        pbg = ed["fp_causes"].get("pure_background_lt01", 0)
        liou = ed["fp_causes"].get("low_iou_01_to_05", 0)
        wstr = f"{pc['inductor']['tp']}/18, {pc['diode']['tp']}/20, {pc['transistor']['tp']}/6"
        lines.append(
            f"| `{lbl}` | {d6['micro_iou50']['tp']} | {d6['micro_iou50']['fp']} | **{d6['micro_iou50']['f1']:.4f}** | "
            f"{d5['micro_iou50']['f1']:.4f} | **{d6['macro_f1']:.4f}** | {d6['coco_ap']['micro_AP50']:.4f} | {ev:.4f} | {pbg} / {liou} | {wstr} |"
        )

    bt_v6 = paired_boot["qwen2_r91_v6_rot4_vs_r85_v4_rot4"]
    bt_bl = paired_boot["qwen2_r91_v4_v6_blend_vs_r85_v4_rot4"]
    lines.extend([
        "",
        "## 2. 10k Paired Family Bootstrap & Cross-Model Hard-Mining Mechanism Transfer",
        f"- **`qwen2_r91_v6_rot4` vs `R85 v4_rot4`**: `delta={bt_v6['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bt_v6['win_tie_loss']}`, `95% CI={bt_v6['bootstrap_10000_ci95']}` (`excludes_zero={bt_v6['bootstrap_excludes_zero']}`).",
        f"- **`qwen2_r91_v4_v6_blend` vs `R85 v4_rot4`**: `delta={bt_bl['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bt_bl['win_tie_loss']}`, `95% CI={bt_bl['bootstrap_10000_ci95']}` (`excludes_zero={bt_bl['bootstrap_excludes_zero']}`).",
        f"- **Cross-Model Transfer (`v4 -> v6`)**: Qwen3 `s101` (`0.7624 -> 0.7982`, `Δ=+0.0358`, 3-seed mean `+0.0335`, ECE `0.1435 -> 0.0215`) vs Qwen2 (`{q2_v4_d6['micro_iou50']['f1']:.4f} -> {q2_v6_d6['micro_iou50']['f1']:.4f}`, `Δ={transfer_table['qwen2_v4_to_v6']['delta_f1']:+.4f}`, ECE `{ref_ece['qwen2_r85_v4_rot4_ref']:.4f} -> {q2_v6_ece:.4f}`, Stage-1 Oracle Ceiling `{q2_err_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}`).",
    ])
    (R91_ARTIFACTS / "phase1_round91_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (R91_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **q2_v6_rot4**: Micro-F1={q2_v6_d6['micro_iou50']['f1']:.4f}, Macro-F1={q2_v6_d6['macro_f1']:.4f}, ECE={q2_v6_ece:.4f}, vs_R85={bt_v6['pooled_delta_micro_f1']:+.4f} CI95={bt_v6['bootstrap_10000_ci95']}",
            f"- **q2_v6_fp_split**: pure_bg={q2_v6_ed['fp_causes'].get('pure_background_lt01',0)} (was {q2_v4_ed['fp_causes'].get('pure_background_lt01',0)}), low_iou={q2_v6_ed['fp_causes'].get('low_iou_01_to_05',0)} (was {q2_v4_ed['fp_causes'].get('low_iou_01_to_05',0)})",
            f"- **q2_v4_v6_blend**: Micro-F1={arms_summary['qwen2_r91_v4_v6_blend']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f}, vs_R85={bt_bl['pooled_delta_micro_f1']:+.4f}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"R91_Q2_V6 rot4={q2_v6_d6['micro_iou50']['f1']:.4f} blend={arms_summary['qwen2_r91_v4_v6_blend']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f} vs_R85={bt_v6['pooled_delta_micro_f1']:+.4f}")
    print("LOCK_AND_SCORE_R91_OK")


if __name__ == "__main__":
    main()
