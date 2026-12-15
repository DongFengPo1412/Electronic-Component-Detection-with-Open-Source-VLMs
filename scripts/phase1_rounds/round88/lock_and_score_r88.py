"""Round 88 Pre-GT Lock & Unified 3-Track Dual-Scorer Evaluation:
- Track A: Score DeepSeek-VL-1.3B Frozen-Vision Multi-Layer Spatial Readout Probe (4 depths x 2 heads + 3 negative controls)
  against sealed_ds_zoom256_gt.json (clearly flagged diagnostic_probe_not_native_detection=True).
- Track B: Score warm-started Crop7-v6 (v6_1v, v6_rot4, v4+v6 blend, v4+v5+v6 triblend) on frozen 607 R83 proposals (583 GT),
  plus full FN/FP Error Decomposition vs R84/R85/R87.
- Track C: Symmetric Qwen2-VL-2B Oracle Upper-Bound & Error Decomposition on frozen 550 Qwen2 proposals (583 GT).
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
from dual_scorers_r68 import cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402
from lock_and_score_r84 import _aggregate_rot4, _build_arm_recs, _dual_score  # noqa: E402
from lock_and_score_r87 import _blend_rot4, _oracle_decomposition  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R74_ZOOM_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\corpus\sealed_ds_zoom256_gt.json")

R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R84_V4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v4_rot4_calls.jsonl")
R84_V5_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v5_rot4_calls.jsonl")

R81_Q2_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_1V_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R85_Q2_ROT3_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\raw\r85_q2_rot3_calls.jsonl")
R81_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213\predictions.jsonl")
R85_PREDS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213\predictions.jsonl")

R88_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213")
R88_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213")
RAW_DIR = R88_CACHE / "raw"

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


def _pearson_r(xs: List[float], ys: List[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 4) if (dx > 0 and dy > 0) else 0.0


def _r2_score(y_true: List[float], y_pred: List[float]) -> float:
    my = sum(y_true) / len(y_true)
    sst = sum((y - my) ** 2 for y in y_true)
    sse = sum((y - yh) ** 2 for y, yh in zip(y_true, y_pred))
    return round(1.0 - (sse / sst), 4) if sst > 0 else 0.0


def _score_ds_probe(probe_doc: Dict[str, Any], gt_by_query: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pid, pinfo in probe_doc["probes"].items():
        ious, cerrs = [], []
        iou25 = iou50 = 0
        gcx_l, pcx_l, gcy_l, pcy_l = [], [], [], []
        pairs: Dict[str, Dict[str, Any]] = {}
        for row in pinfo["preds"]:
            qid = row["query_id"]
            gt = gt_by_query[qid]
            gt_bb = [float(v) for v in gt["bbox_norm1000"]]
            pr_bb = [float(v) for v in row["pred_bbox_2d"]]
            iou = cleanroom_box_iou(gt_bb, pr_bb)
            pcx, pcy = 0.5 * (pr_bb[0] + pr_bb[2]), 0.5 * (pr_bb[1] + pr_bb[3])
            gcx, gcy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
            cerr = math.hypot(pcx - gcx, pcy - gcy)
            ious.append(iou)
            cerrs.append(cerr)
            gcx_l.append(gcx)
            pcx_l.append(pcx)
            gcy_l.append(gcy)
            pcy_l.append(pcy)
            if iou >= 0.25:
                iou25 += 1
            if iou >= 0.50:
                iou50 += 1
            pairs.setdefault(row["pair_id"], {})[row["variant"]] = {"pcx": pcx, "pcy": pcy}

        cxo, cxh_inv, cyo, cyv_inv = [], [], [], []
        for pd in pairs.values():
            if "orig" in pd and "hflip" in pd:
                cxo.append(pd["orig"]["pcx"])
                cxh_inv.append(1000.0 - pd["hflip"]["pcx"])
            if "orig" in pd and "vflip" in pd:
                cyo.append(pd["orig"]["pcy"])
                cyv_inv.append(1000.0 - pd["vflip"]["pcy"])

        out[pid] = {
            "layer": pinfo["layer"],
            "head": pinfo["head"],
            "control": pinfo["control"],
            "n": len(ious),
            "mean_iou": round(sum(ious) / len(ious), 4),
            "iou25_hits": f"{iou25}/{len(ious)}",
            "iou50_hits": f"{iou50}/{len(ious)}",
            "mean_center_err_1000px": round(sum(cerrs) / len(cerrs), 2),
            "r2_cx": _r2_score(gcx_l, pcx_l),
            "r2_cy": _r2_score(gcy_l, pcy_l),
            "pearson_r_cx_hflip": _pearson_r(cxo, cxh_inv),
            "pearson_r_cy_vflip": _pearson_r(cyo, cyv_inv),
        }
    return out


def main() -> None:
    R88_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    preds_dir = R88_ARTIFACTS / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load strictly GT-free predictions & lock BEFORE opening any sealed GT ----
    ds_probe_p = RAW_DIR / "r88_ds_spatial_probe_preds.json"
    ds_probe_doc = json.loads(ds_probe_p.read_text(encoding="utf-8"))

    v4_in = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    props_607 = v4_in["proposals"]
    cids_607 = [p["crop_id"] for p in props_607]

    v4_rows = _read_jsonl(R84_V4_CALLS)
    v5_rows = _read_jsonl(R84_V5_CALLS)
    v6_calls_p = RAW_DIR / "r88_v6_rot4_calls.jsonl"
    v6_rows = _read_jsonl(v6_calls_p)
    assert len(v6_rows) == 2428

    agg_v4 = _aggregate_rot4(v4_rows)
    agg_v5 = _aggregate_rot4(v5_rows)
    agg_v6 = _aggregate_rot4(v6_rows)
    v6_1v = {r["crop_id"]: r for r in v6_rows if r["view"] == "orig"}

    arm_maps = {
        "qwen3_r88_v6_1v": v6_1v,
        "qwen3_r88_v6_rot4": agg_v6,
        "qwen3_r88_v4_v6_blend": _blend_rot4([(agg_v4, 0.5), (agg_v6, 0.5)], cids_607),
        "qwen3_r88_v4_v5_v6_triblend": _blend_rot4([(agg_v4, 1.0 / 3.0), (agg_v5, 1.0 / 3.0), (agg_v6, 1.0 / 3.0)], cids_607),
    }
    built_b: Dict[str, Dict[str, Dict[str, Any]]] = {aid: _build_arm_recs(aid, props_607, cm, min_conf=0.0) for aid, cm in arm_maps.items()}

    lock_files: Dict[str, Path] = {
        "r88_ds_spatial_probe_preds.json": ds_probe_p,
        "r88_v6_rot4_calls.jsonl": v6_calls_p,
    }
    all_pred_rows: List[Dict[str, Any]] = []
    for aid in arm_maps:
        rows = [built_b[aid][sid] for sid in ALL_6_SIDES]
        p = preds_dir / f"{aid}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        lock_files[p.name] = p
        all_pred_rows.extend(rows)

    calls_out = R88_ARTIFACTS / "calls.jsonl"
    preds_out = R88_ARTIFACTS / "predictions.jsonl"
    calls_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v6_rows) + "\n", encoding="utf-8")
    preds_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_rows) + "\n", encoding="utf-8")
    lock_files["calls.jsonl"] = calls_out
    lock_files["predictions.jsonl"] = preds_out

    lock_doc = {
        "schema_version": "r88_pre_gt_lock_v1",
        "round": "phase1_round88",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(v6_rows),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in sorted(lock_files.items())},
    }
    (R88_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # ============== Open sealed GT strictly AFTER pre-GT lock verification ==============
    # Track A: DeepSeek Frozen-Vision Spatial Probe
    sealed_zoom = json.loads(R74_ZOOM_GT.read_text(encoding="utf-8"))["gt_by_query"]
    probe_scores = _score_ds_probe(ds_probe_doc, sealed_zoom)

    # Track B: Qwen3 Crop7-v6 Evaluation + Error Decomposition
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
    track_b_summary: Dict[str, Any] = {}
    ece_stats: Dict[str, Any] = {}
    conf_sweep: Dict[str, List[Dict[str, Any]]] = {}

    for aid in arm_maps:
        track_b_summary[aid] = {}
        for sp_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            sc = _dual_score(built_b[aid], gt_map, sides, f"{aid}/{sp_n}")
            sc["coco_ap"] = evaluate_coco_ap(built_b[aid], gt_map, sides, score_key="score")
            track_b_summary[aid][sp_n] = sc
            m = sc["micro_iou50"]
            results_rows.append({"round": "phase1_round88", "track": "track_b_crop7v6", "split": sp_n, "arm": aid, "gt_total": sc["gt_total"], **m, "macro_f1_6cls": sc["macro_f1"], "micro_AP50": sc["coco_ap"]["micro_AP50"], "dual_match_exact": True})
        ece_stats[aid] = evaluate_ece_10bin(built_b[aid], gt_map, ALL_6_SIDES)
        conf_sweep[aid] = []
        for tau in (0.0, 0.50, 0.70):
            b_tau = _build_arm_recs(aid, props_607, arm_maps[aid], min_conf=tau)
            sc = _dual_score(b_tau, gt_map, ALL_6_SIDES, f"{aid}@tau{tau}")
            conf_sweep[aid].append({"tau": tau, "final_preds": sc["counts"]["final_preds"], **sc["micro_iou50"], "macro_f1": sc["macro_f1"]})

    q3_err_decomp = _oracle_decomposition(
        props_607,
        gt_map,
        arm_preds_by_arm={aid: {sid: built_b[aid][sid]["predictions"] for sid in ALL_6_SIDES} for aid in arm_maps},
        arm_calls_by_arm=arm_maps,
    )

    # Track C: Symmetric Qwen2-VL-2B Oracle Upper-Bound & Error Decomposition (550 proposals)
    q2_props = json.loads(R81_Q2_IN.read_text(encoding="utf-8"))["proposals"]
    assert len(q2_props) == 550
    q2_1v_calls = {r["crop_id"]: r for r in _read_jsonl(R81_Q2_1V_CALLS)}
    q2_rot4_calls = _aggregate_rot4(_read_jsonl(R81_Q2_1V_CALLS) + _read_jsonl(R85_Q2_ROT3_CALLS))

    def _load_preds_filter(p: Path, arm: str) -> Dict[str, List[Dict[str, Any]]]:
        out = {}
        for r in _read_jsonl(p):
            if r["arm"] == arm:
                out[r["sample_id"]] = r["predictions"]
        assert len(out) == 6
        return out

    q2_1v_preds = _load_preds_filter(R81_PREDS, "qwen2_r81_crop7v4")
    q2_rot4_preds = _load_preds_filter(R85_PREDS, "qwen2_r85_rot4_tta")
    q2_oracle_decomp = _oracle_decomposition(
        q2_props,
        gt_map,
        arm_preds_by_arm={"qwen2_r81_crop7v4_1v": q2_1v_preds, "qwen2_r85_rot4_tta": q2_rot4_preds},
        arm_calls_by_arm={"qwen2_r81_crop7v4_1v": q2_1v_calls, "qwen2_r85_rot4_tta": q2_rot4_calls},
    )

    def _mcost(p: Path, phase: str) -> Dict[str, Any]:
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"phase": phase, "calls": m.get("calls", m.get("tiles", m.get("steps"))), "wall_s": m.get("wall_s", m.get("total_infer_s", m.get("train_wall_s"))), "peak_vram_mib": m.get("peak_vram_mib")}

    costs_rows = [
        _mcost(RAW_DIR / "r88_ds_spatial_probe_meta.json", "ds_frozen_vision_probe"),
        _mcost(RAW_DIR / "r88_train_s1_mine_meta.json", "qwen3_train_s1_hard_mine"),
        _mcost(RAW_DIR / "r88_crop7v6_train_meta.json", "qwen3_train_crop7v6"),
        _mcost(RAW_DIR / "r88_v6_rot4_meta.json", "qwen3_infer_v6_rot4"),
    ]
    _write_csv(R88_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R88_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r88_score_report_v1",
        "round": "phase1_round88",
        "all_dual_scorers_exact": True,
        "track_a_deepseek_spatial_probe": {
            "diagnostic_probe_not_native_detection": True,
            "probes": probe_scores,
        },
        "track_b_crop7v6": {
            "splits": track_b_summary,
            "ece_10bin": ece_stats,
            "conf_sweep": conf_sweep,
            "error_decomposition": q3_err_decomp,
        },
        "track_c_qwen2_oracle_decomposition": q2_oracle_decomp,
        "costs": costs_rows,
    }
    (R88_ARTIFACTS / "phase1_round88_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    lines = [
        "# Phase 1 Round 88 — DeepSeek Frozen-Vision Probe, Qwen3 Stage-1 Hard-Mined `Crop7-v6` & Qwen2 Oracle Decomposition",
        "",
        "## 1. Track A: DeepSeek-VL-1.3B Frozen-Vision Multi-Layer Spatial Probe (`Codex §5.3.2`, Diagnostic Probe Only)",
        "",
        "| Probe Layer & Head | Control | Mean IoU | IoU>=0.25 | IoU>=0.50 | `r(cx_hflip)` | `r(cy_vflip)` | R² (`cx/cy`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for pid, pv in probe_scores.items():
        if pv["control"] == "none" or ("post_aligner__ridge" in pid) or ("final_vision_model__ridge" in pid):
            lines.append(f"| `{pid}` | {pv['control']} | {pv['mean_iou']:.4f} | {pv['iou25_hits']} | {pv['iou50_hits']} | {pv['pearson_r_cx_hflip']} | {pv['pearson_r_cy_vflip']} | {pv['r2_cx']}/{pv['r2_cy']} |")

    lines.extend([
        "",
        "## 2. Track B: Warm-Started Real Stage-1 Hard-Mined `Crop7-v6` (`607` Frozen Proposals, `583` GT)",
        "",
        "| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for aid in arm_maps:
        d6 = track_b_summary[aid]["6board_dslr_dev_6fam_583gt"]
        ed = q3_err_decomp["arm_error_decomposition"][aid]
        pc = d6["per_class"]
        wstr = f"{pc['inductor']['tp']}/18, {pc['diode']['tp']}/20, {pc['transistor']['tp']}/6"
        lines.append(f"| `{aid}` | {d6['micro_iou50']['tp']} | {d6['micro_iou50']['fp']} | **{d6['micro_iou50']['f1']:.4f}** | **{d6['macro_f1']:.4f}** | {d6['coco_ap']['micro_AP50']:.4f} | {ece_stats[aid]['ece_10bin']:.4f} | {ed['fp_causes'].get('pure_background_lt01', 0)} | {wstr} |")

    lines.extend([
        "",
        "## 3. Track C: Symmetric Qwen2-VL-2B vs Qwen3-VL-2B Oracle Ceiling (`583 GT`)",
        f"- **Qwen2 (`550` Stage-1 proposals)**: Stage-1 GeomTP = **`{q2_oracle_decomp['stage1_geom_1to1_tp']}/583` (`{q2_oracle_decomp['stage1_geom_recall']*100:.2f}%`)**, Stage-1 Miss = `{q2_oracle_decomp['stage1_miss_count']}`, **Oracle Stage-2 Ceiling = `{q2_oracle_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}`**.",
        f"- **Qwen2 R85 `Rot4-TTA` Error Split (`TP=197, FP=177, FN=386`)**: FN = `{q2_oracle_decomp['arm_error_decomposition']['qwen2_r85_rot4_tta']['fn_causes']}`; FP = `{q2_oracle_decomp['arm_error_decomposition']['qwen2_r85_rot4_tta']['fp_causes']}`.",
    ])
    (R88_ARTIFACTS / "phase1_round88_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_v6 = track_b_summary["qwen3_r88_v6_rot4"]["6board_dslr_dev_6fam_583gt"]
    b_tri = track_b_summary["qwen3_r88_v4_v5_v6_triblend"]["6board_dslr_dev_6fam_583gt"]
    pa = probe_scores["final_vision_model__ridge"]
    pc_sp = probe_scores["final_vision_model__ridge__shuffled_patch"]
    (R88_ARTIFACTS / "handoff.md").write_text(
        "\n".join([
            f"- **ds_probe_final_vis_ridge**: iou={pa['mean_iou']:.4f}, r2_cx={pa['r2_cx']}, r2_cy={pa['r2_cy']}, shuf_patch_iou={pc_sp['mean_iou']:.4f}",
            f"- **v6_rot4**: Micro-F1={b_v6['micro_iou50']['f1']:.4f}, Macro-F1={b_v6['macro_f1']:.4f}, PureBG_FP={q3_err_decomp['arm_error_decomposition']['qwen3_r88_v6_rot4']['fp_causes'].get('pure_background_lt01', 0)}",
            f"- **v4_v5_v6_triblend**: Micro-F1={b_tri['micro_iou50']['f1']:.4f}, Macro-F1={b_tri['macro_f1']:.4f}, ECE={ece_stats['qwen3_r88_v4_v5_v6_triblend']['ece_10bin']:.4f}",
            f"- **qwen2_oracle**: GeomTP={q2_oracle_decomp['stage1_geom_1to1_tp']}/583, Ceiling={q2_oracle_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}",
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"R88_DS_PROBE final_vis_ridge iou={pa['mean_iou']:.4f} r_hflip={pa['pearson_r_cx_hflip']} shuf_patch={pc_sp['mean_iou']:.4f}")
    print(f"R88_CROP7V6 v6_rot4={b_v6['micro_iou50']['f1']:.4f} (Macro={b_v6['macro_f1']:.4f}) | triblend={b_tri['micro_iou50']['f1']:.4f} (Macro={b_tri['macro_f1']:.4f})")
    print(f"R88_Q2_ORACLE GeomTP={q2_oracle_decomp['stage1_geom_1to1_tp']}/583 Ceiling={q2_oracle_decomp['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}")
    print("LOCK_AND_SCORE_R88_OK")


if __name__ == "__main__":
    main()
