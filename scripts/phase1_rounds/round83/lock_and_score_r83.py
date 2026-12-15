"""Round 83 Pre-GT Lock & Full 6-Family Dual-Scorer Evaluation:
Combines 5 fresh boards (R83 NF4-LLM+BF16-Vis S1-b4 + S2-b8, 471 tiles) + frozen R82 s20_front (35 tiles)
into unified 6-board arm qwen3_r83_nf4llm_bf16vis_b4_b8 (506 tiles, 583 GT).
Computes Dual-Scorer IoU=0.50/0.75, COCO AP50/AP75/mAP50-95, ECE, confidence sweep, and exact 6-board speedup.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R81_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R81_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402
from lock_and_score_r81 import evaluate_coco_ap, evaluate_ece_10bin  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R75_S20_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_infer_meta.json")
R77_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\raw")
R80_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round80-20261213\r80_summary.json")
R81_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213\phase1_round81_score_report.json")
R82_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213")

R83_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round83-20261213")
R83_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213")
RAW_DIR = R83_CACHE / "raw"
INPUTS_DIR = R83_CACHE / "inputs"

FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
CONF_TAUS = (0.0, 0.30, 0.50, 0.70, 0.85, 0.95)


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _build_side_records(
    arm_id: str,
    sides: Tuple[str, ...],
    props: List[Dict[str, Any]],
    calls_by_cid: Dict[str, Dict[str, Any]],
    *,
    min_conf: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        by_side[p["side_id"]].append(p)
    out: Dict[str, Dict[str, Any]] = {}
    for sid in sides:
        s_props = by_side[sid]
        kept, dropped_bg, parse_fail, relabeled, dropped_conf = [], 0, 0, 0, 0
        for idx, p in enumerate(s_props):
            c = calls_by_cid[p["crop_id"]]
            lbl = c["pred_label"]
            if lbl == "background":
                dropped_bg += 1
                continue
            if lbl not in CANONICAL_SIX:
                parse_fail += 1
                continue
            p_pred = float(c.get("p_pred_7", 1.0))
            if p_pred < min_conf:
                dropped_conf += 1
                continue
            if lbl != p["orig_label"]:
                relabeled += 1
            kept.append(
                {
                    "label": lbl,
                    "bbox": p["bbox"],
                    "score": p_pred,
                    "p_pred_7": p_pred,
                    "p_fg_7": float(c.get("p_fg_7", 1.0)),
                    "orig_label": p["orig_label"],
                    "crop_id": p["crop_id"],
                    "prop_idx": idx,
                }
            )
        post_nms = same_class_nms(kept, iou_thresh=0.50)
        out[sid] = {
            "arm": arm_id,
            "sample_id": sid,
            "board_id": sid.split("_")[0],
            "min_conf": min_conf,
            "input_proposals": len(s_props),
            "dropped_background": dropped_bg,
            "dropped_conf": dropped_conf,
            "parse_fail": parse_fail,
            "relabeled": relabeled,
            "post_nms_count": len(post_nms),
            "predictions": post_nms,
        }
    return out


def _dual_score(arm_recs: Dict[str, Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]], sides: Tuple[str, ...], tag: str) -> Dict[str, Any]:
    recs = []
    tot_in = tot_drop = tot_relab = tot_out = tot_dconf = 0
    for sid in sides:
        pr = arm_recs[sid]
        tot_in += pr["input_proposals"]
        tot_drop += pr["dropped_background"]
        tot_dconf += pr["dropped_conf"]
        tot_relab += pr["relabeled"]
        tot_out += pr["post_nms_count"]
        recs.append(
            {
                "case_id": sid,
                "query_kind": "six_class",
                "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in pr["predictions"]],
                "unauthorized_boxes": [],
                "truncated": False,
                "duplicate_count": 0,
            }
        )
    sc = score_records_dual(recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
    assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {tag}"
    return {
        "gt_total": sc["gt_total"],
        "micro_iou50": sc["engine_b_cleanroom"],
        "macro_f1": sc["macro_f1"],
        "iou75": sc["iou75"],
        "geom_1to1_tp": sc["geom_1to1_tp"],
        "per_class": sc["per_class"],
        "dual_match_exact": sc["dual_match_exact"],
        "counts": {
            "input_proposals": tot_in,
            "dropped_bg": tot_drop,
            "dropped_conf": tot_dconf,
            "relabeled": tot_relab,
            "final_preds": tot_out,
        },
    }


def main() -> None:
    R83_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    proto = json.loads((R83_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))

    # Verify frozen R82 s20_front SHAs match protocol
    for k in ("r82_s20_nf4_b4_s1_calls", "r82_s20_nf4_b4_s2_calls", "r82_s20_nf4_b4_s2_inputs"):
        info = proto["frozen_inputs"][k]
        assert file_sha256(Path(info["path"])) == info["sha256"]

    r83_s2_in = json.loads((INPUTS_DIR / "r83_5board_nf4b4_s2_inputs_only.json").read_text(encoding="utf-8"))
    r82_s2_in = json.loads(Path(proto["frozen_inputs"]["r82_s20_nf4_b4_s2_inputs"]["path"]).read_text(encoding="utf-8"))
    assert r83_s2_in.get("gt_included") is False and r82_s2_in.get("gt_included") is False
    all_props = r83_s2_in["proposals"] + r82_s2_in["proposals"]

    r83_s2_calls_p = RAW_DIR / "r83_5board_nf4b4_s2_calls.jsonl"
    r82_s2_calls_p = Path(proto["frozen_inputs"]["r82_s20_nf4_b4_s2_calls"]["path"])
    r83_s2_calls = _read_jsonl(r83_s2_calls_p)
    r82_s2_calls = _read_jsonl(r82_s2_calls_p)
    all_s2_calls = r83_s2_calls + r82_s2_calls
    assert len(all_s2_calls) == len(all_props)

    s1_files = [RAW_DIR / f"r83_nf4b4_s1_{sid}_calls.jsonl" for sid in FRESH_SIDES] + [Path(proto["frozen_inputs"]["r82_s20_nf4_b4_s1_calls"]["path"])]
    all_s1_calls = []
    for fp in s1_files:
        all_s1_calls.extend(_read_jsonl(fp))
    assert len(all_s1_calls) == 506, f"Expected 506 S1 tile calls, got {len(all_s1_calls)}"

    arm_id = "qwen3_r83_nf4llm_bf16vis_b4_b8"
    calls_by_cid = {c["crop_id"]: c for c in all_s2_calls}
    built_base = _build_side_records(arm_id, ALL_6_SIDES, all_props, calls_by_cid, min_conf=0.0)

    calls_out = R83_ARTIFACTS / "calls.jsonl"
    preds_out = R83_ARTIFACTS / "predictions.jsonl"
    all_raw_calls = all_s1_calls + all_s2_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_raw_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for sid in ALL_6_SIDES:
            f.write(json.dumps(built_base[sid], ensure_ascii=False) + "\n")

    lock_files = {
        "r83_5board_nf4b4_s2_calls.jsonl": r83_s2_calls_p,
        "r82_s20_nf4_b4_s2_calls.jsonl": r82_s2_calls_p,
        "calls.jsonl": calls_out,
        "predictions.jsonl": preds_out,
        **{fp.name: fp for fp in s1_files},
    }
    lock_doc = {
        "schema_version": "r83_pre_gt_lock_v1",
        "round": "phase1_round83",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_raw_calls),
        "artifacts": {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in lock_files.items()},
    }
    (R83_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock verification
    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    w6_entries = w6_raw.values() if isinstance(w6_raw, dict) else w6_raw
    gt_map: Dict[str, Dict[str, Any]] = {}
    for b in w6_entries:
        assert_not_sealed_board(b["board_id"])
        gt_map[b["side_id"]] = {
            "width": b["image_w"],
            "height": b["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in b["annotations"]],
            "ignore": [],
        }

    results_rows: List[Dict[str, Any]] = []
    splits_summary: Dict[str, Any] = {}
    for split_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
        sc = _dual_score(built_base, gt_map, sides, split_n)
        ap = evaluate_coco_ap(built_base, gt_map, sides, score_key="score")
        sc["coco_ap"] = ap
        splits_summary[split_n] = sc
        m = sc["micro_iou50"]
        results_rows.append(
            {
                "round": "phase1_round83",
                "split": split_n,
                "arm": arm_id,
                "gt_total": sc["gt_total"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1_6cls": sc["macro_f1"],
                "micro_ap50": ap["micro_AP50"],
                "macro_map50": ap["macro_mAP50"],
                "macro_map50_95": ap["macro_mAP50_95"],
                "geom_1to1_tp": sc["geom_1to1_tp"],
                "dual_match_exact": sc["dual_match_exact"],
            }
        )

    ece_stats = evaluate_ece_10bin(built_base, gt_map, ALL_6_SIDES)
    conf_sweep = []
    for tau in CONF_TAUS:
        bt = _build_side_records(f"{arm_id}_tau{tau:.2f}", ALL_6_SIDES, all_props, calls_by_cid, min_conf=tau)
        st = _dual_score(bt, gt_map, ALL_6_SIDES, f"tau={tau:.2f}")
        m = st["micro_iou50"]
        conf_sweep.append({"tau": tau, "preds": st["counts"]["final_preds"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "precision": m["precision"], "recall": m["recall"], "micro_f1": m["f1"], "macro_f1": st["macro_f1"]})

    # Compute exact 6-board end-to-end timing comparison
    r83_5b_s1_meta = json.loads((RAW_DIR / "r83_5board_nf4b4_s1_meta.json").read_text(encoding="utf-8"))
    r83_5b_s2_meta = json.loads((RAW_DIR / "r83_5board_nf4b4_s2_meta.json").read_text(encoding="utf-8"))
    r82_s20_s1_meta = json.loads((R82_CACHE / "raw" / "r82_s20_nf4_b4_s1_meta.json").read_text(encoding="utf-8"))
    r82_s20_s2_meta = json.loads((R82_CACHE / "raw" / "r82_s20_nf4_b4_s2_meta.json").read_text(encoding="utf-8"))

    nf4_6b_s1_s = round(r83_5b_s1_meta["total_infer_s"] + r82_s20_s1_meta["total_infer_s"], 3)
    nf4_6b_s2_s = round(r83_5b_s2_meta["total_infer_s"] + r82_s20_s2_meta["total_infer_s"], 3)
    nf4_6b_tot_s = round(nf4_6b_s1_s + nf4_6b_s2_s, 3)

    # Historical BF16 b1+b1 (R75+R77+R80) & b1+b8 (R81)
    r77_5b_s1_s = sum(sum(r["gpu_s"] for r in _read_jsonl(R77_RAW / f"r77_qwen3_s1_{sid}_calls.jsonl")) for sid in FRESH_SIDES)
    r75_s20_s1_s = float(json.loads(R75_S20_META.read_text(encoding="utf-8"))["total_infer_s"])
    bf16_6b_s1_s = round(r77_5b_s1_s + r75_s20_s1_s, 3)

    r80_sum = json.loads(R80_REPORT.read_text(encoding="utf-8"))
    r81_rep = json.loads(R81_REPORT.read_text(encoding="utf-8"))
    bf16_b1_s2_s = float(r81_rep["batch8_vs_batch1"]["r80_infer_s"])
    bf16_b8_s2_s = float(r81_rep["batch8_vs_batch1"]["r81_infer_s"])
    bf16_b1_tot_s = round(bf16_6b_s1_s + bf16_b1_s2_s, 3)
    bf16_b8_tot_s = round(bf16_6b_s1_s + bf16_b8_s2_s, 3)

    speedup_table_6board = [
        {
            "config": "R80 BF16 S1-b1 + S2-b1 (6 boards, 506 tiles)",
            "s1_s": bf16_6b_s1_s,
            "s2_s": bf16_b1_s2_s,
            "total_s": bf16_b1_tot_s,
            "speedup_vs_r80": 1.0,
            "f1_583gt": r80_sum["splits"]["qwen3_r80_crop7v4_s101"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
            "macro_f1_583gt": r80_sum["splits"]["qwen3_r80_crop7v4_s101"]["6board_dslr_dev_6fam_583gt"]["macro_f1"],
        },
        {
            "config": "R81 BF16 S1-b1 + S2-b8 (6 boards, 506 tiles)",
            "s1_s": bf16_6b_s1_s,
            "s2_s": bf16_b8_s2_s,
            "total_s": bf16_b8_tot_s,
            "speedup_vs_r80": round(bf16_b1_tot_s / bf16_b8_tot_s, 2),
            "f1_583gt": r81_rep["splits"]["qwen3_r81_crop7v4_b8"]["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
            "macro_f1_583gt": r81_rep["splits"]["qwen3_r81_crop7v4_b8"]["6board_dslr_dev_6fam_583gt"]["macro_f1"],
        },
        {
            "config": "R83 NF4-LLM+BF16-Vis S1-b4 + S2-b8 (6 boards, 506 tiles)",
            "s1_s": nf4_6b_s1_s,
            "s2_s": nf4_6b_s2_s,
            "total_s": nf4_6b_tot_s,
            "speedup_vs_r80": round(bf16_b1_tot_s / nf4_6b_tot_s, 2),
            "f1_583gt": splits_summary["6board_dslr_dev_6fam_583gt"]["micro_iou50"]["f1"],
            "macro_f1_583gt": splits_summary["6board_dslr_dev_6fam_583gt"]["macro_f1"],
            "s1_peak_vram_mib": r83_5b_s1_meta["peak_vram_mib"],
            "s2_peak_vram_mib": r83_5b_s2_meta["peak_vram_mib"],
        },
    ]

    costs_rows = [
        {"phase": "r83_5board_nf4b4_s1", "calls": 471, "wall_s": r83_5b_s1_meta["total_infer_s"], "peak_vram_mib": r83_5b_s1_meta["peak_vram_mib"]},
        {"phase": "r83_5board_nf4b4_s2", "calls": r83_5b_s2_meta["calls"], "wall_s": r83_5b_s2_meta["total_infer_s"], "peak_vram_mib": r83_5b_s2_meta["peak_vram_mib"]},
        {"phase": "r82_s20_nf4_b4_s1", "calls": 35, "wall_s": r82_s20_s1_meta["total_infer_s"], "peak_vram_mib": r82_s20_s1_meta["peak_vram_mib"]},
        {"phase": "r82_s20_nf4_b4_s2", "calls": r82_s20_s2_meta["calls"], "wall_s": r82_s20_s2_meta["total_infer_s"], "peak_vram_mib": r82_s20_s2_meta["peak_vram_mib"]},
    ]
    _write_csv(R83_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R83_ARTIFACTS / "costs.csv", costs_rows)

    report = {
        "schema_version": "r83_score_report_v1",
        "round": "phase1_round83",
        "all_dual_scorers_exact": True,
        "arm": arm_id,
        "splits": splits_summary,
        "ece_10bin": ece_stats,
        "confidence_sweep": conf_sweep,
        "speedup_table_6board": speedup_table_6board,
        "s1_5board_meta": r83_5b_s1_meta,
        "s2_5board_meta": r83_5b_s2_meta,
        "costs": costs_rows,
    }
    (R83_ARTIFACTS / "phase1_round83_score_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    s6 = splits_summary["6board_dslr_dev_6fam_583gt"]
    m6 = s6["micro_iou50"]
    ap6 = s6["coco_ap"]
    s5 = splits_summary["5board_fresh_472gt"]
    lines = [
        "# Phase 1 Round 83 — Full 6-Family Validation of Quantization-Matched `NF4-LLM+BF16-Vis S1-b4 + S2-b8` (583 GT)",
        "",
        "| Config (6 Boards, 506 Tiles, 583 GT) | S1 (s) | S2 (s) | Total (s) | Speedup | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| R80 BF16 S1-b1 + S2-b1 | {bf16_6b_s1_s:.1f} | {bf16_b1_s2_s:.1f} | {bf16_b1_tot_s:.1f} | 1.00x | {r80_sum['splits']['qwen3_r80_crop7v4_s101']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f} | {r80_sum['splits']['qwen3_r80_crop7v4_s101']['6board_dslr_dev_6fam_583gt']['macro_f1']:.4f} | — | — |",
        f"| R81 BF16 S1-b1 + S2-b8 | {bf16_6b_s1_s:.1f} | {bf16_b8_s2_s:.1f} | {bf16_b8_tot_s:.1f} | {bf16_b1_tot_s/bf16_b8_tot_s:.2f}x | {r81_rep['splits']['qwen3_r81_crop7v4_b8']['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f} | {r81_rep['splits']['qwen3_r81_crop7v4_b8']['6board_dslr_dev_6fam_583gt']['macro_f1']:.4f} | {r81_rep['coco_ap']['qwen3_r81_crop7v4_b8']['score_p_pred_7']['micro_AP50']:.4f} | {r81_rep['coco_ap']['qwen3_r81_crop7v4_b8']['score_p_pred_7']['macro_mAP50_95']:.4f} |",
        f"| **R83 NF4-LLM+BF16-Vis S1-b4 + S2-b8** | **{nf4_6b_s1_s:.1f}** | **{nf4_6b_s2_s:.1f}** | **{nf4_6b_tot_s:.1f}** | **{bf16_b1_tot_s/nf4_6b_tot_s:.2f}x** | **{m6['f1']:.4f}** | **{s6['macro_f1']:.4f}** | **{ap6['micro_AP50']:.4f}** | **{ap6['macro_mAP50_95']:.4f}** |",
        "",
        f"- 5-Fresh (`472 GT`): `TP={s5['micro_iou50']['tp']}/472, FP={s5['micro_iou50']['fp']}, Micro-F1={s5['micro_iou50']['f1']:.4f}, Macro-F1={s5['macro_f1']:.4f}`",
        f"- 6-Fam (`583 GT`): `TP={m6['tp']}/583, FP={m6['fp']}, Micro-F1={m6['f1']:.4f}, Macro-F1={s6['macro_f1']:.4f}, GeomTP={s6['geom_1to1_tp']}/583, ECE={ece_stats['ece_10bin']:.4f}`",
    ]
    (R83_ARTIFACTS / "phase1_round83_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"R83_6FAM_NF4B4: TP={m6['tp']}/583 FP={m6['fp']} MicroF1={m6['f1']:.4f} MacroF1={s6['macro_f1']:.4f} AP50={ap6['micro_AP50']:.4f} mAP50-95={ap6['macro_mAP50_95']:.4f} Speedup={bf16_b1_tot_s/nf4_6b_tot_s:.2f}x")
    print("LOCK_AND_SCORE_R83_OK")


if __name__ == "__main__":
    main()
