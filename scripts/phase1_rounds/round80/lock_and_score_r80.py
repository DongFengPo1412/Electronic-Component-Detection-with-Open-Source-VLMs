"""Pre-GT lock & 6-Family dual-scorer 3-seed evaluation + majority-vote ensemble for Round 80."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R77_SUMMARY = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213\r77_summary.json")
R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R80_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round80-20261213")
RAW_DIR = R80_CACHE / "raw"
CORPUS_DIR = R80_CACHE / "corpus"

SEEDS = (101, 202, 303)
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")
ALL_6_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    v = sum((x - m) ** 2 for x in vals) / max(1, n)
    return {"mean": round(m, 4), "std": round(math.sqrt(v), 4)}


def main() -> None:
    R80_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    ev_doc = json.loads((CORPUS_DIR / "r80_6board_608_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    props = ev_doc["proposals"]

    calls_by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    all_calls: List[Dict[str, Any]] = []
    for s in SEEDS:
        clist = [json.loads(ln) for ln in (RAW_DIR / f"r80_crop7v4_s{s}_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(clist) == 608
        all_calls.extend(clist)
        calls_by_seed[s] = {c["crop_id"]: c for c in clist}

    preds_by_arm_side: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pred_records: List[Dict[str, Any]] = []

    props_by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        props_by_side[p["side_id"]].append(p)

    # Single seeds
    for s in SEEDS:
        arm_id = f"qwen3_r80_crop7v4_s{s}"
        cmap = calls_by_seed[s]
        for sid in ALL_6_SIDES:
            s_props = props_by_side[sid]
            kept, dropped_bg, parse_fail, relabeled = [], 0, 0, 0
            for p in s_props:
                lbl = cmap[p["crop_id"]]["pred_label"]
                if lbl == "background":
                    dropped_bg += 1
                    continue
                if lbl not in CANONICAL_SIX:
                    parse_fail += 1
                    continue
                if lbl != p["orig_label"]:
                    relabeled += 1
                kept.append({"label": lbl, "bbox": p["bbox"], "score": p.get("score", 1.0), "orig_label": p["orig_label"]})
            post_nms = same_class_nms(kept, iou_thresh=0.50)
            rec = {
                "arm": arm_id,
                "sample_id": sid,
                "board_id": sid.split("_")[0],
                "input_proposals": len(s_props),
                "dropped_background": dropped_bg,
                "parse_fail": parse_fail,
                "relabeled": relabeled,
                "post_nms_count": len(post_nms),
                "predictions": post_nms,
            }
            preds_by_arm_side[(arm_id, sid)] = rec
            pred_records.append(rec)

    # 3-seed majority vote (deterministic tie-break: majority >=2; if 3-way split, prefer orig_label if in votes else s101)
    vote_arm = "qwen3_r80_crop7v4_3seed_vote"
    for sid in ALL_6_SIDES:
        s_props = props_by_side[sid]
        kept, dropped_bg, parse_fail, relabeled = [], 0, 0, 0
        for p in s_props:
            cid = p["crop_id"]
            votes = [calls_by_seed[s][cid]["pred_label"] for s in SEEDS]
            cnt = Counter(votes)
            top_lbl, top_n = cnt.most_common(1)[0]
            if top_n >= 2:
                lbl = top_lbl
            elif p["orig_label"] in cnt:
                lbl = p["orig_label"]
            else:
                lbl = votes[0]
            if lbl == "background":
                dropped_bg += 1
                continue
            if lbl not in CANONICAL_SIX:
                parse_fail += 1
                continue
            if lbl != p["orig_label"]:
                relabeled += 1
            kept.append({"label": lbl, "bbox": p["bbox"], "score": p.get("score", 1.0), "orig_label": p["orig_label"]})
        post_nms = same_class_nms(kept, iou_thresh=0.50)
        rec = {
            "arm": vote_arm,
            "sample_id": sid,
            "board_id": sid.split("_")[0],
            "input_proposals": len(s_props),
            "dropped_background": dropped_bg,
            "parse_fail": parse_fail,
            "relabeled": relabeled,
            "post_nms_count": len(post_nms),
            "predictions": post_nms,
        }
        preds_by_arm_side[(vote_arm, sid)] = rec
        pred_records.append(rec)

    calls_out = R80_ARTIFACTS / "calls.jsonl"
    preds_out = R80_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r80_pre_gt_lock_v1",
        "round": "phase1_round80",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "vote_tie_break_rule": "Majority (>=2/3) across seeds (101, 202, 303); if 3-way split, prefer Stage-1 orig_label if among 3 votes else seed 101.",
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R80_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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

    arms_all = [f"qwen3_r80_crop7v4_s{s}" for s in SEEDS] + [vote_arm]
    results_rows: List[Dict[str, Any]] = []
    summary_splits: Dict[str, Dict[str, Any]] = {}

    for arm_id in arms_all:
        summary_splits[arm_id] = {}
        for split_n, sides in (("5board_fresh_472gt", FRESH_SIDES), ("6board_dslr_dev_6fam_583gt", ALL_6_SIDES)) + tuple((sid, (sid,)) for sid in ALL_6_SIDES):
            recs = []
            tot_drop = tot_relab = tot_in = tot_out = 0
            for sid in sides:
                pr = preds_by_arm_side[(arm_id, sid)]
                tot_in += pr["input_proposals"]
                tot_drop += pr["dropped_background"]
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
            assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {arm_id}/{split_n}"
            m = sc["engine_b_cleanroom"]
            row = {
                "round": "phase1_round80",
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
                "iou75_tp": sc["iou75"]["tp"],
                "geom_1to1_tp": sc["geom_1to1_tp"],
                "dropped_bg": tot_drop,
                "relabeled": tot_relab,
                "final_preds": tot_out,
                "dual_match_exact": sc["dual_match_exact"],
            }
            results_rows.append(row)
            summary_splits[arm_id][split_n] = {
                "gt_total": sc["gt_total"],
                "micro_iou50": m,
                "macro_f1": sc["macro_f1"],
                "iou75": sc["iou75"],
                "geom_1to1_tp": sc["geom_1to1_tp"],
                "per_class": sc["per_class"],
            }

    # 3-Seed mean +/- std
    seed_stats: Dict[str, Any] = {}
    for split_n in ("5board_fresh_472gt", "6board_dslr_dev_6fam_583gt"):
        seed_f1s = [summary_splits[f"qwen3_r80_crop7v4_s{s}"][split_n]["micro_iou50"]["f1"] for s in SEEDS]
        seed_mf1s = [summary_splits[f"qwen3_r80_crop7v4_s{s}"][split_n]["macro_f1"] for s in SEEDS]
        per_cls_ms = {}
        for c in CANONICAL_SIX:
            cf1s = [summary_splits[f"qwen3_r80_crop7v4_s{s}"][split_n]["per_class"][c]["f1"] or 0.0 for s in SEEDS]
            ctps = [float(summary_splits[f"qwen3_r80_crop7v4_s{s}"][split_n]["per_class"][c]["tp"]) for s in SEEDS]
            per_cls_ms[c] = {"f1": mean_std(cf1s), "tp": mean_std(ctps)}
        seed_stats[split_n] = {"micro_f1": mean_std(seed_f1s), "macro_f1": mean_std(seed_mf1s), "per_class": per_cls_ms}

    costs_rows: List[Dict[str, Any]] = []
    for s in SEEDS:
        tm = json.loads((RAW_DIR / f"r80_crop7v4_s{s}_train_meta.json").read_text(encoding="utf-8"))
        im = json.loads((RAW_DIR / f"r80_crop7v4_s{s}_infer_meta.json").read_text(encoding="utf-8"))
        costs_rows.append(
            {
                "round": "phase1_round80",
                "arm": f"qwen3_r80_crop7v4_s{s}",
                "seed": s,
                "train_wall_s": tm["train_wall_s"],
                "train_peak_vram_mib": tm["peak_vram_mib"],
                "loss_first": tm["loss_first3"][0]["loss"],
                "loss_last": tm["loss_last3"][-1]["loss"],
                "infer_calls": im["calls"],
                "infer_gpu_s": im["total_infer_s"],
                "infer_peak_vram_mib": im["peak_vram_mib"],
            }
        )

    _write_csv(R80_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R80_ARTIFACTS / "costs.csv", costs_rows)

    r77_sum = json.loads(R77_SUMMARY.read_text(encoding="utf-8"))
    r80_sum = {
        "schema_version": "r80_summary_v1",
        "round": "phase1_round80",
        "all_dual_scorers_exact": True,
        "splits": summary_splits,
        "seed_mean_std": seed_stats,
        "r77_crop7v3_baseline": {
            "5board_fresh_472gt": r77_sum["pooled"]["qwen3_s1_600_crop7v3_pure__5board_fresh_472gt"],
            "6board_dslr_dev_6fam_583gt": r77_sum["pooled"]["qwen3_s1_600_crop7v3_pure__6board_dslr_dev_6fam_583gt"],
        },
        "costs": costs_rows,
    }
    (R80_ARTIFACTS / "r80_summary.json").write_text(json.dumps(r80_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Handoff
    lines = [
        "# Phase 1 Round 80 — 3-Seed Reproducibility & Jittered Crop7-v4 Weak-Class Breakthrough (6 Families, 583 GT)",
        "",
        "## 1. Full 6-Family Benchmark (`DSLR_DEV_6FAM`, 583 GT)",
        "",
        "| Arm | TP/583 | FP | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    r77_6 = r77_sum["pooled"]["qwen3_s1_600_crop7v3_pure__6board_dslr_dev_6fam_583gt"]
    r77_w = ", ".join(f"{c[:3]}:{r77_6['per_class'][c]['tp']}/{r77_6['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
    lines.append(f"| **R77 `crop7_v3` baseline** | {r77_6['micro_iou50']['tp']} | {r77_6['micro_iou50']['fp']} | {r77_6['micro_iou50']['precision']:.4f} | {r77_6['micro_iou50']['recall']:.4f} | **{r77_6['micro_iou50']['f1']:.4f}** | **{r77_6['macro_f1']:.4f}** | {r77_w} |")

    for arm_id in arms_all:
        s = summary_splits[arm_id]["6board_dslr_dev_6fam_583gt"]
        m = s["micro_iou50"]
        w = ", ".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        lines.append(f"| **{arm_id}** | **{m['tp']}** | {m['fp']} | {m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | **{s['macro_f1']:.4f}** | **{w}** |")

    s6_ms = seed_stats["6board_dslr_dev_6fam_583gt"]
    lines.extend([
        "",
        "## 2. 3-Seed Reproducibility Summary (Mean ± Std across seeds 101, 202, 303 on 6-Family 583 GT)",
        f"- Micro-F1: `{s6_ms['micro_f1']['mean']:.4f} ± {s6_ms['micro_f1']['std']:.4f}`",
        f"- Macro-F1 (6cls): `{s6_ms['macro_f1']['mean']:.4f} ± {s6_ms['macro_f1']['std']:.4f}`",
    ])
    (R80_ARTIFACTS / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for arm_id in arms_all:
        s = summary_splits[arm_id]["6board_dslr_dev_6fam_583gt"]
        m = s["micro_iou50"]
        w = "/".join(f"{c[:3]}:{s['per_class'][c]['tp']}/{s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
        print(f"RESULT 6FAM {arm_id:30s}: TP={m['tp']}/583 FP={m['fp']} F1={m['f1']:.4f} MacroF1={s['macro_f1']:.4f} Weak={w}")
    print(f"3-SEED MEAN+/-STD (6FAM): MicroF1={s6_ms['micro_f1']['mean']:.4f}+/-{s6_ms['micro_f1']['std']:.4f} MacroF1={s6_ms['macro_f1']['mean']:.4f}+/-{s6_ms['macro_f1']['std']:.4f}")
    print("LOCK_AND_SCORE_R80_OK")


if __name__ == "__main__":
    main()
