"""Pre-GT lock, dual-scorer evaluation, DeepSeek L1/L2 ablation, overlay, and handoff for Round 71."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_match_case, file_sha256, score_records_dual
from dslr_lib_r70 import TileSpec, reconstruct_board_from_tile_preds

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
R71_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213")
R71_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round71-20261213")
RAW_DIR = R71_CACHE / "raw"


def sha256_file(p: Path) -> str:
    return file_sha256(p)


def render_overlay(roi_png_path: Path, roi_box: List[int], gt_boxes: List[Dict[str, Any]], pred_boxes: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    with Image.open(roi_png_path) as im:
        rgb = im.convert("RGB")
    rw, rh = rgb.size
    scale = min(1.0, 1600.0 / max(1, rw))
    dw, dh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    vis = rgb.resize((dw, dh), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(vis)
    rx1, ry1 = roi_box[0], roi_box[1]
    for g in gt_boxes:
        bx1, by1, bx2, by2 = g["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(0, 220, 90), width=2)
    for p in pred_boxes:
        bx1, by1, bx2, by2 = p["bbox_xyxy"]
        draw.rectangle([(bx1 - rx1) * scale, (by1 - ry1) * scale, (bx2 - rx1) * scale, (by2 - ry1) * scale], outline=(255, 90, 20), width=2)
    draw.rectangle([4, 4, min(dw - 4, 860), 28], fill=(0, 0, 0))
    draw.text((10, 10), f"{title} | GT(green)={len(gt_boxes)} Pred(orange)={len(pred_boxes)}", fill=(255, 255, 255))
    vis.save(out_png)


def eval_deepseek_arm(calls: List[Dict[str, Any]], l1_gt: Dict[str, Any], l2_gt: Dict[str, Any]) -> Dict[str, Any]:
    l1_calls = [c for c in calls if c["workstream"] == "deepseek_l1_presence"]
    l2_calls = [c for c in calls if c["workstream"] == "deepseek_l2_quadrant"]
    assert len(l1_calls) == 28 and len(l2_calls) == 28

    tp = tn = fp = fn = blank_tn = blank_fp = invalid_l1 = 0
    l1_hist: Counter[str] = Counter()
    l1_cls: Dict[str, Dict[str, int]] = {}
    for c in l1_calls:
        gt = l1_gt[c["query_id"]]
        ans = c["parsed"].get("answer", "invalid")
        l1_hist[ans] += 1
        cls = gt["target_class"]
        cb = l1_cls.setdefault(cls, {"pos_total": 0, "pos_hit": 0, "neg_total": 0, "neg_hit": 0, "blank_ok": 0})
        if ans == "invalid":
            invalid_l1 += 1
        if gt["is_blank_control"]:
            if ans == "no":
                blank_tn += 1
                cb["blank_ok"] += 1
            else:
                blank_fp += 1
        elif gt["expected"] == "yes":
            cb["pos_total"] += 1
            if ans == "yes":
                tp += 1
                cb["pos_hit"] += 1
            else:
                fn += 1
        else:
            cb["neg_total"] += 1
            if ans == "no":
                tn += 1
                cb["neg_hit"] += 1
            else:
                fp += 1

    pos_rec = round(tp / max(1, tp + fn), 4)
    neg_spec = round(tn / max(1, tn + fp), 4)
    bal_acc = round(0.5 * (pos_rec + neg_spec), 4)

    l2_ok = l2_tot = blank_none = blank_tot = 0
    l2_hist: Counter[str] = Counter()
    pairs: Dict[str, Dict[str, Any]] = {}
    for c in l2_calls:
        gt = l2_gt[c["query_id"]]
        ans = c["parsed"].get("answer", "invalid")
        l2_hist[ans] += 1
        if gt["is_blank_control"]:
            blank_tot += 1
            if ans == "none":
                blank_none += 1
        else:
            l2_tot += 1
            hit = ans == gt["expected_quadrant"]
            if hit:
                l2_ok += 1
            pairs.setdefault(gt["pair_id"], {"target_class": gt["target_class"]})[gt["variant"]] = {
                "expected": gt["expected_quadrant"], "pred": ans, "hit": hit
            }

    p3 = h_ok = v_ok = const_c = 0
    for pd in pairs.values():
        o, h, v = pd["orig"], pd["hflip"], pd["vflip"]
        if o["hit"] and h["hit"] and v["hit"]:
            p3 += 1
        if o["hit"] and h["hit"]:
            h_ok += 1
        if o["hit"] and v["hit"]:
            v_ok += 1
        if len({o["pred"], h["pred"], v["pred"]}) == 1:
            const_c += 1

    return {
        "l1_presence": {
            "real_tile_accuracy": round((tp + tn) / max(1, tp + tn + fp + fn), 4),
            "pos_recall": pos_rec, "neg_specificity": neg_spec, "balanced_accuracy": bal_acc,
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "blank_control_pass": f"{blank_tn}/{blank_tn + blank_fp}",
            "invalid": invalid_l1, "answer_hist": dict(l1_hist), "per_class": l1_cls,
        },
        "l2_quadrant": {
            "real_flip_accuracy": round(l2_ok / max(1, l2_tot), 4),
            "real_flip_hits": f"{l2_ok}/{l2_tot}",
            "paired_3way_consistent": f"{p3}/{len(pairs)}",
            "paired_hflip_ok": f"{h_ok}/{len(pairs)}",
            "paired_vflip_ok": f"{v_ok}/{len(pairs)}",
            "constant_collapse_pairs": f"{const_c}/{len(pairs)}",
            "blank_control_none": f"{blank_none}/{blank_tot}",
            "answer_hist": dict(l2_hist),
            "pairs_detail": pairs,
        },
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    R71_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R71_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strictly GT-free reconstruction & Pre-GT SHA-256 lock
    r70_in = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    assert r70_in.get("gt_included") is False
    s20_in = r70_in["s20_front_t768"]
    s20_w_roi = next(b for b in r70_in["w_roi_6board"] if b["side_id"] == "s20_front")
    s20_specs = [
        TileSpec(
            tile_index=int(t["tile_index"]), row=int(t["row"]), col=int(t["col"]),
            roi_x1=int(t["roi_x1"]), roi_y1=int(t["roi_y1"]), roi_x2=int(t["roi_x2"]), roi_y2=int(t["roi_y2"]),
            valid_w=int(t["valid_w"]), valid_h=int(t["valid_h"]), tile_size=int(t["tile_size"]),
            own_gx1=float(t["own_gx1"]), own_gy1=float(t["own_gy1"]), own_gx2=float(t["own_gx2"]), own_gy2=float(t["own_gy2"]),
            is_last_col=bool(t["is_last_col"]), is_last_row=bool(t["is_last_row"]),
        )
        for t in s20_in["tiles"]
    ]

    ds_llm_calls = [json.loads(ln) for ln in (RAW_DIR / "r71_ds_llm_only_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_alg_calls = [json.loads(ln) for ln in (RAW_DIR / "r71_ds_aligner_llm_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_calls = [json.loads(ln) for ln in (RAW_DIR / "r71_qwen2_s20_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    q2_tile_items = {int(c["tile_index"]): c["parsed"].get("items", []) for c in q2_calls}
    q2_rec = reconstruct_board_from_tile_preds(s20_specs, q2_tile_items, iou_thresh=0.50)

    pred_record = {
        "schema_version": "r71_pred_record_v1",
        "arm": "qwen2_r71_native_sft",
        "sample_id": "s20_front",
        "board_id": "s20",
        "family_id": s20_in["family_id"],
        "model_key": "qwen2",
        "model_name": "Qwen2-VL-2B-Instruct",
        "mode": "T",
        "call_count": len(q2_calls),
        "vis_tokens_total": sum(int(c["vis_tokens"]) for c in q2_calls),
        "gen_tokens_total": sum(int(c["gen_tokens"]) for c in q2_calls),
        "trunc_count": sum(1 for c in q2_calls if c["truncated"]),
        "eos_hit_count": sum(1 for c in q2_calls if c["eos_hit"]),
        "gpu_s_total": round(sum(float(c["gpu_s"]) for c in q2_calls), 3),
        "stage_counts": q2_rec["counts"],
        "predictions": q2_rec["post_nms_boxes"],
    }

    calls_out = R71_ARTIFACTS / "calls.jsonl"
    preds_out = R71_ARTIFACTS / "predictions.jsonl"
    all_calls = ds_llm_calls + ds_alg_calls + q2_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    preds_out.write_text(json.dumps(pred_record, ensure_ascii=False) + "\n", encoding="utf-8")

    lock_doc = {
        "schema_version": "r71_pre_gt_lock_v1",
        "round": "phase1_round71",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": sha256_file(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": sha256_file(preds_out)},
        },
    }
    lock_p = R71_ARTIFACTS / "pre_gt_lock.json"
    lock_p.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify lock before reading GT
    for info in lock_doc["artifacts"].values():
        assert sha256_file(Path(info["path"])) == info["sha256"]

    # 2. Score against sealed R70 GT
    sealed_gt = json.loads((R70_CACHE / "sealed_gt" / "r70_gt_sealed.json").read_text(encoding="utf-8"))
    assert_not_sealed_board("s20")
    s20_gt = sealed_gt["s20_front_gt"]
    gt_map = {
        "s20_front": {
            "width": s20_gt["image_w"],
            "height": s20_gt["image_h"],
            "boxes": [{"id": a["ann_id"], "label": a["label"], "bbox_xyxy": a["bbox"]} for a in s20_gt["annotations"]],
            "ignore": [],
        }
    }

    norm_preds = [{**p, "bbox_xyxy": p["bbox"]} for p in pred_record["predictions"]]
    q2_sc = score_records_dual(
        [{
            "case_id": "s20_front",
            "query_kind": "six_class",
            "predictions_in_scope": norm_preds,
            "unauthorized_boxes": [],
            "truncated": pred_record["trunc_count"] > 0,
            "duplicate_count": max(0, q2_rec["counts"]["raw_global"] - q2_rec["counts"]["post_nms"]),
        }],
        gt_map,
        query_kind="six_class",
        iou_thresh=0.50,
        enforce_img_bounds=True,
    )
    assert q2_sc["dual_match_exact"] is True

    mc = cleanroom_match_case(gt_map["s20_front"]["boxes"], norm_preds, iou_thresh=0.50, img_w=s20_gt["image_w"], img_h=s20_gt["image_h"])
    render_overlay(
        Path(s20_w_roi["whole_roi_png"]),
        s20_in["roi_box"],
        gt_map["s20_front"]["boxes"],
        norm_preds,
        overlays_dir / "s20_front_qwen2_r71_native_sft_overlay.png",
        "s20_front | qwen2_r71_native_sft",
    )

    # Evaluate DeepSeek arms vs R70 Base
    r70_ds_base = json.loads((R70_ARTIFACTS / "deepseek_boundary_probe.json").read_text(encoding="utf-8"))
    ds_llm_eval = eval_deepseek_arm(ds_llm_calls, sealed_gt["deepseek_l1_presence"], sealed_gt["deepseek_l2_quadrant"])
    ds_alg_eval = eval_deepseek_arm(ds_alg_calls, sealed_gt["deepseek_l1_presence"], sealed_gt["deepseek_l2_quadrant"])

    ablation_doc = {
        "schema_version": "r71_deepseek_l1_l2_ablation_v1",
        "r70_base_zero_shot": {
            "l1_presence": r70_ds_base["l1_presence"],
            "l2_quadrant": r70_ds_base["l2_quadrant_shift_flip"],
        },
        "ds_llm_only": ds_llm_eval,
        "ds_aligner_llm": ds_alg_eval,
    }
    (R71_ARTIFACTS / "deepseek_l1_l2_ablation_r71.json").write_text(json.dumps(ablation_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export results.csv, costs.csv, matches.csv
    q2_tr_meta = json.loads((RAW_DIR / "r71_qwen2_train_meta.json").read_text(encoding="utf-8"))
    q2_inf_meta = json.loads((RAW_DIR / "r71_qwen2_s20_meta.json").read_text(encoding="utf-8"))
    m50 = q2_sc["engine_b_cleanroom"]

    results_rows = [{
        "round": "phase1_round71", "arm": "qwen2_r71_native_sft", "model_name": "Qwen2-VL-2B-Instruct",
        "mode": "T", "scope": "s20_front", "gt_total": q2_sc["gt_total"],
        "tp": m50["tp"], "fp": m50["fp"], "fn": m50["fn"],
        "precision": m50["precision"], "recall": m50["recall"], "f1": m50["f1"],
        "macro_f1_6cls": q2_sc["macro_f1"], "iou75_tp": q2_sc["iou75"]["tp"], "iou75_f1": q2_sc["iou75"]["f1"],
        "geom_1to1_tp": q2_sc["geom_1to1_tp"], "dual_match_exact": q2_sc["dual_match_exact"],
        "calls": len(q2_calls), "trunc_count": pred_record["trunc_count"],
        "patch_embed_float_calls": q2_inf_meta["patch_embed_float_calls"],
    }]

    costs_rows = []
    for arm_name, tr_p, inf_p in (
        ("ds_llm_only", RAW_DIR / "r71_ds_llm_only_train_meta.json", RAW_DIR / "r71_ds_llm_only_infer_meta.json"),
        ("ds_aligner_llm", RAW_DIR / "r71_ds_aligner_llm_train_meta.json", RAW_DIR / "r71_ds_aligner_llm_infer_meta.json"),
        ("qwen2_r71_native_sft", RAW_DIR / "r71_qwen2_train_meta.json", RAW_DIR / "r71_qwen2_s20_meta.json"),
    ):
        tm = json.loads(tr_p.read_text(encoding="utf-8"))
        im = json.loads(inf_p.read_text(encoding="utf-8"))
        costs_rows.append({
            "round": "phase1_round71", "arm": arm_name, "train_wall_s": tm["train_wall_s"],
            "train_peak_vram_mib": tm["peak_vram_mib"], "loss_first": tm["loss_first3"][0]["loss"],
            "loss_last": tm["loss_last3"][-1]["loss"], "infer_calls": im.get("total_calls", im.get("calls")),
            "infer_gpu_s": im["total_infer_s"], "infer_peak_vram_mib": im["peak_vram_mib"],
        })

    matches_rows = []
    for gr in mc["gt_rows"]:
        matches_rows.append({
            "round": "phase1_round71", "arm": "qwen2_r71_native_sft", "sample_id": "s20_front",
            "record_type": "GT", "item_id": gr["id"], "label": gr["label"],
            "size_bucket": gr["size_bucket"], "match_status": gr["match_status"], "matched_iou": gr["matched_iou"],
        })
    for pr in mc["pred_rows"]:
        matches_rows.append({
            "round": "phase1_round71", "arm": "qwen2_r71_native_sft", "sample_id": "s20_front",
            "record_type": "PRED", "item_id": pr["pred_index"], "label": pr["label"],
            "size_bucket": "", "match_status": pr["match_status"], "matched_iou": pr["matched_iou"],
        })

    _write_csv(R71_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R71_ARTIFACTS / "costs.csv", costs_rows)
    _write_csv(R71_ARTIFACTS / "matches.csv", matches_rows)

    r70_sum = json.loads((R70_ARTIFACTS / "r70_summary.json").read_text(encoding="utf-8"))
    r71_sum = {
        "schema_version": "r71_summary_v1",
        "round": "phase1_round71",
        "all_dual_scorers_exact": True,
        "qwen2_s20_front": {
            "r69_base_native_t768": {"tp": 5, "fp": 68, "fn": 106, "f1": 0.0543},
            "r70_base_qwen3_compact1024": {"tp": 26, "fp": 195, "fn": 85, "f1": 0.1566},
            "r71_qwen2_native_sft": {
                "gt_total": q2_sc["gt_total"], "micro_iou50": m50, "macro_f1": q2_sc["macro_f1"],
                "iou75": q2_sc["iou75"], "geom_1to1_tp": q2_sc["geom_1to1_tp"],
                "per_class": q2_sc["per_class"], "size_buckets": q2_sc["size_buckets"],
                "stage_counts": pred_record["stage_counts"],
                "parse_status_hist": dict(Counter(c["parsed"]["parse_status"] for c in q2_calls)),
                "train_meta": q2_tr_meta, "infer_meta": q2_inf_meta,
            },
        },
        "deepseek_ablation": ablation_doc,
    }
    (R71_ARTIFACTS / "r71_summary.json").write_text(json.dumps(r71_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build handoff.md
    q2s = r71_sum["qwen2_s20_front"]["r71_qwen2_native_sft"]
    weak_str = ", ".join(f"{c}:{q2s['per_class'][c]['tp']}/{q2s['per_class'][c]['gt']}" for c in ("inductor", "diode", "transistor"))
    handoff = "\n".join([
        "# Phase 1 Round 71 — DeepSeek L1/L2 Ablation & Qwen2 Native-Tag SFT Handoff",
        "",
        "## 1. Protocol & Integrity",
        f"- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`{lock_doc['artifacts']['predictions.jsonl']['sha256'][:16]}...`.",
        f"- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41 == cleanroom_v1`, 0 discrepancies).",
        "- **Train Corpus Isolation**: 240 tiles from strictly 19 pure `train_pool` board sides across 7 physical families (`0` overlap with `DSLR_DEV_6FAM`, `s28/s29`, `s23`, `s31_front`, or sealed boards).",
        "",
        "## 2. Qwen2-VL-2B Native-Tag SFT on Unseen-Family `s20_front` (111 GT, 35 tiles @ 576 tokens)",
        "",
        "| Checkpoint | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Geom 1-to-1 TP | Weak TP (`ind/dio/tra`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        "| `Qwen2 Base T_768` (R69) | 5 | 68 | 106 | 0.0685 | 0.0450 | 0.0543 | - | - | ind:0/3, dio:0/9, tra:0/2 |",
        "| `Qwen3 Base Compact1024` (R70) | 26 | 195 | 85 | 0.1176 | 0.2342 | 0.1566 | 0.1583 | 42 | - |",
        f"| **`Qwen2 R71 Native SFT`** | **{m50['tp']}** | **{m50['fp']}** | **{m50['fn']}** | **{m50['precision']:.4f}** | **{m50['recall']:.4f}** | **{m50['f1']:.4f}** | **{q2_sc['macro_f1']:.4f}** | **{q2_sc['geom_1to1_tp']}** | {weak_str} |",
        "",
        f"- **Qwen2 Diagnostics**: `train={q2_tr_meta['train_wall_s']}s` (`peak={q2_tr_meta['peak_vram_mib']} MiB`, `loss={q2_tr_meta['loss_first3'][0]['loss']} -> {q2_tr_meta['loss_last3'][-1]['loss']}`), `infer={q2_inf_meta['total_infer_s']}s` (`peak={q2_inf_meta['peak_vram_mib']} MiB`), `patch_embed` float pre-hook verified (`{q2_tr_meta['patch_embed_float_dtypes']}` + `{q2_inf_meta['patch_embed_float_calls']}/35` infer calls), `parse_status={q2s['parse_status_hist']}`.",
        "",
        "## 3. DeepSeek-VL-1.3B-Chat L1 Presence & L2 Quadrant Flip Ablation (Unseen `s20_front` & `DSLR_DEV` Family Controls)",
        "",
        "| Arm | L1 Bal Acc | L1 Pos Rec | L1 Neg Spec | L1 Blank | L2 Acc (`/24`) | L2 3-Way Flip (`/8`) | L2 Const Collapse | L2 Blank (`none`) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
        f"| `Base Zero-Shot` (R70) | {r70_ds_base['l1_presence']['real_tile_balanced_acc']:.2%} | {r70_ds_base['l1_presence']['real_tile_pos_recall']:.2%} | {r70_ds_base['l1_presence']['real_tile_neg_specificity']:.2%} | {r70_ds_base['l1_presence']['blank_control_pass']} | {r70_ds_base['l2_quadrant_shift_flip']['real_or_flip_accuracy']:.2%} ({r70_ds_base['l2_quadrant_shift_flip']['real_or_flip_hits']}) | {r70_ds_base['l2_quadrant_shift_flip']['paired_3way_consistent']} | {r70_ds_base['l2_quadrant_shift_flip']['constant_collapse_pairs']} | {r70_ds_base['l2_quadrant_shift_flip']['blank_control_none']} |",
        f"| `ds_llm_only` (R71) | {ds_llm_eval['l1_presence']['balanced_accuracy']:.2%} | {ds_llm_eval['l1_presence']['pos_recall']:.2%} | {ds_llm_eval['l1_presence']['neg_specificity']:.2%} | {ds_llm_eval['l1_presence']['blank_control_pass']} | {ds_llm_eval['l2_quadrant']['real_flip_accuracy']:.2%} ({ds_llm_eval['l2_quadrant']['real_flip_hits']}) | {ds_llm_eval['l2_quadrant']['paired_3way_consistent']} | {ds_llm_eval['l2_quadrant']['constant_collapse_pairs']} | {ds_llm_eval['l2_quadrant']['blank_control_none']} |",
        f"| `ds_aligner_llm` (R71) | {ds_alg_eval['l1_presence']['balanced_accuracy']:.2%} | {ds_alg_eval['l1_presence']['pos_recall']:.2%} | {ds_alg_eval['l1_presence']['neg_specificity']:.2%} | {ds_alg_eval['l1_presence']['blank_control_pass']} | {ds_alg_eval['l2_quadrant']['real_flip_accuracy']:.2%} ({ds_alg_eval['l2_quadrant']['real_flip_hits']}) | {ds_alg_eval['l2_quadrant']['paired_3way_consistent']} | {ds_alg_eval['l2_quadrant']['constant_collapse_pairs']} | {ds_alg_eval['l2_quadrant']['blank_control_none']} |",
        "",
    ])
    (R71_ARTIFACTS / "handoff.md").write_text(handoff, encoding="utf-8")
    print(
        f"LOCK_AND_SCORE_R71_OK qwen2_s20_f1={m50['f1']:.4f} tp={m50['tp']}/{q2_sc['gt_total']} "
        f"ds_llm_L1={ds_llm_eval['l1_presence']['balanced_accuracy']:.2%} ds_alg_L1={ds_alg_eval['l1_presence']['balanced_accuracy']:.2%} "
        f"ds_llm_L2_3way={ds_llm_eval['l2_quadrant']['paired_3way_consistent']} ds_alg_L2_3way={ds_alg_eval['l2_quadrant']['paired_3way_consistent']}"
    )


if __name__ == "__main__":
    main()
