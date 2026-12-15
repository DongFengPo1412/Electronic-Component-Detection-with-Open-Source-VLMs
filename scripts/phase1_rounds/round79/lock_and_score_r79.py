"""Pre-GT lock, dual-scorer R79 Robustness (20 arm x condition cells) + Formal 6-Family (583 GT) Error Ceiling Decomposition."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image, ImageDraw

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256, score_records_dual  # noqa: E402
from dslr_lib_r70 import same_class_nms  # noqa: E402

R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R77_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213")
R79_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213")
R79_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round79-20261213")
RAW_DIR = R79_CACHE / "raw"
INPUTS_DIR = R79_CACHE / "inputs"

CONDITIONS = ("clean", "blur_sigma1_5", "jpeg_q25", "lowlight_glare", "perspective_tilt")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def apply_stage2_case_map(proposals: List[Dict[str, Any]], s2_calls: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_cid = {c["crop_id"]: c for c in s2_calls}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in proposals:
        res = by_cid[p["crop_id"]]
        lbl = res["pred_label"]
        if lbl in CANONICAL_SIX:
            grouped[p["case_id"]].append({"label": lbl, "bbox": p["bbox"], "score": p.get("score", 1.0), "orig_label": p["orig_label"]})
    return {case_id: same_class_nms(items, iou_thresh=0.50) for case_id, items in grouped.items()}


def render_degradation_strip(
    tile_key: str,
    cases_by_id: Dict[str, Dict[str, Any]],
    gt_by_case: Dict[str, Dict[str, Any]],
    preds_by_case: Dict[str, List[Dict[str, Any]]],
    out_png: Path,
    arm_label: str,
) -> None:
    pw, ph, hdr = 320, 320, 28
    strip = Image.new("RGB", (pw * len(CONDITIONS), ph + hdr), (18, 18, 22))
    draw = ImageDraw.Draw(strip)
    scale = pw / 768.0
    for idx, cond in enumerate(CONDITIONS):
        cid = f"rob_{cond}__{tile_key}"
        cinfo = cases_by_id[cid]
        with Image.open(cinfo["image_path"]) as im:
            panel = im.convert("RGB").resize((pw, ph), Image.Resampling.BICUBIC)
        strip.paste(panel, (idx * pw, hdr))
        ox = idx * pw
        draw.text((ox + 6, 7), f"{cond} | {arm_label}", fill=(255, 255, 255))
        for g in gt_by_case[cid]["boxes"]:
            x1, y1, x2, y2 = g["bbox_xyxy"]
            draw.rectangle([ox + x1 * scale, hdr + y1 * scale, ox + x2 * scale, hdr + y2 * scale], outline=(0, 220, 90), width=2)
        for p in preds_by_case.get(cid, []):
            x1, y1, x2, y2 = p["bbox"]
            draw.rectangle([ox + x1 * scale, hdr + y1 * scale, ox + x2 * scale, hdr + y2 * scale], outline=(255, 90, 20), width=2)
    strip.save(out_png)


def compute_6fam_error_ceiling() -> Dict[str, Any]:
    r77_lock = json.loads((R77_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    r77_preds_p = Path(r77_lock["artifacts"]["predictions.jsonl"]["path"])
    assert file_sha256(r77_preds_p) == r77_lock["artifacts"]["predictions.jsonl"]["sha256"]
    r77_records = [json.loads(ln) for ln in r77_preds_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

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

    out: Dict[str, Any] = {}
    for arm in ("qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"):
        by_sid = {r["sample_id"]: r["predictions"] for r in r77_records if r["arm"] == arm}
        actual_recs = []
        oracle_cls_recs = []
        oracle_bg_recs = []
        gt_by_cls: Counter = Counter()
        geom_by_cls: Counter = Counter()
        conf: Counter = Counter()

        for sid, ginfo in sorted(gt_map.items()):
            gts = ginfo["boxes"]
            preds = by_sid[sid]
            for g in gts:
                gt_by_cls[g["label"]] += 1

            pairs = sorted(
                [(cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]), pi, gi) for pi, p in enumerate(preds) for gi, g in enumerate(gts) if cleanroom_box_iou(p["bbox"], g["bbox_xyxy"]) >= 0.50],
                reverse=True,
            )
            matched_p: Dict[int, int] = {}
            used_g = set()
            for _, pi, gi in pairs:
                if pi in matched_p or gi in used_g:
                    continue
                matched_p[pi] = gi
                used_g.add(gi)
                geom_by_cls[gts[gi]["label"]] += 1
                conf[(gts[gi]["label"], preds[pi]["label"])] += 1

            actual_recs.append({"case_id": sid, "query_kind": "six_class", "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in preds], "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0})
            oc_preds = []
            obg_preds = []
            for pi, p in enumerate(preds):
                if pi in matched_p:
                    gt_lbl = gts[matched_p[pi]]["label"]
                    oc_preds.append({"label": gt_lbl, "bbox_xyxy": p["bbox"], "score": p.get("score", 1.0)})
                    obg_preds.append({"label": p["label"], "bbox_xyxy": p["bbox"], "score": p.get("score", 1.0)})
                else:
                    oc_preds.append({"label": p["label"], "bbox_xyxy": p["bbox"], "score": p.get("score", 1.0)})
            oracle_cls_recs.append({"case_id": sid, "query_kind": "six_class", "predictions_in_scope": oc_preds, "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0})
            oracle_bg_recs.append({"case_id": sid, "query_kind": "six_class", "predictions_in_scope": obg_preds, "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0})

        sc25 = score_records_dual(actual_recs, gt_map, query_kind="six_class", iou_thresh=0.25, enforce_img_bounds=True)
        sc50 = score_records_dual(actual_recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        sc75 = score_records_dual(actual_recs, gt_map, query_kind="six_class", iou_thresh=0.75, enforce_img_bounds=True)
        sc_oc = score_records_dual(oracle_cls_recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        sc_obg = score_records_dual(oracle_bg_recs, gt_map, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
        assert all(x["dual_match_exact"] for x in (sc25, sc50, sc75, sc_oc, sc_obg))

        per_cls_decomp = {}
        for c in CANONICAL_SIX:
            tp = conf[(c, c)]
            gm = geom_by_cls[c]
            gt = gt_by_cls[c]
            wrong = {b: n for (a, b), n in conf.items() if a == c and b != c}
            per_cls_decomp[c] = {
                "gt": gt,
                "geom50_hits": gm,
                "tp": tp,
                "geom_recall": round(gm / max(1, gt), 4),
                "cls_acc_given_geom": round(tp / max(1, gm), 4),
                "confusions_given_geom": wrong,
            }

        out[arm] = {
            "actual_iou50": {"micro": sc50["engine_b_cleanroom"], "macro_f1": sc50["macro_f1"]},
            "iou25": {"micro": sc25["engine_b_cleanroom"], "macro_f1": sc25["macro_f1"]},
            "iou75": {"micro": sc75["engine_b_cleanroom"], "macro_f1": sc75["macro_f1"]},
            "oracle_classification_ceiling": {"micro": sc_oc["engine_b_cleanroom"], "macro_f1": sc_oc["macro_f1"]},
            "oracle_bg_filter_ceiling": {"micro": sc_obg["engine_b_cleanroom"], "macro_f1": sc_obg["macro_f1"]},
            "per_class_decomposition": per_cls_decomp,
        }
    return out


def main() -> None:
    R79_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    overlays_dir = R79_ARTIFACTS / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    in_doc = json.loads((INPUTS_DIR / "r79_robust_90_inputs_only.json").read_text(encoding="utf-8"))
    assert in_doc.get("gt_included") is False
    cases = in_doc["cases"]
    cases_by_id = {c["case_id"]: c for c in cases}

    q3_s1_props = json.loads((RAW_DIR / "r79_qwen3_s1_proposals.json").read_text(encoding="utf-8"))
    q2_s1_props = json.loads((RAW_DIR / "r79_qwen2_s1_proposals.json").read_text(encoding="utf-8"))
    q3_s2_in = json.loads((INPUTS_DIR / "r79_q3_s2_inputs_only.json").read_text(encoding="utf-8"))
    q2_s2_in = json.loads((INPUTS_DIR / "r79_q2_s2_inputs_only.json").read_text(encoding="utf-8"))

    q3_s1_calls = [json.loads(ln) for ln in (RAW_DIR / "r79_qwen3_s1_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q3_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r79_qwen3_s2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_s1_calls = [json.loads(ln) for ln in (RAW_DIR / "r79_qwen2_s1_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    q2_s2_calls = [json.loads(ln) for ln in (RAW_DIR / "r79_qwen2_s2_calls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    q3_2st_map = apply_stage2_case_map(q3_s2_in["proposals"], q3_s2_calls)
    q2_2st_map = apply_stage2_case_map(q2_s2_in["proposals"], q2_s2_calls)

    arm_maps = {
        "qwen3_s1_600": q3_s1_props,
        "qwen3_s1_600_crop7v3_pure": q3_2st_map,
        "qwen2_s1_600": q2_s1_props,
        "qwen2_s1_600_2stage_pure": q2_2st_map,
    }
    pred_records: List[Dict[str, Any]] = []
    for arm_id in ("qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"):
        cmap = arm_maps[arm_id]
        for c in cases:
            cid = c["case_id"]
            pred_records.append(
                {
                    "arm": arm_id,
                    "case_id": cid,
                    "condition": c["condition"],
                    "tile_key": c["tile_key"],
                    "predictions": cmap.get(cid, []),
                }
            )

    calls_out = R79_ARTIFACTS / "calls.jsonl"
    preds_out = R79_ARTIFACTS / "predictions.jsonl"
    all_calls = q3_s1_calls + q3_s2_calls + q2_s1_calls + q2_s2_calls
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r79_pre_gt_lock_v1",
        "round": "phase1_round79",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": file_sha256(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": file_sha256(preds_out)},
        },
    }
    (R79_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for info in lock_doc["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Open sealed GT strictly AFTER pre-GT lock SHA verification
    gt_by_case = json.loads((INPUTS_DIR / "sealed_r79_robust_90_gt.json").read_text(encoding="utf-8"))["gt_by_case"]
    gt_map = {cid: {"width": 768, "height": 768, "boxes": g["boxes"], "ignore": []} for cid, g in gt_by_case.items()}

    results_rows: List[Dict[str, Any]] = []
    robust_summary: Dict[str, Dict[str, Any]] = {}
    for arm_id in ("qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"):
        cmap = arm_maps[arm_id]
        robust_summary[arm_id] = {}
        clean_f1 = None
        for cond in CONDITIONS:
            sub_cids = [c["case_id"] for c in cases if c["condition"] == cond]
            recs = [
                {
                    "case_id": cid,
                    "query_kind": "six_class",
                    "predictions_in_scope": [{**p, "bbox_xyxy": p["bbox"]} for p in cmap.get(cid, [])],
                    "unauthorized_boxes": [],
                    "truncated": False,
                    "duplicate_count": 0,
                }
                for cid in sub_cids
            ]
            sub_gt = {cid: gt_map[cid] for cid in sub_cids}
            sc = score_records_dual(recs, sub_gt, query_kind="six_class", iou_thresh=0.50, enforce_img_bounds=True)
            assert sc["dual_match_exact"] is True, f"Dual-scorer mismatch on {arm_id}/{cond}"
            m = sc["engine_b_cleanroom"]
            if cond == "clean":
                clean_f1 = m["f1"]
            retention = round(m["f1"] / clean_f1, 4) if (clean_f1 and clean_f1 > 0.0) else 0.0
            results_rows.append(
                {
                    "round": "phase1_round79",
                    "arm": arm_id,
                    "condition": cond,
                    "gt_total": sc["gt_total"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "macro_f1_6cls": sc["macro_f1"],
                    "geom_1to1_tp": sc["geom_1to1_tp"],
                    "retention_vs_clean": retention,
                    "dual_match_exact": sc["dual_match_exact"],
                }
            )
            robust_summary[arm_id][cond] = {**m, "macro_f1": sc["macro_f1"], "geom_1to1_tp": sc["geom_1to1_tp"], "retention_vs_clean": retention}

    # Render 2 visual strips on first unseen tile
    rep_tile_key = cases[0]["tile_key"]
    render_degradation_strip(rep_tile_key, cases_by_id, gt_by_case, q3_2st_map, overlays_dir / "r79_qwen3_degradation_strip.png", "Qwen3-2Stage")
    render_degradation_strip(rep_tile_key, cases_by_id, gt_by_case, q2_2st_map, overlays_dir / "r79_qwen2_degradation_strip.png", "Qwen2-2Stage")

    # Part B: Formal 6-Family (583 GT) Error Ceiling Decomposition
    ceiling = compute_6fam_error_ceiling()
    (R79_ARTIFACTS / "error_ceiling_6fam_r79.json").write_text(json.dumps({"schema_version": "r79_error_ceiling_6fam_v1", "gt_total": 583, "models": ceiling}, indent=2), encoding="utf-8")

    costs_rows: List[Dict[str, Any]] = []
    for arm_n, mf in (
        ("qwen3_r79_robust_s1", "r79_qwen3_s1_meta.json"),
        ("qwen3_r79_robust_s2", "r79_qwen3_s2_meta.json"),
        ("qwen2_r79_robust_s1", "r79_qwen2_s1_meta.json"),
        ("qwen2_r79_robust_s2", "r79_qwen2_s2_meta.json"),
    ):
        im = json.loads((RAW_DIR / mf).read_text(encoding="utf-8"))
        costs_rows.append({"round": "phase1_round79", "arm": arm_n, "infer_calls": im["calls"], "infer_gpu_s": im["total_infer_s"], "load_s": im["load_s"], "infer_peak_vram_mib": im["peak_vram_mib"]})

    _write_csv(R79_ARTIFACTS / "results.csv", results_rows)
    _write_csv(R79_ARTIFACTS / "costs.csv", costs_rows)

    r79_sum = {"schema_version": "r79_summary_v1", "round": "phase1_round79", "all_dual_scorers_exact": True, "robustness": robust_summary, "error_ceiling_6fam": ceiling, "costs": costs_rows}
    (R79_ARTIFACTS / "r79_summary.json").write_text(json.dumps(r79_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 1 Round 79 — Simulated Mobile Robustness (90 Images) & 6-Family Error Ceiling (583 GT)",
        "",
        "## 1. Mobile-Capture Degradation Robustness (18 Unseen 6-Family Tiles × 5 Conditions)",
        "",
        "| Arm | Clean F1 | Blur σ=1.5 (Ret) | JPEG q=25 (Ret) | LowLight+Glare (Ret) | Perspective (Ret) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_id in ("qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"):
        rs = robust_summary[arm_id]
        lines.append(
            f"| **{arm_id}** | **{rs['clean']['f1']:.4f}** | "
            + " | ".join(f"{rs[c]['f1']:.4f} ({rs[c]['retention_vs_clean']:.2f})" for c in CONDITIONS[1:])
            + " |"
        )
    lines.extend(["", "## 2. 6-Family (583 GT) Formal Error Ceiling & IoU Spectrum", "", "| Arm | IoU≥0.25 F1 | IoU≥0.50 F1 | IoU≥0.75 F1 | Oracle-Cls Ceiling | Oracle-BG Ceiling |", "|---|---:|---:|---:|---:|---:|"])
    for arm_id, cd in ceiling.items():
        lines.append(
            f"| **{arm_id}** | {cd['iou25']['micro']['f1']:.4f} | **{cd['actual_iou50']['micro']['f1']:.4f}** | {cd['iou75']['micro']['f1']:.4f} | "
            f"**{cd['oracle_classification_ceiling']['micro']['f1']:.4f}** | {cd['oracle_bg_filter_ceiling']['micro']['f1']:.4f} |"
        )
    (R79_ARTIFACTS / "handoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in results_rows:
        print(f"ROBUST {r['arm']:28s} [{r['condition']:16s}]: TP={r['tp']:3d}/{r['gt_total']} FP={r['fp']:3d} F1={r['f1']:.4f} Ret={r['retention_vs_clean']:.2f}")
    for arm_id, cd in ceiling.items():
        print(f"CEILING {arm_id:28s}: IoU25={cd['iou25']['micro']['f1']:.4f} IoU50={cd['actual_iou50']['micro']['f1']:.4f} IoU75={cd['iou75']['micro']['f1']:.4f} OracleCls={cd['oracle_classification_ceiling']['micro']['f1']:.4f} OracleBG={cd['oracle_bg_filter_ceiling']['micro']['f1']:.4f}")
    print("LOCK_AND_SCORE_R79_OK")


if __name__ == "__main__":
    main()
