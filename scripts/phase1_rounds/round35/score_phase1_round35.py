"""Phase 1 Round 35 Independent CPU Scorer (Track 1 + Per-Class Six + FP IoU & Absent-Class Breakdown)."""
from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any, Dict, List

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
for p in (R12_SCRIPTS, R13_SCRIPTS, R19_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_phase1_round12_protocol import SIX_CLASSES  # noqa: E402
from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round35-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")


def _iou(a: List[float], b: List[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def per_class_six(rows: List[Dict[str, Any]], gt: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    tp, pred, gtc = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        if r["query_kind"] != "six_class":
            continue
        gboxes = gt[r["case_id"]].get("gt_boxes", gt[r["case_id"]].get("boxes", []))
        used = set()
        for pb in r["predictions_in_scope"]:
            pred[pb["label"]] += 1
            best_i, best_j = 0.0, -1
            for j, gb in enumerate(gboxes):
                if j in used or gb["label"] != pb["label"]:
                    continue
                v = _iou(pb["bbox_xyxy"], gb["bbox_xyxy"])
                if v >= 0.5 and v > best_i:
                    best_i, best_j = v, j
            if best_j >= 0:
                used.add(best_j)
                tp[pb["label"]] += 1
        for gb in gboxes:
            gtc[gb["label"]] += 1
    return {c: {"tp": int(tp[c]), "pred": int(pred[c]), "gt": int(gtc[c])} for c in SIX_CLASSES}


def fp_iou_breakdown(rows: List[Dict[str, Any]], gt: Dict[str, Any]) -> Dict[str, Any]:
    counts = {"near_0.3_0.5": 0, "low_0.1_0.3": 0, "cls_mismatch_ge_0.5": 0, "bg_lt_0.1": 0}
    abs_by_cls: Dict[str, int] = collections.Counter()
    for r in rows:
        qk = r["query_kind"]
        if qk.startswith("absent_"):
            n_fp = len(r["predictions_in_scope"])
            if n_fp > 0:
                tlabel = r.get("target_label") or qk
                abs_by_cls[tlabel] += n_fp
            continue
        if qk != "six_class":
            continue
        gboxes = gt[r["case_id"]].get("gt_boxes", gt[r["case_id"]].get("boxes", []))
        used = set()
        unmatched = []
        for pb in r["predictions_in_scope"]:
            best_i, best_j = 0.0, -1
            for j, gb in enumerate(gboxes):
                if j in used or gb["label"] != pb["label"]:
                    continue
                v = _iou(pb["bbox_xyxy"], gb["bbox_xyxy"])
                if v >= 0.5 and v > best_i:
                    best_i, best_j = v, j
            if best_j >= 0:
                used.add(best_j)
            else:
                unmatched.append(pb)
        for pb in unmatched:
            same_max = max((_iou(pb["bbox_xyxy"], gb["bbox_xyxy"]) for gb in gboxes if gb["label"] == pb["label"]), default=0.0)
            diff_max = max((_iou(pb["bbox_xyxy"], gb["bbox_xyxy"]) for gb in gboxes if gb["label"] != pb["label"]), default=0.0)
            if same_max >= 0.3:
                counts["near_0.3_0.5"] += 1
            elif diff_max >= 0.5:
                counts["cls_mismatch_ge_0.5"] += 1
            elif same_max >= 0.1:
                counts["low_0.1_0.3"] += 1
            else:
                counts["bg_lt_0.1"] += 1
    return {"six_fp_iou": counts, "absent_fp_by_class": dict(abs_by_cls)}


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round35_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock["raw_inference_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"
    for k, info in lock["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))

    r5_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    base_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
    base_n6 = [r for r in (r5_base + r6_base) if r["case_id"] in nat6_gt]
    base_fd_sc = score_qwen3_suite(base_fd, fics_gt)

    def _eval(fd_rows, n6_rows):
        res = eval_track1(fd_rows, n6_rows, fics_gt, nat6_gt, base_fd_sc)
        res["per_class_six"] = {"fics_dev6": per_class_six(fd_rows, fics_gt), "nat6": per_class_six(n6_rows, nat6_gt)}
        res["fp_breakdown"] = {"fics_dev6": fp_iou_breakdown(fd_rows, fics_gt), "nat6": fp_iou_breakdown(n6_rows, nat6_gt)}
        return res

    results: Dict[str, Any] = {"bf16_base": _eval(base_fd, base_n6)}
    for prefix in ("r17_armB_step128", "r22_armA_step128_ng24", "r27_armA_step128_ng24", "r28_armA_step128_ng24"):
        results[prefix] = _eval(
            load_jsonl(pathlib.Path(lock["reused_locked_files"][f"{prefix}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"][f"{prefix}_nat6"]["path"])),
        )

    targets = ("armA_step128_ng24", "armB_step128_ng24", "r27_armA_step128_ng18", "r22_armA_step128_ng18")
    for t in targets:
        results[t] = _eval(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r35_{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r35_{t}_nat6"]["path"])),
        )

    (ART_DIR / "phase1_round35_qwen3_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round35_qwen3_scored_v1", "results": results}, indent=2) + "\n", encoding="utf-8"
    )
    for k, v in results.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        fd_abs = v["fics_dev6"]["absent"]["fp_boxes"]
        n6_abs = v["nat6"]["absent"]["fp_boxes"]
        fd_near = v["fp_breakdown"]["fics_dev6"]["six_fp_iou"]["near_0.3_0.5"]
        n6_near = v["fp_breakdown"]["nat6"]["six_fp_iou"]["near_0.3_0.5"]
        print(
            f"{k:24s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={fd_abs:2d} near={fd_near:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={n6_abs:2d} dup={n6['duplicates']:2d} near={n6_near:2d} | gate={v['gate_pass']}"
        )
    print("R35_SCORING_OK")


if __name__ == "__main__":
    main()
