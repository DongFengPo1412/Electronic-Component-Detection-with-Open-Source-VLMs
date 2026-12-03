"""Phase 1 Round 36 Independent CPU Scorer."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R35_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\scripts"
for p in (R13_SCRIPTS, R19_SCRIPTS, R35_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402
from score_phase1_round35 import fp_iou_breakdown, per_class_six  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round36-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round36_pre_gt_lock.json").read_text(encoding="utf-8"))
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

    targets = ("r28_quad512_wbf", "r28_quad448_wbf", "r22_quad512_wbf", "r27_quad512_wbf", "r35_armB_step96_ng24")
    for t in targets:
        results[t] = _eval(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r36_{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r36_{t}_nat6"]["path"])),
        )

    (ART_DIR / "phase1_round36_qwen3_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round36_qwen3_scored_v1", "results": results}, indent=2) + "\n", encoding="utf-8"
    )
    for k, v in results.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        fd_pr, n6_pr = v["fics_dev6"]["present"]["f1"], v["nat6"]["present"]["f1"]
        fd_abs, n6_abs = v["fics_dev6"]["absent"]["fp_boxes"], v["nat6"]["absent"]["fp_boxes"]
        fd_near = v["fp_breakdown"]["fics_dev6"]["six_fp_iou"]["near_0.3_0.5"]
        n6_near = v["fp_breakdown"]["nat6"]["six_fp_iou"]["near_0.3_0.5"]
        print(
            f"{k:22s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={fd_abs:2d} pr={fd_pr:.3f} near={fd_near:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={n6_abs:2d} dup={n6['duplicates']:2d} pr={n6_pr:.3f} near={n6_near:2d} | gate={v['gate_pass']}"
        )
    print("R36_SCORING_OK")


if __name__ == "__main__":
    main()
