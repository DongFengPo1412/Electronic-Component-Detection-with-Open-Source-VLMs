"""Phase 1 Round 43 Independent CPU Scorer."""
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

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round43-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round43_pre_gt_lock.json").read_text(encoding="utf-8"))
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

    def _eval2(fd_rows, n6_rows):
        res = eval_track1(fd_rows, n6_rows, fics_gt, nat6_gt, base_fd_sc)
        res["per_class_six"] = {"fics_dev6": per_class_six(fd_rows, fics_gt), "nat6": per_class_six(n6_rows, nat6_gt)}
        res["fp_breakdown"] = {"fics_dev6": fp_iou_breakdown(fd_rows, fics_gt), "nat6": fp_iou_breakdown(n6_rows, nat6_gt)}
        return res

    track1: Dict[str, Any] = {"bf16_base": _eval2(base_fd, base_n6)}
    for prefix in (
        "r17_armB_step128",
        "r22_armA_step128_ng24",
        "r27_armA_step128_ng24",
        "r39_r22_unm_fastcons85",
        "r39_r27_unm_fastcons85",
        "r39_r35B128_unm_fastcons85",
        "r41_ens3_unm_cons2",
    ):
        track1[prefix] = _eval2(
            load_jsonl(pathlib.Path(lock["reused_locked_files"][f"{prefix}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"][f"{prefix}_nat6"]["path"])),
        )

    for t in (
        "r22_tok768_fc85",
        "r27_tok768_fc85",
        "armA_tok768_fc85",
        "armB_tok768_fc85",
        "ens4_tok768_cons2",
        "ens4_tok768_cons3",
        "ens2_r22_r27_tok768_cons2",
    ):
        track1[t] = _eval2(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r43_{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r43_{t}_nat6"]["path"])),
        )

    report = {
        "schema_version": "phase1_round43_eval_report_v1",
        "track1": track1,
    }
    (ART_DIR / "phase1_round43_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("R43_SCORING_OK")
    for k, v in track1.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        print(
            f"{k:26s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={v['fics_dev6']['absent']['fp_boxes']:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={v['nat6']['absent']['fp_boxes']:2d} dup={n6['duplicates']:2d} | gate={v['gate_pass']}"
        )


if __name__ == "__main__":
    main()
