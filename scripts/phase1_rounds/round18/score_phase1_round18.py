"""Phase 1 Round 18 Independent CPU Scorer (4-Suite + FPIC12 Combined, SHA-256 Lock Verified)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R16_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round16-20261129\scripts"
for p in (R13_SCRIPTS, R16_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round16 import dedup_rows_diag  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round18-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")


def score_model(
    fics_rows, nat6_rows, extra6_rows, phone2_rows,
    fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt,
    base_fics_sc,
) -> Dict[str, Any]:
    fd_sc = score_qwen3_suite(fics_rows, fics_gt)
    n6_sc = score_qwen3_suite(nat6_rows, nat6_gt)
    ex_sc = score_qwen3_suite(extra6_rows, extra6_gt)
    f12_sc = score_qwen3_suite(nat6_rows + extra6_rows, fpic12_gt)
    ph_sc = score_qwen3_suite(phone2_rows, phone2_gt)

    gate_pass = (
        fd_sc["six_class"]["small_lt48_strict_tp"] > base_fics_sc["six_class"]["small_lt48_strict_tp"]
        and fd_sc["six_class"]["f1"] > base_fics_sc["six_class"]["f1"]
        and fd_sc["absent"]["fp_boxes"] <= 2
        and n6_sc["six_class"]["f1"] >= 0.2513
        and n6_sc["absent"]["fp_boxes"] <= 2
        and n6_sc["six_class"]["duplicates"] <= 5
    )
    return {
        "fics_dev6": fd_sc,
        "nat6": n6_sc,
        "fpic_extra6": ex_sc,
        "fpic12_combined": f12_sc,
        "phone2": ph_sc,
        "diag_dedup_iou85": {
            "fics_dev6_six": score_qwen3_suite(dedup_rows_diag(fics_rows), fics_gt)["six_class"],
            "nat6_six": score_qwen3_suite(dedup_rows_diag(nat6_rows), nat6_gt)["six_class"],
            "fpic12_six": score_qwen3_suite(dedup_rows_diag(nat6_rows + extra6_rows), fpic12_gt)["six_class"],
            "phone2_six": score_qwen3_suite(dedup_rows_diag(phone2_rows), phone2_gt)["six_class"],
        },
        "gate_pass": gate_pass,
    }


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round18_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock["raw_inference_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"
    for k, info in lock["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))
    r5_gt = json.loads(R5_GT.read_text(encoding="utf-8"))
    r6_gt = json.loads(R6_GT.read_text(encoding="utf-8"))
    fpic12_gt = {**r5_gt, **r6_gt}
    extra6_gt = {k: v for k, v in fpic12_gt.items() if k not in nat6_gt}
    assert len(fpic12_gt) == 36 and len(extra6_gt) == 18

    r4_gt_all = json.loads(R4_GT.read_text(encoding="utf-8"))
    phone2_gt = {k: v for k, v in r4_gt_all.items() if "phone" in k.lower()}
    assert len(phone2_gt) == 6

    r5_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    r4_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r4_qwen3_base_highres"]["path"]))
    base_fics_rows = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
    base_nat6_rows = [r for r in (r5_base + r6_base) if r["case_id"] in nat6_gt]
    base_extra6_rows = [r for r in (r5_base + r6_base) if r["case_id"] in extra6_gt]
    base_phone2_rows = [r for r in r4_base if r["case_id"] in phone2_gt]

    base_fics_sc = score_qwen3_suite(base_fics_rows, fics_gt)
    scores: Dict[str, Any] = {
        "bf16_base": score_model(
            base_fics_rows, base_nat6_rows, base_extra6_rows, base_phone2_rows,
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fics_sc,
        ),
        "r17_armB_step128": score_model(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_nat6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"]["r17_armB_step128_ext_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"]["r17_armB_step128_ext_phone2"]["path"])),
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fics_sc,
        ),
    }

    for t in ("r18_step160", "r18_step192"):
        scores[t] = score_model(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_nat6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_phone2"]["path"])),
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fics_sc,
        )

    (ART_DIR / "phase1_round18_qwen3_scale384_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round18_qwen3_scored_v1", "results": scores}, indent=2) + "\n", encoding="utf-8"
    )
    print("R18_SCORING_OK")


if __name__ == "__main__":
    main()
