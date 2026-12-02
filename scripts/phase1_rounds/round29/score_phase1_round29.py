"""Phase 1 Round 29 Independent CPU Scorer (2-Suite + 4-Suite R28_ew125_ng24 Benchmark, SHA-256 Lock Verified)."""
from __future__ import annotations

import json
import pathlib
import sys

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R18_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
for p in (R13_SCRIPTS, R18_SCRIPTS, R19_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round18 import score_model  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round29-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round29_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock["raw_inference_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"
    for k, info in lock["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))
    fpic12_gt = {**json.loads(R5_GT.read_text(encoding="utf-8")), **json.loads(R6_GT.read_text(encoding="utf-8"))}
    extra6_gt = {k: v for k, v in fpic12_gt.items() if k not in nat6_gt}
    phone2_gt = {k: v for k, v in json.loads(R4_GT.read_text(encoding="utf-8")).items() if "phone" in k.lower()}

    r5_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    r4_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r4_qwen3_base_highres"]["path"]))
    base_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
    base_n6 = [r for r in (r5_base + r6_base) if r["case_id"] in nat6_gt]
    base_ex = [r for r in (r5_base + r6_base) if r["case_id"] in extra6_gt]
    base_ph = [r for r in r4_base if r["case_id"] in phone2_gt]
    base_fd_sc = score_qwen3_suite(base_fd, fics_gt)

    r17_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_fics_dev6"]["path"]))
    r17_n6 = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_nat6"]["path"]))
    r22_ng_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_fics_dev6"]["path"]))
    r22_ng_n6 = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_nat6"]["path"]))
    r27_ng_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r27_armA_step128_ng24_fics_dev6"]["path"]))
    r27_ng_n6 = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r27_armA_step128_ng24_nat6"]["path"]))
    r28_ng_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r28_armA_step128_ng24_fics_dev6"]["path"]))
    r28_ng_n6 = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r28_armA_step128_ng24_nat6"]["path"]))

    track1 = {
        "bf16_base": eval_track1(base_fd, base_n6, fics_gt, nat6_gt, base_fd_sc),
        "r17_armB_step128": eval_track1(r17_fd, r17_n6, fics_gt, nat6_gt, base_fd_sc),
        "r22_armA_step128_ng24": eval_track1(r22_ng_fd, r22_ng_n6, fics_gt, nat6_gt, base_fd_sc),
        "r27_armA_step128_ng24": eval_track1(r27_ng_fd, r27_ng_n6, fics_gt, nat6_gt, base_fd_sc),
        "r28_armA_step128_ng24": eval_track1(r28_ng_fd, r28_ng_n6, fics_gt, nat6_gt, base_fd_sc),
    }
    for t in ("armA_step128_ng24", "armB_step128_ng24", "soup_r22_r27_5050_ng24", "soup_r22_r27_r28_eq3_ng24"):
        track1[t] = eval_track1(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r29_{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r29_{t}_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        )

    suite4 = {
        "bf16_base": score_model(base_fd, base_n6, base_ex, base_ph, fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fd_sc),
        "r17_armB_step128": score_model(
            r17_fd, r17_n6,
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_phone2"]["path"])),
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fd_sc,
        ),
        "r22_armA_step128_ng24": score_model(
            r22_ng_fd, r22_ng_n6,
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_phone2"]["path"])),
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fd_sc,
        ),
        "r28_armA_step128_ng24": score_model(
            r28_ng_fd, r28_ng_n6,
            load_jsonl(pathlib.Path(lock["raw_inference_files"]["r29_r28_armA_step128_ng24_ext_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"]["r29_r28_armA_step128_ng24_ext_phone2"]["path"])),
            fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fd_sc,
        ),
    }

    (ART_DIR / "phase1_round29_qwen3_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round29_qwen3_scored_v1", "track1_2suite": track1, "suite4_benchmark": suite4}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("R29_SCORING_OK")


if __name__ == "__main__":
    main()
