"""Phase 1 Round 54 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round54-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r4_qwen3_base_highres": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\raw\stage1_qwen3_bf16_base_highres.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r17_armB_step128_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_fpic_extra6.jsonl"),
    "r17_armB_step128_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_phone2.jsonl"),
    "r51_u8_p2_fb60_tta4_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\raw\stage1_qwen3_r51_r51_u8_p2_fb60_tta4_fics_dev6.jsonl"),
    "r51_u8_p2_fb60_tta4_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\raw\stage1_qwen3_r51_r51_u8_p2_fb60_tta4_nat6.jsonl"),
    "r51_u8_p2_fb60_tta4_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\raw\stage1_qwen3_r51_r51_u8_p2_fb60_tta4_fpic_extra6.jsonl"),
    "r51_u8_p2_fb60_tta4_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\raw\stage1_qwen3_r51_r51_u8_p2_fb60_tta4_phone2.jsonl"),
    "r52_ens4_p1_rot0_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p1_rot0_fics_dev6.jsonl"),
    "r52_ens4_p1_rot0_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p1_rot0_nat6.jsonl"),
    "r52_ens4_p1_rot0_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p1_rot0_fpic_extra6.jsonl"),
    "r52_ens4_p1_rot0_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p1_rot0_phone2.jsonl"),
    "r52_ens4_p2_tta4_p55_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p2_tta4_p55_fics_dev6.jsonl"),
    "r52_ens4_p2_tta4_p55_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p2_tta4_p55_nat6.jsonl"),
    "r52_ens4_p2_tta4_p55_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p2_tta4_p55_fpic_extra6.jsonl"),
    "r52_ens4_p2_tta4_p55_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4_p2_tta4_p55_phone2.jsonl"),
    "r52_ens4w_p2_tta4_p55_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4w_p2_tta4_p55_fics_dev6.jsonl"),
    "r52_ens4w_p2_tta4_p55_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4w_p2_tta4_p55_nat6.jsonl"),
    "r52_ens4w_p2_tta4_p55_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4w_p2_tta4_p55_fpic_extra6.jsonl"),
    "r52_ens4w_p2_tta4_p55_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw\stage1_qwen3_r52_r52_ens4w_p2_tta4_p55_phone2.jsonl"),
    "r53_u10_ens4_p1_rot0_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4_p1_rot0_fics_dev6.jsonl"),
    "r53_u10_ens4_p1_rot0_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4_p1_rot0_nat6.jsonl"),
    "r53_u10_ens4_p1_rot0_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4_p1_rot0_fpic_extra6.jsonl"),
    "r53_u10_ens4_p1_rot0_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4_p1_rot0_phone2.jsonl"),
    "r53_u10_ens4w_p2_tta4_p55_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4w_p2_tta4_p55_fics_dev6.jsonl"),
    "r53_u10_ens4w_p2_tta4_p55_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4w_p2_tta4_p55_nat6.jsonl"),
    "r53_u10_ens4w_p2_tta4_p55_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4w_p2_tta4_p55_fpic_extra6.jsonl"),
    "r53_u10_ens4w_p2_tta4_p55_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129\raw\stage1_qwen3_r53_r53_u10_ens4w_p2_tta4_p55_phone2.jsonl"),
}

TARGETS_4 = (
    "r54_r50_u10_asym70",
    "r54_ref2_u8_p1_rot0",
    "r54_ref2_u8_p2_tta4_p55",
    "r54_ref2_u10_p2_tta4",
    "r54_ref2_u10_p2_tta4_p55",
    "r54_ref2_u10_p2_tta4_p60",
    "r54_ref2_u10_p2_asym70",
    "r54_ref2_u10_p2_ens4w_p55",
    "r54_grand4x4_u8_p2_p55",
    "r54_grand4x4_u10_p2_p55",
    "r54_grand4x4_u10_p2_asym70",
    "r54_grand4x4_u10_p2_p60",
)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def count_rows(p: pathlib.Path) -> int:
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())


def main() -> None:
    locked_raw: Dict[str, Any] = {}
    for name, fname in (
        ("armA_p1", "stage1_qwen3_r54_armA_r54_ref2_vis_s54_p1_refined.json"),
        ("armB_p1", "stage1_qwen3_r54_armB_r54_ref2_vis_s55_p1_refined.json"),
        ("armA_p2", "stage1_qwen3_r54_armA_r54_ref2_vis_s54_p2_refined.json"),
        ("armB_p2", "stage1_qwen3_r54_armB_r54_ref2_vis_s55_p2_refined.json"),
        ("ver4_tta4", "stage1_qwen3_r54_ver4_tta4.json"),
    ):
        p = RAW_DIR / fname
        assert p.exists()
        locked_raw[name] = {"path": str(p), "sha256": sha256_file(p)}

    for t in TARGETS_4:
        for suite, exp_n in (("fics_dev6", 18), ("nat6", 18), ("fpic_extra6", 18), ("phone2", 6)):
            p = RAW_DIR / f"stage1_qwen3_r54_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == exp_n
            if suite != "phone2":
                for ln in lines:
                    assert json.loads(ln)["merged_visual_tokens"] == 576
            locked_raw[f"{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": exp_n}

    receipts: Dict[str, Any] = {}
    for arm in ("armA_r54_ref2_vis_s54", "armB_r54_ref2_vis_s55"):
        rp = RAW_DIR / f"stage1_qwen3_r54_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["base_quantized_weights_unchanged"] is True
        assert rec["saved_checkpoints"]["step_400"]["visual_deltaW_fro"] > 0.0
        assert rec["vis_nonzero_grads_step1"] >= 104
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}

    reused_locked = {
        k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)}
        for k, p in REUSED_FILES.items()
    }
    lock_obj = {
        "schema_version": "phase1_round54_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round54_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R54_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}", flush=True)


if __name__ == "__main__":
    main()
