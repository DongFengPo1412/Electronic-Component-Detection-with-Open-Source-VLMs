"""Phase 1 Round 57 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129")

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
    "r54_grand4x4_u10_p2_asym70_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129\raw\stage1_qwen3_r54_r54_grand4x4_u10_p2_asym70_fics_dev6.jsonl"),
    "r54_grand4x4_u10_p2_asym70_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129\raw\stage1_qwen3_r54_r54_grand4x4_u10_p2_asym70_nat6.jsonl"),
    "r54_grand4x4_u10_p2_asym70_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129\raw\stage1_qwen3_r54_r54_grand4x4_u10_p2_asym70_fpic_extra6.jsonl"),
    "r54_grand4x4_u10_p2_asym70_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129\raw\stage1_qwen3_r54_r54_grand4x4_u10_p2_asym70_phone2.jsonl"),
    "r55_ens6_u8_p2_p55_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u8_p2_p55_fics_dev6.jsonl"),
    "r55_ens6_u8_p2_p55_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u8_p2_p55_nat6.jsonl"),
    "r55_ens6_u8_p2_p55_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u8_p2_p55_fpic_extra6.jsonl"),
    "r55_ens6_u8_p2_p55_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u8_p2_p55_phone2.jsonl"),
    "r55_ens6_u10_p2_asym70_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u10_p2_asym70_fics_dev6.jsonl"),
    "r55_ens6_u10_p2_asym70_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u10_p2_asym70_nat6.jsonl"),
    "r55_ens6_u10_p2_asym70_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u10_p2_asym70_fpic_extra6.jsonl"),
    "r55_ens6_u10_p2_asym70_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw\stage1_qwen3_r55_r55_ens6_u10_p2_asym70_phone2.jsonl"),
    "r56_dual50_ens4_u10_p50_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129\raw\stage1_qwen3_r56_r56_dual50_ens4_u10_p50_fics_dev6.jsonl"),
    "r56_dual50_ens4_u10_p50_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129\raw\stage1_qwen3_r56_r56_dual50_ens4_u10_p50_nat6.jsonl"),
    "r56_dual50_ens4_u10_p50_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129\raw\stage1_qwen3_r56_r56_dual50_ens4_u10_p50_fpic_extra6.jsonl"),
    "r56_dual50_ens4_u10_p50_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129\raw\stage1_qwen3_r56_r56_dual50_ens4_u10_p50_phone2.jsonl"),
}

TARGETS_4 = (
    "r57_v384_u8_p55",
    "r57_v384_u10_a70",
    "r57_v384_u10_p50_a65",
    "r57_ens8_u8_p55",
    "r57_ens8_u8_p52",
    "r57_ens8_u10_a70",
    "r57_ens8_u10_p52_a68",
    "r57_ens8hr_u8_p55",
    "r57_ens8hr_u10_a70",
    "r57_ens8hr_u10_wbf_a70",
    "r57_ens6dom_u8_p55",
    "r57_ens6dom_u10_a70",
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
    for name, p in (
        ("r57_p2_eval_boxes", CACHE_DIR / "r57_p2_eval_boxes.json"),
        ("r57_ver384_tta4", RAW_DIR / "stage1_qwen3_r57_ver384_tta4.json"),
    ):
        assert p.exists()
        locked_raw[name] = {"path": str(p), "sha256": sha256_file(p)}

    for t in TARGETS_4:
        for suite, exp_n in (("fics_dev6", 18), ("nat6", 18), ("fpic_extra6", 18), ("phone2", 6)):
            p = RAW_DIR / f"stage1_qwen3_r57_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == exp_n
            if suite != "phone2":
                for ln in lines:
                    assert json.loads(ln)["merged_visual_tokens"] == 576
            locked_raw[f"{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": exp_n}

    receipts: Dict[str, Any] = {}
    for arm in ("armA_r57_ver384_vis_s58", "armB_r57_ver384_vis_s59"):
        rp = RAW_DIR / f"stage1_qwen3_r57_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["merged_visual_tokens"] == 144
        assert rec["base_quantized_weights_unchanged"] is True
        assert rec["saved_checkpoints"]["step_500"]["visual_deltaW_fro"] > 0.0
        assert rec["vis_nonzero_grads_step1"] >= 104
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}

    reused_locked = {
        k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)}
        for k, p in REUSED_FILES.items()
    }
    lock_obj = {
        "schema_version": "phase1_round57_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round57_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R57_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}", flush=True)


if __name__ == "__main__":
    main()
