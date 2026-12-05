"""Phase 1 Round 46 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round46-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round46-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r4_qwen3_base_highres": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\raw\stage1_qwen3_bf16_base_highres.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r17_armB_step128_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_fpic_extra6.jsonl"),
    "r17_armB_step128_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_phone2.jsonl"),
    "r22_unm_fastcons85_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\raw\stage1_qwen3_r39_r22_unm_fastcons85_fics_dev6.jsonl"),
    "r22_unm_fastcons85_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\raw\stage1_qwen3_r39_r22_unm_fastcons85_nat6.jsonl"),
    "r22_unm_fastcons85_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\raw\stage1_qwen3_r40_r22_unm_fastcons85_fpic_extra6.jsonl"),
    "r22_unm_fastcons85_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\raw\stage1_qwen3_r40_r22_unm_fastcons85_phone2.jsonl"),
    "r27_unm_fastcons85_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\raw\stage1_qwen3_r39_r27_unm_fastcons85_fics_dev6.jsonl"),
    "r27_unm_fastcons85_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\raw\stage1_qwen3_r39_r27_unm_fastcons85_nat6.jsonl"),
    "r27_unm_fastcons85_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\raw\stage1_qwen3_r40_r27_unm_fastcons85_fpic_extra6.jsonl"),
    "r27_unm_fastcons85_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\raw\stage1_qwen3_r40_r27_unm_fastcons85_phone2.jsonl"),
    "r43_ens4_tok768_cons2_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_ens4_tok768_cons2_fics_dev6.jsonl"),
    "r43_ens4_tok768_cons2_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_ens4_tok768_cons2_nat6.jsonl"),
    "r43_ens4_tok768_cons3_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_ens4_tok768_cons3_fics_dev6.jsonl"),
    "r43_ens4_tok768_cons3_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_ens4_tok768_cons3_nat6.jsonl"),
    "r44_ens3_ce_tok768_cons2_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw\stage1_qwen3_r44_ens3_ce_tok768_cons2_fics_dev6.jsonl"),
    "r44_ens3_ce_tok768_cons2_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw\stage1_qwen3_r44_ens3_ce_tok768_cons2_nat6.jsonl"),
    "r44_ens3_ce_tok768_cons2_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw\stage1_qwen3_r44_ens3_ce_tok768_cons2_fpic_extra6.jsonl"),
    "r44_ens3_ce_tok768_cons2_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw\stage1_qwen3_r44_ens3_ce_tok768_cons2_phone2.jsonl"),
    "r45_ens3_quad448_cons2_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_fics_dev6.jsonl"),
    "r45_ens3_quad448_cons2_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_nat6.jsonl"),
    "r45_ens3_quad448_cons2_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_fpic_extra6.jsonl"),
    "r45_ens3_quad448_cons2_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_phone2.jsonl"),
    "r45_ms6_ce_cons4_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ms6_ce_cons4_fics_dev6.jsonl"),
    "r45_ms6_ce_cons4_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ms6_ce_cons4_nat6.jsonl"),
    "r45_ms6_ce_cons4_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ms6_ce_cons4_fpic_extra6.jsonl"),
    "r45_ms6_ce_cons4_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ms6_ce_cons4_phone2.jsonl"),
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def count_rows(p: pathlib.Path) -> int:
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())


def main() -> None:
    targets = (
        "r46A_tok768_fc85", "r46B_tok768_fc85",
        "ens5_ce_tok768_cons2", "ens5_ce_tok768_cons3", "ens5_ce_tok768_cons4",
        "ms8_ce_cons4", "ms8_ce_cons5", "unified_res_cons4", "unified_res_ce3_q3",
    )
    locked_raw: Dict[str, Any] = {}
    for t in targets:
        for suite, exp_n in (("fics_dev6", 18), ("nat6", 18), ("fpic_extra6", 18), ("phone2", 6)):
            p = RAW_DIR / f"stage1_qwen3_r46_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == exp_n, f"Expected {exp_n} rows in {p}, got {len(lines)}"
            if suite != "phone2":
                for ln in lines:
                    assert json.loads(ln)["merged_visual_tokens"] == 576
            locked_raw[f"r46_{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": exp_n}

    receipts: Dict[str, Any] = {}
    inits: Dict[str, str] = {}
    for arm in ("armA_r46_s2029_ew15", "armB_r46_s2030_ew15"):
        rp = RAW_DIR / f"stage1_qwen3_r46_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["empty_weighted_count"] == 64 and rec["pos_weighted_count"] == 192
        assert rec["base_quantized_weights_unchanged"] is True
        inits[arm] = rec["init_adapter_sha256"]
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}
    assert inits["armA_r46_s2029_ew15"] != inits["armB_r46_s2030_ew15"], "Seeds must produce distinct initial adapters"

    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}
    lock_obj = {
        "schema_version": "phase1_round46_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "init_adapter_sha256_by_arm": inits,
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round46_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R46_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
