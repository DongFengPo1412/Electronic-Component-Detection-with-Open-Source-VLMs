"""Phase 1 Round 50 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round50-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r4_qwen3_base_highres": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\raw\stage1_qwen3_bf16_base_highres.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r17_armB_step128_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_fpic_extra6.jsonl"),
    "r17_armB_step128_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_phone2.jsonl"),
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
    "r49_s2_ms6c2_ens2_map_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_fics_dev6.jsonl"),
    "r49_s2_ms6c2_ens2_map_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_nat6.jsonl"),
    "r49_s2_ms6c2_ens2_map_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_fpic_extra6.jsonl"),
    "r49_s2_ms6c2_ens2_map_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_phone2.jsonl"),
    "r49_s2_quad_ens2_map_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_fics_dev6.jsonl"),
    "r49_s2_quad_ens2_map_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_nat6.jsonl"),
    "r49_s2_quad_ens2_map_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_fpic_extra6.jsonl"),
    "r49_s2_quad_ens2_map_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_phone2.jsonl"),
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
    locked_raw: Dict[str, Any] = {}
    for name, fname in (
        ("armA_refined", "stage1_qwen3_r50_armA_r50_refiner_vis_s50_refined.json"),
        ("armB_refined", "stage1_qwen3_r50_armB_r50_refiner_vis_s51_refined.json"),
        ("r49ver_on_refined", "stage1_qwen3_r50_r49ver_on_refined.json"),
    ):
        p = RAW_DIR / fname
        assert p.exists()
        locked_raw[name] = {"path": str(p), "sha256": sha256_file(p)}

    targets_4 = (
        "r50_ms6c2_refA", "r50_ms6c2_refB", "r50_ms6c2_refEns_agree",
        "r50_ms6c2_refEns_r49ver", "r50_ms6c2_refAgree_r49ver",
        "r50_quad_refEns_r49ver", "r50_quad_refAgree_r49ver",
        "r50_router_refEns_r49ver", "r50_ens3ce_refEns_r49ver",
    )
    for t in targets_4:
        for suite, exp_n in (("fics_dev6", 18), ("nat6", 18), ("fpic_extra6", 18), ("phone2", 6)):
            p = RAW_DIR / f"stage1_qwen3_r50_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == exp_n
            if suite != "phone2":
                for ln in lines:
                    assert json.loads(ln)["merged_visual_tokens"] == 576
            locked_raw[f"{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": exp_n}

    for suite in ("fics_dev6", "nat6"):
        p = RAW_DIR / f"stage1_qwen3_r50_r50_r43e4c2_refEns_r49ver_{suite}.jsonl"
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 18
        for ln in lines:
            assert json.loads(ln)["merged_visual_tokens"] == 576
        locked_raw[f"r50_r43e4c2_refEns_r49ver_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": 18}

    receipts: Dict[str, Any] = {}
    for arm in ("armA_r50_refiner_vis_s50", "armB_r50_refiner_vis_s51"):
        rp = RAW_DIR / f"stage1_qwen3_r50_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["base_quantized_weights_unchanged"] is True
        assert rec["saved_checkpoints"]["step_375"]["visual_deltaW_fro"] > 0.0
        assert rec["vis_nonzero_grads_step1"] >= 104
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}

    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}
    lock_obj = {
        "schema_version": "phase1_round50_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round50_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R50_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
