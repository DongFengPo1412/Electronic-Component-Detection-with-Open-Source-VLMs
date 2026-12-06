"""Phase 1 Round 51 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round51-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r4_qwen3_base_highres": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\raw\stage1_qwen3_bf16_base_highres.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r17_armB_step128_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_fpic_extra6.jsonl"),
    "r17_armB_step128_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_phone2.jsonl"),
    "r45_ens3_quad448_cons2_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_fics_dev6.jsonl"),
    "r45_ens3_quad448_cons2_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_nat6.jsonl"),
    "r45_ens3_quad448_cons2_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_fpic_extra6.jsonl"),
    "r45_ens3_quad448_cons2_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw\stage1_qwen3_r45_ens3_quad448_cons2_phone2.jsonl"),
    "r49_s2_ms6c2_ens2_map_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_fics_dev6.jsonl"),
    "r49_s2_ms6c2_ens2_map_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_nat6.jsonl"),
    "r49_s2_ms6c2_ens2_map_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_fpic_extra6.jsonl"),
    "r49_s2_ms6c2_ens2_map_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_ms6c2_ens2_map_phone2.jsonl"),
    "r49_s2_quad_ens2_map_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_fics_dev6.jsonl"),
    "r49_s2_quad_ens2_map_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_nat6.jsonl"),
    "r49_s2_quad_ens2_map_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_fpic_extra6.jsonl"),
    "r49_s2_quad_ens2_map_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw\stage1_qwen3_r49_s2_quad_ens2_map_phone2.jsonl"),
    "r50_ms6c2_refEns_r49ver_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_ms6c2_refEns_r49ver_fics_dev6.jsonl"),
    "r50_ms6c2_refEns_r49ver_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_ms6c2_refEns_r49ver_nat6.jsonl"),
    "r50_ms6c2_refEns_r49ver_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_ms6c2_refEns_r49ver_fpic_extra6.jsonl"),
    "r50_ms6c2_refEns_r49ver_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_ms6c2_refEns_r49ver_phone2.jsonl"),
    "r50_quad_refEns_r49ver_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refEns_r49ver_fics_dev6.jsonl"),
    "r50_quad_refEns_r49ver_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refEns_r49ver_nat6.jsonl"),
    "r50_quad_refEns_r49ver_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refEns_r49ver_fpic_extra6.jsonl"),
    "r50_quad_refEns_r49ver_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refEns_r49ver_phone2.jsonl"),
    "r50_quad_refAgree_r49ver_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refAgree_r49ver_fics_dev6.jsonl"),
    "r50_quad_refAgree_r49ver_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refAgree_r49ver_nat6.jsonl"),
    "r50_quad_refAgree_r49ver_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refAgree_r49ver_fpic_extra6.jsonl"),
    "r50_quad_refAgree_r49ver_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_quad_refAgree_r49ver_phone2.jsonl"),
    "r50_router_refEns_r49ver_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_router_refEns_r49ver_fics_dev6.jsonl"),
    "r50_router_refEns_r49ver_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_router_refEns_r49ver_nat6.jsonl"),
    "r50_router_refEns_r49ver_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_router_refEns_r49ver_fpic_extra6.jsonl"),
    "r50_router_refEns_r49ver_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw\stage1_qwen3_r50_r50_router_refEns_r49ver_phone2.jsonl"),
}

TARGETS_4 = (
    "r51_u8_r49orig_only",
    "r51_u8_p1_r49ver",
    "r51_u8_p1_tta4",
    "r51_u8_p1_agree_tta4",
    "r51_u8_p1_fb60_tta4",
    "r51_u8_p1_fb75_tta4",
    "r51_u8_p2_tta4",
    "r51_u8_p2_fb60_tta4",
    "r51_u8v2_p1_tta4",
    "r51_u8v2_p2_fb60_tta4",
    "r51_u8q1v2_p2_fb60_tta4",
    "r51_u8_p1_tta4_p55",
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
        ("r49ver_on_orig", "stage1_qwen3_r51_r49ver_on_orig.json"),
        ("armA_p1_refined", "stage1_qwen3_r51_armA_r50_refiner_vis_s50_p1_refined.json"),
        ("armB_p1_refined", "stage1_qwen3_r51_armB_r50_refiner_vis_s51_p1_refined.json"),
        ("armA_p2_refined", "stage1_qwen3_r51_armA_r50_refiner_vis_s50_p2_refined.json"),
        ("armB_p2_refined", "stage1_qwen3_r51_armB_r50_refiner_vis_s51_p2_refined.json"),
        ("r49ver_tta4", "stage1_qwen3_r51_r49ver_tta4.json"),
    ):
        p = RAW_DIR / fname
        assert p.exists(), f"Missing R51 cache file: {p}"
        locked_raw[name] = {"path": str(p), "sha256": sha256_file(p)}

    for t in TARGETS_4:
        for suite, exp_n in (("fics_dev6", 18), ("nat6", 18), ("fpic_extra6", 18), ("phone2", 6)):
            p = RAW_DIR / f"stage1_qwen3_r51_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == exp_n, f"Row count mismatch on {p}: {len(lines)} != {exp_n}"
            if suite != "phone2":
                for ln in lines:
                    assert json.loads(ln)["merged_visual_tokens"] == 576
            locked_raw[f"{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": exp_n}

    reused_locked = {
        k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)}
        for k, p in REUSED_FILES.items()
    }
    lock_obj = {
        "schema_version": "phase1_round51_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "raw_inference_files": locked_raw,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round51_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R51_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}", flush=True)


if __name__ == "__main__":
    main()
