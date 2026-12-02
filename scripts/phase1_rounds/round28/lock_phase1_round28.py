"""Phase 1 Round 28 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round28-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r4_qwen3_base_highres": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\raw\stage1_qwen3_bf16_base_highres.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r17_armB_step128_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_fpic_extra6.jsonl"),
    "r17_armB_step128_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r17_armB_step128_ext_phone2.jsonl"),
    "r22_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\raw\stage1_qwen3_r25_r22_armA_step128_ng24_fics_dev6.jsonl"),
    "r22_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\raw\stage1_qwen3_r25_r22_armA_step128_ng24_nat6.jsonl"),
    "r22_armA_step128_ng24_fpic_extra6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round26-20261129\raw\stage1_qwen3_r26_r22_armA_step128_ng24_ext_fpic_extra6.jsonl"),
    "r22_armA_step128_ng24_phone2": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round26-20261129\raw\stage1_qwen3_r26_r22_armA_step128_ng24_ext_phone2.jsonl"),
    "r27_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_step128_ng24_fics_dev6.jsonl"),
    "r27_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_step128_ng24_nat6.jsonl"),
    "r22_armA_step96_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_r22_armA_step96_ng24_fics_dev6.jsonl"),
    "r22_armA_step96_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_r22_armA_step96_ng24_nat6.jsonl"),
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
    for t in ("armA_step128_ng24", "armB_step128_ng24", "r27_armA_step96_ng24", "r25_armB_step128_ng24"):
        for suite in ("fics_dev6", "nat6"):
            p = RAW_DIR / f"stage1_qwen3_r28_{t}_{suite}.jsonl"
            n = count_rows(p)
            assert n == 18, f"Expected 18 rows in {p}, got {n}"
            locked_raw[f"r28_{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": n}

    for suite, exp_n in (("fpic_extra6", 18), ("phone2", 6)):
        p = RAW_DIR / f"stage1_qwen3_r28_r27_armA_step128_ng24_ext_{suite}.jsonl"
        n = count_rows(p)
        assert n == exp_n, f"Expected {exp_n} rows in {p}, got {n}"
        locked_raw[f"r28_r27_armA_step128_ng24_ext_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": n}

    receipts: Dict[str, Any] = {}
    inits = {}
    for arm in ("armA_r28_ew125", "armB_r28_rebal_ew15"):
        rp = RAW_DIR / f"stage1_qwen3_r28_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["empty_weighted_count"] == 64 and rec["pos_weighted_count"] == 192
        assert rec["base_quantized_weights_unchanged"] is True
        inits[arm] = rec["init_adapter_sha256"]
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}
    assert inits["armA_r28_ew125"] == inits["armB_r28_rebal_ew15"]

    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}
    lock_obj = {
        "schema_version": "phase1_round28_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "shared_init_adapter_sha256": inits["armA_r28_ew125"],
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round28_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R28_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
