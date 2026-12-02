"""Phase 1 Round 31 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round31-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round31-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r22_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\raw\stage1_qwen3_r25_r22_armA_step128_ng24_fics_dev6.jsonl"),
    "r22_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\raw\stage1_qwen3_r25_r22_armA_step128_ng24_nat6.jsonl"),
    "r27_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_step128_ng24_fics_dev6.jsonl"),
    "r27_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_step128_ng24_nat6.jsonl"),
    "r28_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw\stage1_qwen3_r28_armA_step128_ng24_fics_dev6.jsonl"),
    "r28_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw\stage1_qwen3_r28_armA_step128_ng24_nat6.jsonl"),
    "r30_armA_step128_ng24_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round30-20261129\raw\stage1_qwen3_r30_armA_step128_ng24_fics_dev6.jsonl"),
    "r30_armA_step128_ng24_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round30-20261129\raw\stage1_qwen3_r30_armA_step128_ng24_nat6.jsonl"),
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
    targets = ("armA_step128_ng24", "armB_step128_ng24", "wise082_r30_r32_step128_ng24", "r30_armB_step192_ng24")
    for t in targets:
        for suite in ("fics_dev6", "nat6"):
            p = RAW_DIR / f"stage1_qwen3_r31_{t}_{suite}.jsonl"
            n = count_rows(p)
            assert n == 18, f"Expected 18 rows in {p}, got {n}"
            locked_raw[f"r31_{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": n}

    receipts: Dict[str, Any] = {}
    inits = {}
    for arm in ("armA_r31_r32_lr10e5", "armB_r31_r32_lr12e5"):
        rp = RAW_DIR / f"stage1_qwen3_r31_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        assert rec["base_quantized_weights_unchanged"] is True
        inits[arm] = rec["init_adapter_sha256"]
        receipts[arm] = {"path": str(rp), "sha256": sha256_file(rp)}
    assert inits["armA_r31_r32_lr10e5"] == inits["armB_r31_r32_lr12e5"]

    wp = RAW_DIR / "stage1_qwen3_r31_wise082_r30_r32_step128_ng24_wise_receipt.json"
    wrec = json.loads(wp.read_text(encoding="utf-8"))
    assert wrec["merged_tensor_count"] == 196 and wrec["wise_deltaW_fro"] > 0.0

    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}
    lock_obj = {
        "schema_version": "phase1_round31_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "shared_init_adapter_sha256": inits["armA_r31_r32_lr10e5"],
        "raw_inference_files": locked_raw,
        "train_receipts": receipts,
        "wise_receipt": {"path": str(wp), "sha256": sha256_file(wp)},
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round31_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R31_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
