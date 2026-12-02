"""Phase 1 Round 20 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129")

REUSED_FILES = {
    "r13_qwen3_base_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\raw\stage1_qwen3_r13_bf16_base_fics_dev6.jsonl"),
    "r5_qwen3_base_new6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\raw\stage1_qwen3_bf16_base_new6_768.jsonl"),
    "r6_qwen3_base_r6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\raw\stage1_qwen3_bf16_base_r6blind_768.jsonl"),
    "r17_armB_step128_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_fics_dev6.jsonl"),
    "r17_armB_step128_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_step128_nat6.jsonl"),
    "r19_step160_fics_dev6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\raw\stage1_qwen3_r19_step160_fics_dev6.jsonl"),
    "r19_step160_nat6": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\raw\stage1_qwen3_r19_step160_nat6.jsonl"),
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
    targets = ("r19_s160_wiseft_075", "soup_r17_r19_50_50", "r20_lr1e5_step160", "r20_lr1e5_step192")
    locked_raw: Dict[str, Any] = {}
    for t in targets:
        for suite in ("fics_dev6", "nat6"):
            p = RAW_DIR / f"stage1_qwen3_{t}_{suite}.jsonl"
            n = count_rows(p)
            assert n == 18, f"Expected 18 rows in {p}, got {n}"
            locked_raw[f"{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": n}

    rp = RAW_DIR / "stage1_qwen3_r20_mix384_sorted_lr1e5_train_receipt.json"
    mp = RAW_DIR / "stage1_qwen3_soup_r17_r19_50_50_merge_receipt.json"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}

    lock_obj = {
        "schema_version": "phase1_round20_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "init_adapter_sha256": rec["init_adapter_sha256"],
        "raw_inference_files": locked_raw,
        "train_receipt": {"path": str(rp), "sha256": sha256_file(rp)},
        "soup_merge_receipt": {"path": str(mp), "sha256": sha256_file(mp)},
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round20_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R20_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
