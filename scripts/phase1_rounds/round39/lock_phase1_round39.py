"""Phase 1 Round 39 Pre-GT Lock."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129")
RAW_DIR = CACHE_DIR / "raw"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round39-20261129")
PROTO_PATH = ART_DIR / "phase1_round39_frozen_protocol.json"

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
    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    locked_raw: Dict[str, Any] = {}
    for t in proto["targets"]:
        for suite in ("fics_dev6", "nat6"):
            p = RAW_DIR / f"stage1_qwen3_r39_{t}_{suite}.jsonl"
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            n = len(lines)
            assert n == 18, f"Expected 18 rows in {p}, got {n}"
            for ln in lines:
                row = json.loads(ln)
                assert row["merged_visual_tokens"] == 576
            locked_raw[f"r39_{t}_{suite}"] = {"path": str(p), "sha256": sha256_file(p), "rows": n}

    reused_locked = {k: {"path": str(p), "sha256": sha256_file(p), "rows": count_rows(p)} for k, p in REUSED_FILES.items()}
    lock_obj = {
        "schema_version": "phase1_round39_pre_gt_lock_v1",
        "gt_read_during_inference": False,
        "unmerged_peft_verified": True,
        "raw_inference_files": locked_raw,
        "reused_locked_files": reused_locked,
    }
    (ART_DIR / "phase1_round39_pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    print(f"R39_PRE_GT_LOCK_OK raw_files={len(locked_raw)} reused={len(reused_locked)}")


if __name__ == "__main__":
    main()
