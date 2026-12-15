"""Prepare Round 83 inputs & freeze protocol (no GT read):
Verify frozen 5-board t768 inputs (471 tiles) and R82 s20_front NF4-b4 outputs, and freeze artifacts/protocol.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402

R77_5B_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_5board_t768_inputs_only.json")
R82_S20_S1 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\raw\r82_s20_nf4_b4_s1_calls.jsonl")
R82_S20_S2 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\raw\r82_s20_nf4_b4_s2_calls.jsonl")
R82_S20_PROPS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_s20_nf4_b4_s2_inputs_only.json")

R83_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round83-20261213")
R83_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round83-20261213")


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "inputs", "stage2_crops/nf4_b4", "raw"):
        (R83_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R83_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    doc = json.loads(R77_5B_IN.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and doc["total_tiles"] == 471
    for b in doc["boards"]:
        assert_not_sealed_board(b["board_id"])
        assert_not_sealed_path(b["tif_path"])
        for t in b["tiles"]:
            ip = Path(t["image_path"])
            assert_not_sealed_path(ip)
            assert file_sha256(ip) == t["image_sha256"]

    r82_s2_doc = json.loads(R82_S20_PROPS.read_text(encoding="utf-8"))
    assert r82_s2_doc.get("gt_included") is False

    protocol = {
        "schema_version": "r83_protocol_v1",
        "round": "phase1_round83",
        "title": "Full 6-Family Validation of Quantization-Matched NF4-LLM+BF16-Vis S1-b4 + S2-b8 (583 GT) & Programmatic Master Thesis Ledger (R68-R83)",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_prepare": False,
        "frozen_inputs": {
            "r77_5board_t768": {"path": str(R77_5B_IN), "sha256": file_sha256(R77_5B_IN), "tiles": 471},
            "r82_s20_nf4_b4_s1_calls": {"path": str(R82_S20_S1), "sha256": file_sha256(R82_S20_S1)},
            "r82_s20_nf4_b4_s2_calls": {"path": str(R82_S20_S2), "sha256": file_sha256(R82_S20_S2)},
            "r82_s20_nf4_b4_s2_inputs": {"path": str(R82_S20_PROPS), "sha256": file_sha256(R82_S20_PROPS), "proposals": len(r82_s2_doc["proposals"])},
        },
        "frozen_adapters": {
            "qwen3_s1_600": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600",
            "qwen3_crop7_v4_s101": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101",
        },
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R83_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R83_OK 5board_tiles=471 r82_s20_props={len(r82_s2_doc['proposals'])} wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
