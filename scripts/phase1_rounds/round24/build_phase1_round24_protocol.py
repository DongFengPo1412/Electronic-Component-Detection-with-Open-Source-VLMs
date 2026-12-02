"""Phase 1 Round 24 CPU Data Preparation: Regularized R22 Clean-256 + 4-Suite Benchmark Protocol."""
from __future__ import annotations

import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R22_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_frozen_protocol.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
R22_REC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")
EXTRA6_IN = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\qwen3_r18_fpic_extra6_inputs_only.json")
PHONE2_IN = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\qwen3_r18_phone2_inputs_only.json")

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round24-20261129")


def main() -> None:
    r22_p = json.loads(R22_PROTO.read_text(encoding="utf-8"))
    assert sha256_file(R22_SCHED) == r22_p["schedule"]["sha256"]

    r22_rec = json.loads(R22_REC.read_text(encoding="utf-8"))
    for st_k in ("step_96", "step_128"):
        ck = r22_rec["saved_checkpoints"][st_k]
        assert sha256_file(pathlib.Path(ck["weights_file"])) == ck["weights_sha256"]

    assert len(json.loads(EXTRA6_IN.read_text(encoding="utf-8"))["cases_768"]) == 18
    assert len(json.loads(PHONE2_IN.read_text(encoding="utf-8"))["cases"]) == 6

    proto = {
        "schema_version": "phase1_round24_frozen_protocol_v1",
        "schedule": {"path": str(R22_SCHED), "sha256": r22_p["schedule"]["sha256"], "updates": 128, "samples": 256},
        "track1_arms": {
            "armA_r8_clean256_lr15e5": {"r": 8, "lora_alpha": 16, "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8, "weight_decay": 0.02},
            "armB_r16_clean256_lr18e5_wd005": {"r": 16, "lora_alpha": 32, "peak_lr": 1.8e-5, "min_lr": 3.0e-6, "warmup": 8, "weight_decay": 0.05},
        },
        "eval_ext_inputs": {
            "fpic_extra6": {"path": str(EXTRA6_IN), "sha256": sha256_file(EXTRA6_IN), "cases": 18},
            "phone2": {"path": str(PHONE2_IN), "sha256": sha256_file(PHONE2_IN), "cases": 6},
        },
    }
    write_json(ART_DIR / "phase1_round24_frozen_protocol.json", proto)
    print("R24_PROTOCOL_OK")


if __name__ == "__main__":
    main()
