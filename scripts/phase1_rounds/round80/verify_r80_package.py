"""Final package integrity verifier for Round 80 (8 deliverables)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from guard_r68 import FORBIDDEN_SEALED_BOARDS  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402

R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R80_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round80-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset({"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"})


def main() -> None:
    required = [
        R80_ARTIFACTS / "protocol.json",
        R80_ARTIFACTS / "pre_gt_lock.json",
        R80_ARTIFACTS / "calls.jsonl",
        R80_ARTIFACTS / "predictions.jsonl",
        R80_ARTIFACTS / "results.csv",
        R80_ARTIFACTS / "costs.csv",
        R80_ARTIFACTS / "r80_summary.json",
        R80_ARTIFACTS / "handoff.md",
    ]
    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    summary = json.loads((R80_ARTIFACTS / "r80_summary.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R80_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R80_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert summary["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False
    assert pre_lock["gt_read_during_reconstruction"] is False

    tr_doc = json.loads((R80_CACHE / "corpus" / "crop7_v4_train_1260.json").read_text(encoding="utf-8"))
    for row in tr_doc["crops"]:
        if row["board_id"] in FORBIDDEN_IN_TRAIN:
            raise AssertionError(f"Eval/sealed board {row['board_id']} leaked into crop7_v4_train_1260.json")

    for out_p in (R80_ARTIFACTS / "calls.jsonl", R80_ARTIFACTS / "predictions.jsonl", R80_ARTIFACTS / "results.csv"):
        txt = out_p.read_text(encoding="utf-8")
        for b in (FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})):
            if f'"{b}"' in txt or f'"{b}_' in txt or f",{b}," in txt:
                raise AssertionError(f"Sealed/reserve board {b} leaked into {out_p}")

    git_out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, encoding="utf-8").strip()
    for ln in git_out.splitlines():
        if not ln.startswith("?? ") or "round67" not in ln:
            raise AssertionError(f"Unexpected main repo mutation: {ln}")

    protocol["status"] = "COMPLETED"
    protocol["deliverable_sha256"] = {p.name: file_sha256(p) for p in required if p.name != "protocol.json"}
    (R80_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R80_3SEED_CROP7V4_SATURATION_OK deliverables={len(required)}")


if __name__ == "__main__":
    main()
