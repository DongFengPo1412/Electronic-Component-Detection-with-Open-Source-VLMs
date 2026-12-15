"""Final package integrity verifier for Round 87 (12 deliverables)."""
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

R87_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")


def main() -> None:
    required = [
        R87_ARTIFACTS / "protocol.json",
        R87_ARTIFACTS / "pre_gt_lock.json",
        R87_ARTIFACTS / "calls.jsonl",
        R87_ARTIFACTS / "predictions.jsonl",
        R87_ARTIFACTS / "results.csv",
        R87_ARTIFACTS / "costs.csv",
        R87_ARTIFACTS / "phase1_round87_score_report.json",
        R87_ARTIFACTS / "phase1_round87_summary.md",
        R87_ARTIFACTS / "saturation_audit_r87.json",
        R87_ARTIFACTS / "master_tables_r68_r87.json",
        R87_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R87.md",
        R87_ARTIFACTS / "handoff.md",
    ]
    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    report = json.loads((R87_ARTIFACTS / "phase1_round87_score_report.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R87_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R87_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert report["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False
    assert pre_lock["gt_read_during_reconstruction"] is False
    for info in pre_lock["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    for out_p in (R87_ARTIFACTS / "calls.jsonl", R87_ARTIFACTS / "predictions.jsonl", R87_ARTIFACTS / "results.csv"):
        txt = out_p.read_text(encoding="utf-8")
        for b in (FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})):
            if f'"{b}"' in txt or f'"{b}_' in txt or f",{b}," in txt:
                raise AssertionError(f"Sealed/reserve board {b} leaked into {out_p}")

    git_out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, encoding="utf-8").strip()
    for ln in git_out.splitlines():
        rel = ln[3:].strip().strip('"').replace("\\", "/")
        if not (rel.startswith("docs/phase1_rounds/") or rel.startswith("scripts/phase1_rounds/")):
            raise AssertionError(f"Unexpected main repo mutation outside phase1_rounds: {ln}")

    protocol["status"] = "COMPLETED"
    protocol["deliverable_sha256"] = {p.name: file_sha256(p) for p in required if p.name != "protocol.json"}
    (R87_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R87_3SEED_FPIC2X2_NLV2_SATURATION_OK deliverables={len(required)}")


if __name__ == "__main__":
    main()
