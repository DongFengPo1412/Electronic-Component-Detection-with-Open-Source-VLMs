"""Final package integrity verifier for Round 90 (11 deliverables)."""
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

R90_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")


def main() -> None:
    required = [
        R90_ARTIFACTS / "protocol.json",
        R90_ARTIFACTS / "pre_gt_lock.json",
        R90_ARTIFACTS / "calls.jsonl",
        R90_ARTIFACTS / "predictions.jsonl",
        R90_ARTIFACTS / "results.csv",
        R90_ARTIFACTS / "costs.csv",
        R90_ARTIFACTS / "phase1_round90_score_report.json",
        R90_ARTIFACTS / "phase1_round90_summary.md",
        R90_ARTIFACTS / "master_tables_r68_r90.json",
        R90_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R90.md",
        R90_ARTIFACTS / "handoff.md",
    ]
    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    report = json.loads((R90_ARTIFACTS / "phase1_round90_score_report.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R90_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R90_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert report["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False
    assert pre_lock["gt_read_during_reconstruction"] is False
    for info in pre_lock["artifacts"].values():
        assert file_sha256(Path(info["path"])) == info["sha256"]

    # Audit remediation check: Table K in PHASE1_THESIS_EVIDENCE_R68_R90.md must reflect DeepSeek MLP probe > 0.16, not 0.0000
    ledger_md = (R90_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R90.md").read_text(encoding="utf-8")
    assert "mid_vit_b11__mlp" in ledger_md and "0.1826" in ledger_md, "Table K DeepSeek MLP probe remediation missing"
    assert "final_vision_model 线性读出达到 `mean_iou=0.0000`" not in ledger_md, "Stale Table K Ridge text still present"
    assert "Crop7-v6" in ledger_md and "表 M（Round 90" in ledger_md

    for out_p in (R90_ARTIFACTS / "calls.jsonl", R90_ARTIFACTS / "predictions.jsonl", R90_ARTIFACTS / "results.csv"):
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
    (R90_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R90_V6_3SEED_SATURATION_OK deliverables={len(required)}")


if __name__ == "__main__":
    main()
