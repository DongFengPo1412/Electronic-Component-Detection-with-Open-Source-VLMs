"""Final package integrity verifier for Round 75."""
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

R75_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213")
R75_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round75-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset({"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"})


def main() -> None:
    required = [
        R75_ARTIFACTS / "protocol.json",
        R75_ARTIFACTS / "pre_gt_lock.json",
        R75_ARTIFACTS / "calls.jsonl",
        R75_ARTIFACTS / "predictions.jsonl",
        R75_ARTIFACTS / "results.csv",
        R75_ARTIFACTS / "costs.csv",
        R75_ARTIFACTS / "matches.csv",
        R75_ARTIFACTS / "r75_summary.json",
        R75_ARTIFACTS / "handoff.md",
        R75_ARTIFACTS / "overlays" / "s20_front_deepseek_r75_sub384_s1_overlay.png",
        R75_ARTIFACTS / "overlays" / "s20_front_deepseek_r75_sub384_2stage_pure_overlay.png",
        R75_ARTIFACTS / "overlays" / "s20_front_qwen3_r75_s1_600_overlay.png",
        R75_ARTIFACTS / "overlays" / "s20_front_qwen3_r75_s1_600_2stage_pure_overlay.png",
    ]
    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    summary = json.loads((R75_ARTIFACTS / "r75_summary.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R75_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R75_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert summary["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False
    assert pre_lock["gt_read_during_reconstruction"] is False

    for tr_p in (R75_CACHE / "corpus" / "ds_sub384_train_400.json", R75_CACHE / "corpus" / "q3_s1_train_600.json"):
        doc = json.loads(tr_p.read_text(encoding="utf-8"))
        for row in doc["rows"]:
            if row["board_id"] in FORBIDDEN_IN_TRAIN:
                raise AssertionError(f"Eval/sealed board {row['board_id']} leaked into {tr_p}")

    for out_p in (R75_ARTIFACTS / "calls.jsonl", R75_ARTIFACTS / "predictions.jsonl", R75_ARTIFACTS / "results.csv", R75_ARTIFACTS / "matches.csv"):
        txt = out_p.read_text(encoding="utf-8")
        for b in (FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})):
            if f'"{b}"' in txt or f'"{b}_' in txt or f",{b}," in txt:
                raise AssertionError(f"Sealed/reserve board {b} leaked into {out_p}")

    git_out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, encoding="utf-8").strip()
    for ln in git_out.splitlines():
        if not ln.startswith("?? ") or "round67" not in ln:
            raise AssertionError(f"Unexpected main repo mutation: {ln}")

    protocol["status"] = "COMPLETED"
    protocol["deliverable_sha256"] = {p.name: file_sha256(p) for p in required if p.name != "protocol.json" and p.suffix != ".png"}
    (R75_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R75_DS_SUB384_AND_Q3_S1_600_OK deliverables={len(required)}")


if __name__ == "__main__":
    main()
