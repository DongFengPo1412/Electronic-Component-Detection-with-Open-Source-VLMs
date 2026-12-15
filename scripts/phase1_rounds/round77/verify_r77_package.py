"""Final package integrity verifier for Round 77 (20 deliverables)."""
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

R77_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")


def main() -> None:
    overlays = (
        [R77_ARTIFACTS / "overlays" / f"{sid}_qwen3_s1_600_crop7v3_pure_overlay.png" for sid in FRESH_SIDES]
        + [R77_ARTIFACTS / "overlays" / f"{sid}_qwen2_s1_600_2stage_pure_overlay.png" for sid in FRESH_SIDES]
        + [R77_ARTIFACTS / "overlays" / "s4_front_deepseek_sub384_2stage_pure_overlay.png"]
    )
    required = [
        R77_ARTIFACTS / "protocol.json",
        R77_ARTIFACTS / "pre_gt_lock.json",
        R77_ARTIFACTS / "calls.jsonl",
        R77_ARTIFACTS / "predictions.jsonl",
        R77_ARTIFACTS / "results.csv",
        R77_ARTIFACTS / "costs.csv",
        R77_ARTIFACTS / "matches.csv",
        R77_ARTIFACTS / "r77_summary.json",
        R77_ARTIFACTS / "handoff.md",
    ] + overlays

    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    summary = json.loads((R77_ARTIFACTS / "r77_summary.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R77_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R77_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert summary["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False
    assert pre_lock["gt_read_during_reconstruction"] is False

    for out_p in (R77_ARTIFACTS / "calls.jsonl", R77_ARTIFACTS / "predictions.jsonl", R77_ARTIFACTS / "results.csv", R77_ARTIFACTS / "matches.csv"):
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
    (R77_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R77_6FAM_GENERALIZATION_OK deliverables={len(required)}")


if __name__ == "__main__":
    main()
