"""Archive completed Phase 1 round lightweight artifacts & scripts to GitHub safely:
- Copies *.md, *.json, *.csv (<= 2 MB, excluding sealed GT files, matches.csv > 1 MB, *.jsonl, images, weights)
  from C:/Users/Liu/.codex/artifacts/pcb-phase1-roundNN-20261213/ -> repo/docs/phase1_rounds/roundNN/
- Copies PHASE1_THESIS_EVIDENCE_R68_RNN.md & master_tables_r68_rNN.json to top-level docs/phase1_rounds/
- Copies *.py from C:/Users/Liu/.codex/cache/tasks/pcb-phase1-roundNN-20261213/scripts/ -> repo/scripts/phase1_rounds/roundNN/
- Asserts zero mutations outside docs/phase1_rounds/ and scripts/phase1_rounds/, commits, and pushes origin main.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import List

ARTIFACTS_ROOT = Path(r"C:\Users\Liu\.codex\artifacts")
TASKS_ROOT = Path(r"C:\Users\Liu\.codex\cache\tasks")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")

ALLOWED_EXTS = {".md", ".json", ".csv"}
MAX_BYTES = 2 * 1024 * 1024
MAX_MATCHES_CSV_BYTES = 1 * 1024 * 1024


def _parse_rounds(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _is_forbidden_artifact(p: Path) -> bool:
    name = p.name.lower()
    if p.suffix.lower() not in ALLOWED_EXTS:
        return True
    if "sealed" in name or "_gt." in name or name.endswith("_gt.json") or "r70_gt" in name:
        return True
    sz = p.stat().st_size
    if sz > MAX_BYTES:
        return True
    if name == "matches.csv" and sz > MAX_MATCHES_CSV_BYTES:
        return True
    return False


def _git(args: List[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=check,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", required=True, help="e.g. 68-86 or 87")
    parser.add_argument("--commit-msg", required=True)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    copied_docs = 0
    copied_scripts = 0
    skipped = []

    docs_base = REPO_ROOT / "docs" / "phase1_rounds"
    scripts_base = REPO_ROOT / "scripts" / "phase1_rounds"
    docs_base.mkdir(parents=True, exist_ok=True)
    scripts_base.mkdir(parents=True, exist_ok=True)

    for rn in rounds:
        art_dir = ARTIFACTS_ROOT / f"pcb-phase1-round{rn:02d}-20261213"
        if art_dir.is_dir():
            dst_doc = docs_base / f"round{rn:02d}"
            dst_doc.mkdir(parents=True, exist_ok=True)
            for p in sorted(art_dir.iterdir()):
                if not p.is_file():
                    continue
                if _is_forbidden_artifact(p):
                    skipped.append(f"{art_dir.name}/{p.name} ({p.stat().st_size}B)")
                    continue
                shutil.copy2(p, dst_doc / p.name)
                copied_docs += 1
                if p.name.startswith("PHASE1_THESIS_EVIDENCE_") or p.name.startswith("master_tables_r68_"):
                    shutil.copy2(p, docs_base / p.name)

        scr_dir = TASKS_ROOT / f"pcb-phase1-round{rn:02d}-20261213" / "scripts"
        if scr_dir.is_dir():
            dst_scr = scripts_base / f"round{rn:02d}"
            dst_scr.mkdir(parents=True, exist_ok=True)
            for p in sorted(scr_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".py" and p.stat().st_size <= MAX_BYTES:
                    shutil.copy2(p, dst_scr / p.name)
                    copied_scripts += 1

    st = _git(["status", "--porcelain"]).stdout.strip()
    for ln in st.splitlines():
        if not ln.strip():
            continue
        rel = ln[3:].strip().strip('"').replace("\\", "/")
        if not (rel.startswith("docs/phase1_rounds/") or rel.startswith("scripts/phase1_rounds/")):
            raise AssertionError(f"Refusing to stage/commit outside phase1_rounds: {ln}")

    _git(["add", "docs/phase1_rounds", "scripts/phase1_rounds"])
    staged = _git(["diff", "--cached", "--name-only"]).stdout.splitlines()
    for rel in staged:
        low = rel.lower()
        if "sealed" in low or low.endswith((".safetensors", ".pt", ".bin", ".jsonl", ".tif", ".png", ".jpg")):
            raise AssertionError(f"Forbidden file staged: {rel}")
        fp = REPO_ROOT / rel
        if fp.is_file() and fp.stat().st_size > MAX_BYTES:
            raise AssertionError(f"Oversized file staged ({fp.stat().st_size}B): {rel}")

    if not staged:
        print(f"SYNC_NO_CHANGES docs={copied_docs} scripts={copied_scripts}")
        return

    _git(["commit", "-m", args.commit_msg])
    head_sha = _git(["rev-parse", "--short", "HEAD"]).stdout.strip()
    if args.push:
        res = _git(["push", "origin", "main"])
        if res.stderr.strip():
            print(res.stderr.strip())
    post_st = _git(["status", "--porcelain"]).stdout.strip()
    assert post_st == "", f"Repo dirty after commit/push: {post_st}"
    print(f"SYNC_GITHUB_OK head={head_sha} staged={len(staged)} docs={copied_docs} scripts={copied_scripts} skipped={len(skipped)} pushed={args.push}")


if __name__ == "__main__":
    main()
