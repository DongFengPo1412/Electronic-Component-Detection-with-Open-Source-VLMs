"""Step 0: Preserve R67 untracked snapshot cleanly, write R67 handoff, and audit R04..R67 SHA-256 locks."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
from typing import Any, Dict, List, Tuple

REPO_ROOT = pathlib.Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
R67_ART = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round67-20261129")
R67_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round67-20261129")
R68_CACHE_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\raw")
ART_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\artifacts")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def check_git_state() -> Dict[str, Any]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert head.startswith("7dcb3a6"), f"Unexpected HEAD: {head}"
    status_lines = [
        ln for ln in subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--short"], text=True).splitlines()
        if ln.strip()
    ]
    tracked_modified = [ln for ln in status_lines if not ln.startswith("?? ")]
    assert not tracked_modified, f"Tracked files modified in main repo: {tracked_modified}"
    return {"head": head, "status_lines": status_lines, "tracked_modified_count": len(tracked_modified)}


def preserve_r67_untracked() -> Dict[str, Any]:
    snap_dir = R67_ART / "repo_untracked_snapshot"
    docs_dst = snap_dir / "docs_phase1_rounds_round67"
    scripts_dst = snap_dir / "scripts_phase1_rounds_round67"
    docs_dst.mkdir(parents=True, exist_ok=True)
    scripts_dst.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {"docs": {}, "scripts": {}}
    docs_src = REPO_ROOT / "docs" / "phase1_rounds" / "round67"
    scripts_src = REPO_ROOT / "scripts" / "phase1_rounds" / "round67"
    if docs_src.is_dir():
        for src in sorted(docs_src.iterdir()):
            if src.is_file():
                dst = docs_dst / src.name
                shutil.copy2(src, dst)
                manifest["docs"][src.name] = {
                    "src": str(src),
                    "snapshot": str(dst),
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }
                assert manifest["docs"][src.name]["sha256"] == sha256_file(src)
    if scripts_src.is_dir():
        for src in sorted(scripts_src.iterdir()):
            if src.is_file():
                dst = scripts_dst / src.name
                shutil.copy2(src, dst)
                manifest["scripts"][src.name] = {
                    "src": str(src),
                    "snapshot": str(dst),
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }
                assert manifest["scripts"][src.name]["sha256"] == sha256_file(src)

    (snap_dir / "snapshot_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_r67_handoff() -> pathlib.Path:
    sc = json.loads((R67_ART / "phase1_round67_score_report.json").read_text(encoding="utf-8"))
    s4 = sc["suite4_benchmark"]
    trA = json.loads((R67_ART / "repo_untracked_snapshot" / "docs_phase1_rounds_round67" / "stage1_qwen3_r67_armA_r67_ver384_cleanpn_s74_train_receipt.json").read_text(encoding="utf-8"))
    trB = json.loads((R67_ART / "repo_untracked_snapshot" / "docs_phase1_rounds_round67" / "stage1_qwen3_r67_armB_r67_ver384_cleanpn_s75_train_receipt.json").read_text(encoding="utf-8"))
    lock = json.loads((R67_ART / "phase1_round67_pre_gt_lock.json").read_text(encoding="utf-8"))

    def fmt(cfg: str, suite: str) -> str:
        d = s4[cfg][suite]["six_class"]
        return f"`{d['f1']*100:.2f}%` (`{d['tp']}/{d['fp']}/{d['fn']}`)"

    md = f"""# Phase 1 Round 67 (`phase1_round67`) Codex Handoff (Archived Neg-Result Summary)

> **Note**: Written during Round 68 preservation audit strictly from Round 67's locked score report, training receipts, and `pre_gt_lock.json` (`48` files, `gt_read_during_inference: false`). Zero files in `C:\\workspace\\Electronic-Component-Detection-with-Open-Source-VLMs` were modified or pushed.

## 1. Experiment Summary (Negative Result / Prior Shift)
- **Setup**: Trained 2 Positive-Denoised + Hard-NearMiss-Preserved (`max_IoU <= 0.42`) Tight-Halo (`+2px`, `384x384`) Verifier v9 arms:
  - `armA_r67_ver384_cleanpn_s74`: `wall_seconds={trA['wall_seconds']}s`, `deltaW_fro={trA['saved_checkpoints']['step_500']['deltaW_fro']}`, `visual_deltaW_fro={trA['saved_checkpoints']['step_500']['visual_deltaW_fro']}`, `peak_mib={trA['peak_cuda_allocated_mib']} MiB`
  - `armB_r67_ver384_cleanpn_s75`: `wall_seconds={trB['wall_seconds']}s`, `deltaW_fro={trB['saved_checkpoints']['step_500']['deltaW_fro']}`, `visual_deltaW_fro={trB['saved_checkpoints']['step_500']['visual_deltaW_fro']}`, `peak_mib={trB['peak_cuda_allocated_mib']} MiB`
- **Pre-GT Lock**: `{lock['count']}` JSONLs verified in [phase1_round67_pre_gt_lock.json](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round67-20261129/phase1_round67_pre_gt_lock.json).
- **Finding**: Concentrating `900` negatives with hard near-misses / half-boxes (`syn_nm=282`, `syn_half=102`, `mined_neg=260`) while pruning noisy positives (`1,100` pos) shifted `Verifier v9` toward over-conservative `"none"` rejection. Standalone `r67_v9_only_u14_v3_p48` dropped to `36.36%` on `fics_dev6` and `50.00%` on `fpic12_combined`; fast tiers failed `gate_pass` due to `fics_dev6` under-recall. Best R67 ensemble (`r67_ens14hr_distinct12_u14_v4`) achieved `67.06%` (`114/37/75`) on `fpic12_combined`, trailing R64's `r64_ens10halo_u8only_v3_p50` (`68.10%`, `111/26/78`).

## 2. Key Metrics (Per Historical `phase1_round67_score_report.json`)
| Config | `gate_pass` | `fics_dev6` | `nat6` | `fpic12_combined` | `fpic_extra6` |
|---|---|---|---|---|---|
| `r64_ens10halo_u8only_v3_p50` (Ref) | `True` | {fmt('r64_ens10halo_u8only_v3_p50','fics_dev6')} | {fmt('r64_ens10halo_u8only_v3_p50','nat6')} | {fmt('r64_ens10halo_u8only_v3_p50','fpic12_combined')} | {fmt('r64_ens10halo_u8only_v3_p50','fpic_extra6')} |
| `r67_v9_only_u14_v3_p48` | `{s4['r67_v9_only_u14_v3_p48']['gate_pass']}` | {fmt('r67_v9_only_u14_v3_p48','fics_dev6')} | {fmt('r67_v9_only_u14_v3_p48','nat6')} | {fmt('r67_v9_only_u14_v3_p48','fpic12_combined')} | {fmt('r67_v9_only_u14_v3_p48','fpic_extra6')} |
| `r67_fast_tierS_r62rot0_v9_tta4` | `{s4['r67_fast_tierS_r62rot0_v9_tta4']['gate_pass']}` | {fmt('r67_fast_tierS_r62rot0_v9_tta4','fics_dev6')} | {fmt('r67_fast_tierS_r62rot0_v9_tta4','nat6')} | {fmt('r67_fast_tierS_r62rot0_v9_tta4','fpic12_combined')} | {fmt('r67_fast_tierS_r62rot0_v9_tta4','fpic_extra6')} |
| `r67_ens14hr_distinct12_u14_v4` | `{s4['r67_ens14hr_distinct12_u14_v4']['gate_pass']}` | {fmt('r67_ens14hr_distinct12_u14_v4','fics_dev6')} | {fmt('r67_ens14hr_distinct12_u14_v4','nat6')} | {fmt('r67_ens14hr_distinct12_u14_v4','fpic12_combined')} | {fmt('r67_ens14hr_distinct12_u14_v4','fpic_extra6')} |

*(Note: `phone2` P/F1 metrics are deprecated per R68 audit; conditional CAD-support recall only is tracked from R68 onward.)*
"""
    out = R67_ART / "phase1_round67_codex_handoff.md"
    out.write_text(md, encoding="utf-8")
    return out


def verify_lock_file(lock_path: pathlib.Path) -> Dict[str, Any]:
    obj = json.loads(lock_path.read_text(encoding="utf-8"))
    entries: List[Tuple[str, str, str]] = []

    if "files" in obj and isinstance(obj["files"], dict):
        for k, info in obj["files"].items():
            entries.append((f"files.{k}", info["path"], info["sha256"]))
    for key in ("locked_files", "raw_inference_files", "reused_locked_files", "reused_r3_locked_files", "reused_r4_locked_files", "reused_r5_locked_files"):
        if key in obj and isinstance(obj[key], dict):
            for k, info in obj[key].items():
                if isinstance(info, dict) and "path" in info and "sha256" in info:
                    entries.append((f"{key}.{k}", info["path"], info["sha256"]))

    checked = 0
    matched = 0
    mismatches = []
    missing = []
    for label, p_str, exp_sha in entries:
        checked += 1
        p = pathlib.Path(p_str)
        if not p.is_file():
            missing.append({"label": label, "path": p_str})
            continue
        act = sha256_file(p)
        if act.lower() != exp_sha.lower():
            mismatches.append({"label": label, "path": p_str, "expected": exp_sha, "actual": act})
        else:
            matched += 1
    return {
        "lock_file": str(lock_path),
        "gt_read_during_inference": obj.get("gt_read_during_inference"),
        "checked": checked,
        "matched": matched,
        "mismatches": mismatches,
        "missing": missing,
        "all_ok": (checked > 0 and matched == checked and not mismatches and not missing),
    }


def main() -> None:
    R68_CACHE_RAW.mkdir(parents=True, exist_ok=True)
    git_info = check_git_state()
    snap_manifest = preserve_r67_untracked()
    handoff_path = write_r67_handoff()

    rounds = [
        ("04", "20261128"), ("05", "20261128"), ("06", "20261128"),
        ("08", "20261129"), ("13", "20261129"), ("14", "20261129"),
        ("15", "20261129"), ("45", "20261129"), ("51", "20261129"),
        ("59", "20261129"), ("60", "20261129"), ("63", "20261129"),
        ("64", "20261129"), ("65", "20261129"), ("66", "20261129"),
        ("67", "20261129"),
    ]
    audit_results: Dict[str, Any] = {}
    total_checked = 0
    total_matched = 0
    all_ok = True
    for r, dt in rounds:
        lp = ART_ROOT / f"pcb-phase1-round{r}-{dt}" / f"phase1_round{r}_pre_gt_lock.json"
        res = verify_lock_file(lp)
        audit_results[f"R{r}"] = res
        total_checked += res["checked"]
        total_matched += res["matched"]
        if not res["all_ok"]:
            all_ok = False
            print(f"LOCK MISMATCH R{r}: mismatches={res['mismatches']} missing={res['missing']}")

    summary = {
        "git_state": git_info,
        "r67_snapshot_files_docs": len(snap_manifest["docs"]),
        "r67_snapshot_files_scripts": len(snap_manifest["scripts"]),
        "r67_handoff": str(handoff_path),
        "total_lock_entries_checked": total_checked,
        "total_lock_entries_matched": total_matched,
        "all_locks_ok": all_ok,
        "per_round": audit_results,
    }
    (R68_CACHE_RAW / "lock_audit_r68.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"STEP0_OK git_head={git_info['head'][:7]} locks={total_matched}/{total_checked} all_ok={all_ok}")
    assert all_ok, "One or more historical locks failed SHA-256 verification!"


if __name__ == "__main__":
    main()
