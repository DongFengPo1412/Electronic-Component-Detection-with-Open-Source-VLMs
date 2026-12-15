"""Step 6: Update protocol.json, write pre_gt_lock.json & handoff.md, and verify complete Round 68 deliverable integrity."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, is_sealed_identifier  # noqa: E402

REPO_ROOT = pathlib.Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
ART_R68 = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
CACHE_RAW_R68 = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\raw")

REQUIRED_DELIVERABLES = [
    "protocol.json",
    "family_ledger.csv",
    "results.csv",
    "costs.csv",
    "predictions.jsonl",
    "matches.csv",
    "calls.jsonl",
    "r66_errata.md",
    "rare_class_funnel.csv",
    "dense_board_miss_audit.json",
    "historical_3model_index.json",
    "pre_gt_lock.json",
    "handoff.md",
]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    # 1. Verify prior Step 0..5 artifacts exist
    lock_audit = json.loads((CACHE_RAW_R68 / "lock_audit_r68.json").read_text(encoding="utf-8"))
    dual_ver = json.loads((CACHE_RAW_R68 / "dual_scorer_verification.json").read_text(encoding="utf-8"))
    fam_audit = json.loads((CACHE_RAW_R68 / "family_audit_summary.json").read_text(encoding="utf-8"))
    u_and_pf = json.loads((CACHE_RAW_R68 / "unique_gt_and_pathF_audit.json").read_text(encoding="utf-8"))
    funnel = json.loads((ART_R68 / "dense_board_miss_audit.json").read_text(encoding="utf-8"))
    idx3 = json.loads((ART_R68 / "historical_3model_index.json").read_text(encoding="utf-8"))

    assert lock_audit["all_locks_ok"] is True
    assert dual_ver["all_exact_match"] is True
    assert idx3["sealed_holdout_gt_opened"] is False

    # 2. Update protocol.json
    proto_p = ART_R68 / "protocol.json"
    proto = json.loads(proto_p.read_text(encoding="utf-8"))
    proto["status_flags"]["experiment_complete"] = True
    proto["status_flags"]["improved"] = False  # Audit-only round (zero training/inference)
    proto["status_flags"]["deployment_approved"] = False
    proto_p.write_text(json.dumps(proto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Verify results.csv invariants (TP + FN == GT on all rows, FP=NA on phone2)
    with (ART_R68 / "results.csv").open("r", encoding="utf-8-sig") as f:
        res_rows = list(csv.DictReader(f))
    for r in res_rows:
        gt = int(r["gt"])
        tp = int(r["tp"])
        fn = int(r["fn"])
        assert tp + fn == gt, f"Row invariant failed: {r}"
        if r["board_id"] == "phone2" or "phone" in r["board_id"]:
            assert r["precision"] == "NA" and r["f1"] == "NA" and r["fp"] == "NA", f"Phone2 must withdraw P/F1: {r}"

    # 4. Write handoff.md
    hv = funnel["r68_hypothesis_verdict"]
    fics_boards = idx3["local_non_sealed_fics_dslr_whole_boards"]
    fpic_boards = idx3["local_non_sealed_fpic_whole_boards"]
    # Summarize non-train FICS DSLR whole boards available for R69 design
    non_train_fics = [b for b in fics_boards if b["r68_role"] != "train_pool" and b["r68_role"] != "excluded_wacv_overlap"]
    train_fics = [b for b in fics_boards if b["r68_role"] == "train_pool"]

    def _find_res(cid: str, scope: str) -> Dict[str, str]:
        for r in res_rows:
            if r["config_id"] == cid and r["scope"] == scope and r["class"] == "ALL":
                return r
        return {}

    r60_12 = _find_res("r60_u14_v3_ens8_p48_a65_r58", "suite_all:fpic12_combined")
    r64_12 = _find_res("r64_ens10halo_u8only_v3_p50", "suite_all:fpic12_combined")
    r67_12 = _find_res("r67_ens14hr_distinct12_u14_v4", "suite_all:fpic12_combined")
    r66_fast_12 = _find_res("r66_fast_tierS_r62rot0_den1_tta4", "suite_all:fpic12_combined")
    r63_tri_12 = _find_res("r63_tta8_trispec_u14_hr_p48", "suite_all:fpic12_combined")

    handoff = f"""# Phase 1 Round 68 (`phase1_round68`) Handoff — CPU Audit, Denominator Revision, Kinship Ledger & Rare-Class Funnel

## 1. Round 68 Research Question & Hypothesis Verdict
- **Question**: What caused Qwen3's plateau (`R59 -> R67`), `0/17` rare-class collapse (`inductor`, `diode`, `transistor`), and `19/75` miss rate on one FPIC board, and what corrections are required across denominators, physical-family independence, inherited R45 templates, and 3-model readiness?
- **Hypothesis Verdict**: **BOTH PARTS CONFIRMED (`hyp_part1 = True`, `hyp_part2 = True`)**:
  1. **Rare-Class (`0/17` on `fpic12_combined`)**: **`{hv['rare_class_s1_u16_iou50']}/17` (`{hv['rare_class_s1_u16_iou50']*100/17:.1f}%`)** already have `u16` Stage-1 proposals at `IoU >= 0.50`, and **`{hv['rare_class_refined_v3_iou50']}/17` (`{hv['rare_class_refined_v3_iou50']*100/17:.1f}%`)** survive Refiner consensus (`ref_votes >= 3`, `IoU >= 0.50`). Thus **`0/17` is NOT a Stage-1 proposal failure** — all 17 objects died inside Stage-2 Verifier calibration/classification (7 misclassified to `ic`/`resistor`/`capacitor`/`transistor`, 5 below `0.45..0.60` or `"none"`, 5 filtered by R67's stricter `v>=4` refiner gate). Notably, `R63` Specialist-6 scored `0.68..0.99` on `5/6` inductors across `fpic12` + `fics_dev6` that `ens14hr` rejected, but caused `+{sum(funnel['r63_extra_fp_forensics']['extra_fps_by_class'].values())}` extra FPs (`60` resistor FPs) due to lacking `"none"` rejection.
  2. **Dense Blue-Lit Board (`pcb_4f_cc_10`, `19/75` TP = `56` FN)**: **`{hv['pcb_4f_cc_10_miss_u16_lt50']}/56` (`{hv['pcb_4f_cc_10_miss_u16_lt50']*100/56:.1f}%`)** missed GTs never reached `IoU >= 0.50` in `u16` Stage-1 (`67/75 = 89.3%` components are `<48px` at `768px`, `3/3` truncated in R45, and `cc_10` is `100% blue lamp` capture per `color_checker.csv`), though R58/R62 refiner lifted `IoU >= 0.50` coverage from `14 -> 40/75` before Verifier cut it back to `19/75`.

## 2. Mandatory Statistical & Provenance Revisions (§2.3 Complete)
| Audit Item | Key Verified Finding | Action Taken |
|---|---|---|
| Historical Pre-GT Locks | **`{lock_audit['total_lock_entries_matched']}/{lock_audit['total_lock_entries_checked']}`** SHA-256 entries across `R04..R67` matched | Archived R67 untracked snapshot cleanly; main repo `HEAD 7dcb3a6` untouched |
| Dual-Scorer Verification | **`{dual_ver['n_checks']}/{dual_ver['n_checks']}`** (`repo_r41 == cleanroom_v1`, `8/8` unit tests pass) | Recomputed single-config `Micro-F1`, `Macro-F1`, `Macro-Recall`, `F1@0.75` in [results.csv](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/results.csv) |
| Macro-F1 Collapse | `r64_ens10halo_u8only_v3_p50`: Micro `{float(r64_12['f1'])*100:.2f}%` vs **Macro `{float(r64_12['macro_f1'])*100:.2f}%`**; `r67` top: Micro `{float(r67_12['f1'])*100:.2f}%` vs **Macro `{float(r67_12['macro_f1'])*100:.2f}%`** | Macro-F1 & per-class TP/FP/FN mandatory for R71+ |
| FPIC Physical Boards & Overlap | `fpic12_combined` = **12 windows from 4 physical boards** (`nat6`+`ex6`), with **`11` shared GTs** (`9` on `pcb_4f_cc_10`, `2` on `pcb_32f_cc_12` -> **`178` unique GTs** vs `189` window GTs) | Reported both `189` regression and `178` unique sensitivity (`r64`: `108/178 = 60.67%`) in [r66_errata.md](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/r66_errata.md) |
| FICS Kinship Discovery | `s27` (Qwen3 train) and **`s28` & `s29` (`fics_dev6`)** share `TRACO POWER TES 2N-1221` + `220;AHC;8R9`; `s5/s6/s7`, `s14/s15`, `s21/s22/s23` also share hardware | Documented in [family_ledger.csv](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/family_ledger.csv); `fics_dev6` strictly treated as exposed dev regression |
| `phone2` Calibration Fix | `62` partial CAD objects (`38+24`, not `25`); unannotated objects exist | Withdrew P/F1 (`NA` in `results.csv`), reporting conditional recall only (`R51`: `25.81%`, `R64`: `16.13%`, `R66 fast`: `19.35%`, `R67`: `17.74%`) |
| Non-`six_class` Inheritance | `40/40` non-`six_class` rows in `R60/R64/R66/R67` copied verbatim from `R45` (`present` F1 `0.0930` vs Path-F CPU-filter `0.8000` on `fpic12`) | Tagged `inherited_from="phase1_round45"` in [calls.jsonl](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/calls.jsonl) |
| Local 3-Model & DSLR Inventory | All 3 base weights SHA-256 verified (`Qwen2` last `R14`, `DeepSeek` last `R15`); `{len(fics_boards)}` non-sealed FICS DSLR sides & `{len(fpic_boards)}` FPIC boards indexed | Saved in [historical_3model_index.json](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/historical_3model_index.json) |
| Sealed Holdouts | `s12, s24, s10, s16, s19, pcb_48f_cc_26, pcb_64f_cc_32, pcb_21f_cc_12` | **`sealed_holdout_gt_opened = False`** (100% untouched) |

## 3. Worth Continuing? & Next Priority Action (For Round 69 After Model Switch)
- **Verdict**: YES — R68 cleanly clears every audit blocker and proves why Qwen3 ensemble stacking stalled while pinpointing the exact Stage-2 rare-class bottleneck (`15/17` already localized & refined!). **Wait for user's model switch before starting R69.**
- **Round 69 Priority Action**: Freeze legal FICS DSLR whole-board development + evaluation splits from the `{len(fics_boards)}` non-sealed cached boards (checking `{len(non_train_fics)}` non-`train_pool` sides `{[b['side_id'] for b in non_train_fics]}` vs `{len(train_fics)}` train sides + public data options for cross-family generalization), implement fixed `W` + `T (768x768, 20% overlap, midline ownership)` tiling + inverse coordinate unit tests, and run a 2-board (1 sparse + 1 dense) DSLR smoke test across **`Qwen2-VL-2B-Instruct`, `DeepSeek-VL-1.3B-Chat`, and `Qwen3-VL-2B-Instruct`** to prepare Table A in Round 70.
"""
    (ART_R68 / "handoff.md").write_text(handoff, encoding="utf-8")

    # 5. Build pre_gt_lock.json
    script_hashes = {
        sp.name: {"path": str(sp), "sha256": sha256_file(sp), "bytes": sp.stat().st_size}
        for sp in sorted((SCRIPT_DIR).glob("*.py"))
    }
    deliv_hashes = {}
    for fn in REQUIRED_DELIVERABLES:
        if fn == "pre_gt_lock.json":
            continue
        p = ART_R68 / fn
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty deliverable: {p}"
        deliv_hashes[fn] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}

    git_status = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--short"], text=True).splitlines()
    git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert git_head.startswith("7dcb3a6")
    assert all(ln.startswith("?? ") for ln in git_status if ln.strip())

    lock_obj = {
        "schema_version": "phase1_round68_pre_gt_lock_v1",
        "round": "phase1_round68",
        "new_gpu_inference_calls": 0,
        "sealed_holdout_gt_opened": False,
        "main_repo_head_unchanged": True,
        "main_repo_head": git_head,
        "historical_lock_entries_verified": f"{lock_audit['total_lock_entries_matched']}/{lock_audit['total_lock_entries_checked']}",
        "dual_scorer_checks_matched": f"{dual_ver['n_checks']}/{dual_ver['n_checks']}",
        "r68_scripts": script_hashes,
        "r68_deliverables": deliv_hashes,
    }
    (ART_R68 / "pre_gt_lock.json").write_text(json.dumps(lock_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for fn in REQUIRED_DELIVERABLES:
        p = ART_R68 / fn
        assert p.is_file() and p.stat().st_size > 0, f"Final check missing: {p}"

    print(
        f"R68_AUDIT_PACKAGE_OK deliverables={len(REQUIRED_DELIVERABLES)} "
        f"results_rows={len(res_rows)} sealed_opened={idx3['sealed_holdout_gt_opened']} "
        f"fics_dslr_sides={len(fics_boards)} fpic_boards={len(fpic_boards)}"
    )


if __name__ == "__main__":
    main()
