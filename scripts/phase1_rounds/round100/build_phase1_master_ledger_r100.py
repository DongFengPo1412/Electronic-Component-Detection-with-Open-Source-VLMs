"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R100)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R99_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213\master_tables_r68_r99.json")
R99_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213\PHASE1_THESIS_EVIDENCE_R68_R99.md")
R100_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213\phase1_round100_score_report.json")
R100_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213")


def _weak_str(sc: dict) -> str:
    pc = sc["per_class"]
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def _table_c_row(label: str, d6: dict, ece_v: float) -> str:
    m = d6["micro_iou50"]
    ap = d6["coco_ap"]
    return (
        f"| **{label}** | `583 GT` | **{m['tp']}/583** | {m['fp']} | **{m['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
        f"{ap['micro_AP50']:.4f} | {ap['macro_mAP50_95']:.4f} | {ece_v:.4f} | {_weak_str(d6)} |"
    )


def main() -> None:
    master = json.loads(R99_MASTER_JSON.read_text(encoding="utf-8"))
    r100 = json.loads(R100_REPORT.read_text(encoding="utf-8"))
    assert r100.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r100_v1"
    master["sources_sha256"]["r100"] = {"path": str(R100_REPORT), "sha256": file_sha256(R100_REPORT)}
    master["round100_additions"] = {
        "arms": r100["arms"],
        "seed_summary": r100["seed_summary"],
        "paired_family_bootstrap": r100["paired_family_bootstrap"],
    }
    (R100_ARTIFACTS / "master_tables_r68_r100.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R99_MASTER_MD.read_text(encoding="utf-8").replace("R68–R99", "R68–R100")
    anchor = "| **Qwen3 R97 (`Crop7-v6 s101 + v8 Wide 8-view`)** |"
    assert anchor in md_text, "Could not locate R97 Table C anchor"

    d24 = r100["arms"]["qwen3_r100_v6_3seed_v8_3seed_24v"]["DSLR_DEV_6FAM_583gt"]
    d12 = r100["arms"]["qwen3_r100_v8_3seed_12v"]["DSLR_DEV_6FAM_583gt"]
    d28 = r100["arms"]["qwen3_r100_v6_3seed_v7_v8_3seed_28v"]["DSLR_DEV_6FAM_583gt"]
    ins_rows = [
        _table_c_row("Qwen3 R100 (`v6 3-seed + v8 Wide 3-seed 24-view`)", d24, r100["ece_6family"]["qwen3_r100_v6_3seed_v8_3seed_24v"]),
        _table_c_row("Qwen3 R100 (`Crop7-v8 Wide 3-seed 12-view`)", d12, r100["ece_6family"]["qwen3_r100_v8_3seed_12v"]),
    ]
    if d28["micro_iou50"]["f1"] >= d24["micro_iou50"]["f1"]:
        ins_rows.insert(0, _table_c_row("Qwen3 R100 (`v6 3-seed + v7 + v8 Wide 3-seed 28-view`)", d28, r100["ece_6family"]["qwen3_r100_v6_3seed_v7_v8_3seed_28v"]))
    md_text = md_text.replace(anchor, "\n".join(ins_rows) + "\n" + anchor, 1)

    s8, sp = r100["seed_summary"]["v8_standalone_3seed"], r100["seed_summary"]["paired_v6_plus_v8_8v_3seed"]
    b_r90 = r100["paired_family_bootstrap"]["r100_24v_vs_r90_12v"]
    b_r92 = r100["paired_family_bootstrap"]["r100_24v_vs_r92_16v"]
    extra_md = [
        "",
        "## 表 W（Round 100 里程碑）：`Qwen3-VL-2B` `Crop7-v8 Wide` 三种子复现（`s97/s202/s303`）与 24 视双视野饱和度检验",
        "",
        f"- **3 种子独立 `v8_wide Rot4` (`DSLR_DEV_6FAM`, 583 GT)**: `Micro-F1 = {s8['micro_f1']['mean']:.4f} ± {s8['micro_f1']['std']:.4f}`, `5-fresh = {s8['5fresh_micro_f1']['mean']:.4f} ± {s8['5fresh_micro_f1']['std']:.4f}`, **`Macro-F1 = {s8['macro_f1']['mean']:.4f} ± {s8['macro_f1']['std']:.4f}`**, `AP50 = {s8['ap50']['mean']:.4f} ± {s8['ap50']['std']:.4f}`。",
        f"- **3 组配对 `v6 + v8 8-view`**: `Micro-F1 = {sp['micro_f1']['mean']:.4f} ± {sp['micro_f1']['std']:.4f}`, **`Macro-F1 = {sp['macro_f1']['mean']:.4f} ± {sp['macro_f1']['std']:.4f}`**, 相对 matched `v6` 配对净增益 `ΔMicro={sp['paired_gain_over_v6_micro']['mean']:+.4f} ± {sp['paired_gain_over_v6_micro']['std']:.4f}`, `ΔMacro={sp['paired_gain_over_v6_macro']['mean']:+.4f} ± {sp['paired_gain_over_v6_macro']['std']:.4f}` (`3/3` 双优? `{sp['all_3_pairs_beat_v6_both']}`)。",
        f"- **24 视 & 28 视饱和集成**: `24-view` 达 **`Micro-F1={d24['micro_iou50']['f1']:.4f}` (`Macro={d24['macro_f1']:.4f}`, `{_weak_str(d24)}`)**, 相对 R90 `12v` `Δ={b_r90['pooled_delta_micro_f1']:+.4f}` (`95% CI={b_r90['bootstrap_10000_ci95']}`, `excl0={b_r90['bootstrap_excludes_zero']}`), 相对 R92 `16v` `Δ={b_r92['pooled_delta_micro_f1']:+.4f}` (`95% CI={b_r92['bootstrap_10000_ci95']}`, `excl0={b_r92['bootstrap_excludes_zero']}`); `28-view` = `{d28['micro_iou50']['f1']:.4f}` (`Macro={d28['macro_f1']:.4f}`)。",
    ]
    (R100_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R100.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R100_OK")


if __name__ == "__main__":
    main()
