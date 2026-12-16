"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R101)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R100_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213\master_tables_r68_r100.json")
R100_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213\PHASE1_THESIS_EVIDENCE_R68_R100.md")
R101_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213\phase1_round101_score_report.json")
R101_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213")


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
    master = json.loads(R100_MASTER_JSON.read_text(encoding="utf-8"))
    r101 = json.loads(R101_REPORT.read_text(encoding="utf-8"))
    assert r101.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r101_v1"
    master["sources_sha256"]["r101"] = {"path": str(R101_REPORT), "sha256": file_sha256(R101_REPORT)}
    master["round101_additions"] = {
        "arms": r101["arms"],
        "seed_summary": r101["seed_summary"],
        "paired_family_bootstrap": r101["paired_family_bootstrap"],
    }
    (R101_ARTIFACTS / "master_tables_r68_r101.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R100_MASTER_MD.read_text(encoding="utf-8").replace("R68–R100", "R68–R101")
    anchor = "| **Qwen2 R96 (`Multi-Scale Union + v4+v6+v7 12-view`)** |"
    assert anchor in md_text, "Could not locate Qwen2 R96 Table C anchor"

    d12 = r101["arms"]["qwen2_r101_union_v7_3seed_12v"]["DSLR_DEV_6FAM_583gt"]
    d16 = r101["arms"]["qwen2_r101_union_v6_v7_3seed_16v"]["DSLR_DEV_6FAM_583gt"]
    d20 = r101["arms"]["qwen2_r101_union_v4_v6_v7_3seed_20v"]["DSLR_DEV_6FAM_583gt"]
    ins_rows = [
        _table_c_row("Qwen2 R101 (`Multi-Scale Union + v7 3-seed 12-view`)", d12, r101["ece_6family"]["qwen2_r101_union_v7_3seed_12v"]),
        _table_c_row("Qwen2 R101 (`Multi-Scale Union + v6 + v7 3-seed 16-view`)", d16, r101["ece_6family"]["qwen2_r101_union_v6_v7_3seed_16v"]),
        _table_c_row("Qwen2 R101 (`Multi-Scale Union + v4+v6 + v7 3-seed 20-view`)", d20, r101["ece_6family"]["qwen2_r101_union_v4_v6_v7_3seed_20v"]),
    ]
    md_text = md_text.replace(anchor, "\n".join(ins_rows) + "\n" + anchor, 1)

    su = r101["seed_summary"]["union_v7_3seed"]
    st = r101["seed_summary"]["t768_v7_3seed"]
    ss = r101["seed_summary"]["sub448_v7_3seed"]
    b_r95 = r101["paired_family_bootstrap"]["r101_union_v7_3seed_12v_vs_r95_union_v6"]
    b_r85 = r101["paired_family_bootstrap"]["r101_union_v7_3seed_12v_vs_r85_t768_v4"]
    b_16 = r101["paired_family_bootstrap"]["r101_union_v6_v7_3seed_16v_vs_r95_union_v6"]
    b_20 = r101["paired_family_bootstrap"]["r101_union_v4_v6_v7_3seed_20v_vs_r95_union_v6"]
    extra_md = [
        "",
        "## 表 X（Round 101 新增）：`Qwen2-VL-2B` 多尺度 `Crop7-v7` 三种子复现（`s101/s202/s303`）与饱和度检验",
        "",
        f"- **3 种子独立对比 (`DSLR_DEV_6FAM`, 583 GT)**: T768 `v7` = `{st['micro_f1']['mean']:.4f} ± {st['micro_f1']['std']:.4f}` (`Macro={st['macro_f1']['mean']:.4f}`); Sub-448 `v7` = `{ss['micro_f1']['mean']:.4f} ± {ss['micro_f1']['std']:.4f}` (`Macro={ss['macro_f1']['mean']:.4f}`); **多尺度并集 `Union + v7`** = **`Micro-F1={su['micro_f1']['mean']:.4f} ± {su['micro_f1']['std']:.4f}`**, `5-fresh={su['5fresh_micro_f1']['mean']:.4f} ± {su['5fresh_micro_f1']['std']:.4f}`, **`Macro-F1={su['macro_f1']['mean']:.4f} ± {su['macro_f1']['std']:.4f}`**, `AP50={su['ap50']['mean']:.4f} ± {su['ap50']['std']:.4f}`, `ECE={su['ece']['mean']:.4f} ± {su['ece']['std']:.4f}` (`3/3` 均超 R85? `{su['all_3_seeds_beat_r85_t768_v4']}`)。",
        f"- **多种子融合与饱和度 (`583 GT`)**: `12-view (v7_3seed)` = **`{d12['micro_iou50']['f1']:.4f}`** (`Macro={d12['macro_f1']:.4f}`), `16-view (v6+v7_3seed)` = **`{d16['micro_iou50']['f1']:.4f}`** (`Macro={d16['macro_f1']:.4f}`), `20-view (v4+v6+v7_3seed)` = **`{d20['micro_iou50']['f1']:.4f}`** (`Macro={d20['macro_f1']:.4f}`, `{_weak_str(d20)}`)。",
        f"- **10k 配对家族 Bootstrap (`N=6`)**: `12v` vs `R85 T768+v4` `Δ={b_r85['pooled_delta_micro_f1']:+.4f}` (`95% CI={b_r85['bootstrap_10000_ci95']}`, `excl0={b_r85['bootstrap_excludes_zero']}`); `12v` vs `R95 Union+v6` `Δ={b_r95['pooled_delta_micro_f1']:+.4f}` (`CI={b_r95['bootstrap_10000_ci95']}`); `16v` vs `R95` `Δ={b_16['pooled_delta_micro_f1']:+.4f}` (`CI={b_16['bootstrap_10000_ci95']}`); `20v` vs `R95` `Δ={b_20['pooled_delta_micro_f1']:+.4f}` (`CI={b_20['bootstrap_10000_ci95']}`)。",
    ]
    (R101_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R101.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R101_OK")


if __name__ == "__main__":
    main()
