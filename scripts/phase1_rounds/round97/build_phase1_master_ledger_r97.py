"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R97),
updating Table C & Table T with Qwen3-VL-2B Wide-Context Self-Hard-Mined Crop7-v8 results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R96_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213\master_tables_r68_r96.json")
R96_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213\PHASE1_THESIS_EVIDENCE_R68_R96.md")
R97_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213\phase1_round97_score_report.json")
R97_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213")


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
    master = json.loads(R96_MASTER_JSON.read_text(encoding="utf-8"))
    r97 = json.loads(R97_REPORT.read_text(encoding="utf-8"))
    assert r97.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r97_v1"
    master["sources_sha256"]["r97"] = {"path": str(R97_REPORT), "sha256": file_sha256(R97_REPORT)}
    master["round97_additions"] = {
        "qwen3_crop7v8_wide_arms": r97["arms"],
        "ece_6family": r97["ece_6family"],
        "fp_breakdown_6family": r97["fp_breakdown_6family"],
        "weak_prob_shift": r97["weak_prob_shift"],
        "paired_family_bootstrap": r97["paired_family_bootstrap"],
    }
    (R97_ARTIFACTS / "master_tables_r68_r97.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R96_MASTER_MD.read_text(encoding="utf-8").replace("R68–R96", "R68–R97")
    anchor = "| **Qwen3 R92 (`Crop7-v6 3-seed + Crop7-v7 16-view`)** |"
    assert anchor in md_text, "Could not locate Qwen3 R92 Table C anchor line"

    pretty = {
        "qwen3_r97_v8_wide_rot4": "Qwen3 R97 (`Crop7-v8 Wide ctx=2.6 Rot4`)",
        "qwen3_r97_v6s101_v8wide_8v": "Qwen3 R97 (`Crop7-v6 s101 + v8 Wide 8-view`)",
        "qwen3_r97_v6s101_v7_v8wide_12v": "Qwen3 R97 (`v6 s101 + v7 + v8 Wide 12-view`)",
        "qwen3_r97_v6_3seed_v8wide_16v": "Qwen3 R97 (`v6 3-seed + v8 Wide 16-view`)",
        "qwen3_r97_v6_3seed_v7_v8wide_20v": "Qwen3 R97 (`v6 3-seed + v7 + v8 Wide 20-view`)",
    }
    sorted_ens = sorted(
        [a for a in r97["arms"] if a != "qwen3_r97_v8_wide_rot4"],
        key=lambda a: (r97["arms"][a]["DSLR_DEV_6FAM_583gt"]["macro_f1"], r97["arms"][a]["DSLR_DEV_6FAM_583gt"]["micro_iou50"]["f1"]),
        reverse=True,
    )
    promote_aids = sorted_ens[:2] + ["qwen3_r97_v8_wide_rot4"]
    ins_rows = [_table_c_row(pretty[a], r97["arms"][a]["DSLR_DEV_6FAM_583gt"], r97["ece_6family"][a]) for a in promote_aids]
    md_text = md_text.replace(anchor, "\n".join(ins_rows) + "\n" + anchor, 1)

    r92_ref = r97["refs_matched"]["r92_v6s101_v7_8v"]["DSLR_DEV_6FAM_583gt"]
    top_aid = sorted_ens[0]
    top_d = r97["arms"][top_aid]["DSLR_DEV_6FAM_583gt"]
    v8_d = r97["arms"]["qwen3_r97_v8_wide_rot4"]["DSLR_DEV_6FAM_583gt"]
    ps = r97["weak_prob_shift"]
    extra_md = [
        "",
        "## 表 T（Round 97 新增）：`Qwen3-VL-2B` 弱类 Stage-2 自挖掘与宽视野丝印感知 `Crop7-v8`（`504px, ctx=2.6`）",
        "",
        f"- **全 6 家族 (`583 GT`)**: `R92 v6+v7 8v` `Micro={r92_ref['micro_iou50']['f1']:.4f}` (`Macro={r92_ref['macro_f1']:.4f}`, `{_weak_str(r92_ref)}`) -> 独立 `v8_wide Rot4` **`Micro={v8_d['micro_iou50']['f1']:.4f}` (`Macro={v8_d['macro_f1']:.4f}`, `{_weak_str(v8_d)}`)** -> 最佳多视野集成 `{top_aid}` **`Micro={top_d['micro_iou50']['f1']:.4f}` (`Macro={top_d['macro_f1']:.4f}`, `{_weak_str(top_d)}`)**。",
        f"- **34 覆盖弱类概率演化 (`v6 -> v7 -> v8_wide`)**: `inductor` TP `{ps['inductor']['tp_v6']}->{ps['inductor']['tp_v7']}->{ps['inductor']['tp_v8']}` (`mean p_true {ps['inductor']['mean_p_true_v6']}->{ps['inductor']['mean_p_true_v8']}`); `diode` TP `{ps['diode']['tp_v6']}->{ps['diode']['tp_v7']}->{ps['diode']['tp_v8']}` (`mean p_true {ps['diode']['mean_p_true_v6']}->{ps['diode']['mean_p_true_v8']}`); `transistor` TP `{ps['transistor']['tp_v6']}->{ps['transistor']['tp_v7']}->{ps['transistor']['tp_v8']}` (`mean p_true {ps['transistor']['mean_p_true_v6']}->{ps['transistor']['mean_p_true_v8']}`, `p_ic {ps['transistor']['mean_p_ic_v6']}->{ps['transistor']['mean_p_ic_v8']}`)。",
    ]
    (R97_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R97.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R97_OK")


if __name__ == "__main__":
    main()
