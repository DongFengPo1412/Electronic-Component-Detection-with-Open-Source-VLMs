"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R95),
promoting Qwen2 R95 Multi-Scale Pyramid into official Table C.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R94_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round94-20261213\master_tables_r68_r94.json")
R94_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round94-20261213\PHASE1_THESIS_EVIDENCE_R68_R94.md")
R95_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213\phase1_round95_score_report.json")
R95_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213")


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
    master = json.loads(R94_MASTER_JSON.read_text(encoding="utf-8"))
    r95 = json.loads(R95_REPORT.read_text(encoding="utf-8"))
    assert r95.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r95_v1"
    master["sources_sha256"]["r95"] = {"path": str(R95_REPORT), "sha256": file_sha256(R95_REPORT)}
    master["round95_additions"] = {
        "qwen2_full6fam_arms": r95["arms"],
        "ece_6family": r95["ece_6family"],
        "refs_matched": r95["refs_matched"],
        "threshold_sweep": r95["threshold_sweep"],
        "paired_family_bootstrap": r95["paired_family_bootstrap"],
    }
    (R95_ARTIFACTS / "master_tables_r68_r95.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R94_MASTER_MD.read_text(encoding="utf-8").replace("R68–R94", "R68–R95")
    anchor = "| **Qwen2 R91 (`Crop7-v6 Rot4-TTA 4-view`)** |"
    assert anchor in md_text, "Could not locate Qwen2 Table C anchor line"

    uv4_6 = r95["arms"]["qwen2_r95_union_v4_rot4"]["DSLR_DEV_6FAM_583gt"]
    uv6_6 = r95["arms"]["qwen2_r95_union_v6_rot4"]["DSLR_DEV_6FAM_583gt"]
    uv4_row = _table_c_row("Qwen2 R95 (`Multi-Scale Union + Crop7-v4 Rot4`)", uv4_6, r95["ece_6family"]["qwen2_r95_union_v4_rot4"])
    uv6_row = _table_c_row("Qwen2 R95 (`Multi-Scale Union + Crop7-v6 Rot4`)", uv6_6, r95["ece_6family"]["qwen2_r95_union_v6_rot4"])
    md_text = md_text.replace(anchor, f"{uv4_row}\n{uv6_row}\n{anchor}", 1)

    r85 = r95["refs_matched"]["r85_t768_v4_rot4"]["DSLR_DEV_6FAM_583gt"]
    sv6 = r95["arms"]["qwen2_r95_sub448_v6_rot4"]["DSLR_DEV_6FAM_583gt"]
    uv4_5 = r95["arms"]["qwen2_r95_union_v4_rot4"]["5fresh_472gt"]
    uv6_5 = r95["arms"]["qwen2_r95_union_v6_rot4"]["5fresh_472gt"]
    bu4 = r95["paired_family_bootstrap"]["union_v4_vs_r85_t768_v4"]
    bu6 = r95["paired_family_bootstrap"]["union_v6_vs_r85_t768_v4"]
    sd_uv6 = uv6_6["size_diag"]
    sd_r85 = r85["size_diag"]

    extra_md = [
        "",
        "## 表 R（Round 95 新增）：`Qwen2-VL-2B` Sub-448 与多尺度金字塔全 6 家族定型与表 C 升级（`DSLR_DEV_6FAM`, 583 GT）",
        "",
        f"- **全 6 家族 (`583 GT`)**: `R85 Native T768+v4` `Micro-F1={r85['micro_iou50']['f1']:.4f}` (`Macro={r85['macro_f1']:.4f}`, `GeomTP={sd_r85['stage1_geom_tp']}/583`, `<64px={sd_r85['size_buckets']['<64px']['stage1_geom_tp']}/{sd_r85['size_buckets']['<64px']['gt']}`, Oracle `{sd_r85['oracle_s2_f1_ceiling']:.4f}`) -> `Sub448+v6` **`{sv6['micro_iou50']['f1']:.4f}`** (`Macro={sv6['macro_f1']:.4f}`) -> **`Union+v4` `{uv4_6['micro_iou50']['f1']:.4f}` (`5-fresh={uv4_5['micro_iou50']['f1']:.4f}`, `AP50={uv4_6['coco_ap']['micro_AP50']:.4f}`, `ECE={r95['ece_6family']['qwen2_r95_union_v4_rot4']:.4f}`)** / **`Union+v6` `{uv6_6['micro_iou50']['f1']:.4f}` (`5-fresh={uv6_5['micro_iou50']['f1']:.4f}`, `Macro={uv6_6['macro_f1']:.4f}`, `GeomTP={sd_uv6['stage1_geom_tp']}/583`, `<64px={sd_uv6['size_buckets']['<64px']['stage1_geom_tp']}/{sd_uv6['size_buckets']['<64px']['gt']}`, Oracle `{sd_uv6['oracle_s2_f1_ceiling']:.4f}`, `ECE={r95['ece_6family']['qwen2_r95_union_v6_rot4']:.4f}`)**。",
        f"- **10,000 次家族配对 Bootstrap (`N=6`)**: `Union+v4` vs `R85` `ΔMicro-F1={bu4['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bu4['win_tie_loss']}`, 95% CI=`{bu4['bootstrap_10000_ci95']}`, `excl0={bu4['bootstrap_excludes_zero']}`)；`Union+v6` vs `R85` `ΔMicro-F1={bu6['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bu6['win_tie_loss']}`, 95% CI=`{bu6['bootstrap_10000_ci95']}`, `excl0={bu6['bootstrap_excludes_zero']}`)。",
    ]
    (R95_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R95.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R95_OK")


if __name__ == "__main__":
    main()
