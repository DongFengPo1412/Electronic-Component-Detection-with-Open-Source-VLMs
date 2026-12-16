"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R93)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R92_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round92-20261213\master_tables_r68_r92.json")
R92_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round92-20261213\PHASE1_THESIS_EVIDENCE_R68_R92.md")
R93_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213\phase1_round93_score_report.json")
R93_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213")


def main() -> None:
    master = json.loads(R92_MASTER_JSON.read_text(encoding="utf-8"))
    r93 = json.loads(R93_REPORT.read_text(encoding="utf-8"))
    assert r93.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r93_v1"
    master["sources_sha256"]["r93"] = {"path": str(R93_REPORT), "sha256": file_sha256(R93_REPORT)}
    master["round93_additions"] = {
        "qwen2_sub448_s1_s20": r93["arms"],
        "refs_s20_front": r93["refs_s20_front"],
    }
    (R93_ARTIFACTS / "master_tables_r68_r93.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R92_MASTER_MD.read_text(encoding="utf-8").replace("R68–R92", "R68–R93")
    a = r93["arms"]
    refs = r93["refs_s20_front"]
    s1 = a["qwen2_r93_s20_sub448_s1"]
    sv4 = a["qwen2_r93_s20_sub448_v4_rot4"]
    sv6 = a["qwen2_r93_s20_sub448_v6_rot4"]
    uv6 = a["qwen2_r93_s20_union_v6_rot4"]
    extra_md = [
        "",
        "## 表 P（Round 93 新增）：`Qwen2-VL-2B` 匹配尺度 `Sub-448` Stage-1 微调与纯 VLM 多尺度金字塔（`s20_front`, 111 GT）",
        "",
        f"- **Stage-1 定位与 `<64px` 召回演化**: `R76 Native T768` (`26/111`, `<64px: 6/65`) -> `R89 Zero-Shot Sub448` (`35/111`, `<64px: 11/65`) -> **`R93 SFT Sub448`** (`{s1['diag_size_fp']['stage1_geom_tp']}/111`, `<64px: {s1['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65`, Oracle 上限 `{s1['oracle_s2_f1_ceiling']:.4f}`) -> **`T768+Sub448` 多尺度并集** (`{uv6['diag_size_fp']['stage1_geom_tp']}/111`, `<64px: {uv6['diag_size_fp']['size_buckets']['<64px']['stage1_geom_tp']}/65`, Oracle `{uv6['oracle_s2_f1_ceiling']:.4f}`)。",
        f"- **两阶段端到端 Micro-F1**: `R81 T768+v4` `{refs['r81_t768_v4_1v']['micro_iou50']['f1']:.4f}` -> `R89 Zero-Shot Sub448+v4` `{refs['r89_zeroshot_sub448_v4_1v']['micro_iou50']['f1']:.4f}` -> **`R93 SFT Sub448 + v4 Rot4`** `{sv4['micro_iou50']['f1']:.4f}` / **`+ v6 Rot4`** `{sv6['micro_iou50']['f1']:.4f}` / **`Multi-Scale Union + v6 Rot4`** **`{uv6['micro_iou50']['f1']:.4f}`** (`Macro={uv6['macro_f1']:.4f}`)。",
    ]
    (R93_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R93.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R93_OK")


if __name__ == "__main__":
    main()
