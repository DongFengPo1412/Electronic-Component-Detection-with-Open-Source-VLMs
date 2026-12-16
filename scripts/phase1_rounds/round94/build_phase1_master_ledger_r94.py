"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R94)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R93_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213\master_tables_r68_r93.json")
R93_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213\PHASE1_THESIS_EVIDENCE_R68_R93.md")
R94_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round94-20261213\phase1_round94_score_report.json")
R94_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round94-20261213")


def main() -> None:
    master = json.loads(R93_MASTER_JSON.read_text(encoding="utf-8"))
    r94 = json.loads(R94_REPORT.read_text(encoding="utf-8"))
    assert r94.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r94_v1"
    master["sources_sha256"]["r94"] = {"path": str(R94_REPORT), "sha256": file_sha256(R94_REPORT)}
    master["round94_additions"] = {
        "qwen2_sub448_3boards_and_4fam": r94["arms"],
        "refs_matched": r94["refs_matched"],
    }
    (R94_ARTIFACTS / "master_tables_r68_r94.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R93_MASTER_MD.read_text(encoding="utf-8").replace("R68–R93", "R68–R94")
    r85 = r94["refs_matched"]["r85_t768_v4_rot4"]["4family_combined_273gt"]
    sv6 = r94["arms"]["qwen2_r94_sub448_v6_rot4"]["4family_combined_273gt"]
    uv4 = r94["arms"]["qwen2_r94_union_v4_rot4"]["4family_combined_273gt"]
    uv6 = r94["arms"]["qwen2_r94_union_v6_rot4"]["4family_combined_273gt"]
    uv6_3 = r94["arms"]["qwen2_r94_union_v6_rot4"]["3board_fresh_162gt"]
    extra_md = [
        "",
        "## 表 Q（Round 94 新增）：`Qwen2-VL-2B` Sub-448 与多尺度金字塔跨板泛化（`s2/s3/s4` 3 新板 + 4 家族 273 GT）",
        "",
        f"- **4 家族合并 (`s2+s3+s4+s20`, 273 GT)**: `R85 Native T768+v4` `Micro-F1={r85['micro_iou50']['f1']:.4f}` (`Macro={r85['macro_f1']:.4f}`, `<64px={r85['size_diag']['size_buckets']['<64px']['stage1_geom_tp']}/{r85['size_diag']['size_buckets']['<64px']['gt']}`) -> `Sub448+v6` **`{sv6['micro_iou50']['f1']:.4f}`** (`Macro={sv6['macro_f1']:.4f}`) -> **`Union+v4` `{uv4['micro_iou50']['f1']:.4f}` / `Union+v6` `{uv6['micro_iou50']['f1']:.4f}`** (`Macro={uv6['macro_f1']:.4f}`, `GeomTP={uv6['size_diag']['stage1_geom_tp']}/273`, `<64px={uv6['size_diag']['size_buckets']['<64px']['stage1_geom_tp']}/{uv6['size_diag']['size_buckets']['<64px']['gt']}`, 3 新鲜板 `Micro-F1={uv6_3['micro_iou50']['f1']:.4f}`)。",
    ]
    (R94_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R94.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R94_OK")


if __name__ == "__main__":
    main()
