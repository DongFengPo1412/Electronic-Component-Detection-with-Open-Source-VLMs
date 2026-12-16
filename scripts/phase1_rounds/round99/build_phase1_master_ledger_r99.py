"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R99),
cleaning R98 Table U minor wording, updating Table F & Table G with Qwen2 R99 external results,
and appending Table V (Round 99).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R98_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213\master_tables_r68_r98.json")
R98_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213\PHASE1_THESIS_EVIDENCE_R68_R98.md")
R99_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213\phase1_round99_score_report.json")
R99_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213")


def _weak_str(pc: dict) -> str:
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    master = json.loads(R98_MASTER_JSON.read_text(encoding="utf-8"))
    r99 = json.loads(R99_REPORT.read_text(encoding="utf-8"))
    assert r99.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r99_v1"
    master["sources_sha256"]["r99"] = {"path": str(R99_REPORT), "sha256": file_sha256(R99_REPORT)}
    master["round99_additions"] = {
        "qwen2_fpic12": r99["fpic12"],
        "qwen2_rob90": r99["rob90"],
    }
    (R99_ARTIFACTS / "master_tables_r68_r99.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R98_MASTER_MD.read_text(encoding="utf-8").replace("R68–R98", "R68–R99")
    md_text = md_text.replace("全部 `12/12` 缺席全空通过", "Qwen3 `12/12`, Qwen2 `11/12` 缺席全空通过")

    fu = r99["fpic12"]["qwen2_r99_fpic12_union_v7_rot4"]["fpic12_189gt"]
    fs = r99["fpic12"]["qwen2_r99_fpic12_sub448_v7_rot4"]["fpic12_189gt"]
    ru = r99["rob90"]["qwen2_r99_rob90_union_v7_rot4"]
    rt = r99["rob90"]["qwen2_r99_rob90_t768_v7_rot4"]

    fg_anchor = "对比 Qwen2 `0.0279`、DeepSeek `0.0000`。"
    assert fg_anchor in md_text
    md_text = md_text.replace(
        fg_anchor,
        f"历史 R82 Qwen2 `0.0279`、DeepSeek `0.0000`；**R99 Qwen2 多尺度升级 (`Union+v7`) `FPIC12` 升至 `{fu['micro_iou50']['f1']:.4f}` (`Sub448+v7={fs['micro_iou50']['f1']:.4f}`)**；**R99 Qwen2 `Rob90` (`Union+v7`)**: `clean={ru['clean']['f1']:.4f}`, `blur={ru['blur_sigma1_5']['f1']:.4f}`, `jpeg={ru['jpeg_q25']['f1']:.4f}`, `lowlight={ru['lowlight_glare']['f1']:.4f}`, `persp={ru['perspective_tilt']['f1']:.4f}` (`mean_5cond={ru['mean_5cond_f1']:.4f}`) 。",
        1,
    )

    extra_md = [
        "",
        "## 表 V（Round 99 新增）：`Qwen2-VL-2B` R96 多尺度金字塔外部泛化验证（`FPIC12` / `Rob90`）",
        "",
        f"- **FPIC12 跨域零样本 (`189 GT`, 0 FPIC 训练)**: `R82 Native T768+v4` `Micro=0.0279` -> `R99 T768+v7` `{r99['fpic12']['qwen2_r99_fpic12_t768_v7_rot4']['fpic12_189gt']['micro_iou50']['f1']:.4f}` -> `R99 Sub448+v7` **`{fs['micro_iou50']['f1']:.4f}`** -> **`R99 Union+v7` `{fu['micro_iou50']['f1']:.4f}`** (`Macro={fu['macro_f1']:.4f}`, `GeomTP={fu['geom_1to1_tp']}/189`, `{_weak_str(fu['per_class'])}`)。",
        f"- **Rob90 手机退化压力 (`5 x 176 GT`)**: `T768+v7` `mean_5cond={rt['mean_5cond_f1']:.4f}` -> **`Union+v7` `mean_5cond={ru['mean_5cond_f1']:.4f}`** (`clean={ru['clean']['f1']:.4f}`, `blur={ru['blur_sigma1_5']['f1']:.4f} ({ru['blur_sigma1_5']['retention_vs_clean']:.2f}x)`, `jpeg={ru['jpeg_q25']['f1']:.4f} ({ru['jpeg_q25']['retention_vs_clean']:.2f}x)`, `lowlight={ru['lowlight_glare']['f1']:.4f} ({ru['lowlight_glare']['retention_vs_clean']:.2f}x)`, `persp={ru['perspective_tilt']['f1']:.4f} ({ru['perspective_tilt']['retention_vs_clean']:.2f}x)`)。",
    ]
    (R99_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R99.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R99_OK")


if __name__ == "__main__":
    main()
