"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R98),
updating Table E (NL60) & Table U (FPIC12 / NL60 / Rob90 generalization of R97 Qwen3 Crop7-v8 Wide & Qwen2 R96 NL60 update).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R97_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213\master_tables_r68_r97.json")
R97_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213\PHASE1_THESIS_EVIDENCE_R68_R97.md")
R98_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213\phase1_round98_score_report.json")
R98_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213")


def _weak_str(pc: dict) -> str:
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def main() -> None:
    master = json.loads(R97_MASTER_JSON.read_text(encoding="utf-8"))
    r98 = json.loads(R98_REPORT.read_text(encoding="utf-8"))
    assert r98.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r98_v1"
    master["sources_sha256"]["r98"] = {"path": str(R98_REPORT), "sha256": file_sha256(R98_REPORT)}
    master["round98_additions"] = {
        "fpic12": r98["fpic12"],
        "nl60": r98["nl60"],
        "rob90": r98["rob90"],
    }
    (R98_ARTIFACTS / "master_tables_r68_r98.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R97_MASTER_MD.read_text(encoding="utf-8").replace("R68–R97", "R68–R98")
    anchor = "| `qwen2_r85_rot4_nl_cpu` | cpu_filter_control | 0.3172 | 3 | 12/12 |"
    assert anchor in md_text, "Could not locate Table E anchor line"

    nl = r98["nl60"]
    e_rows = [
        f"| **`qwen3_r98_v8_wide_nl_scoped`** | true_vlm_reinfer+S2 | **{nl['qwen3_r98_v8_wide_nl_scoped']['overall']['f1']:.4f}** | {nl['qwen3_r98_v8_wide_nl_scoped']['unauth_leaks']} | {nl['qwen3_r98_v8_wide_nl_scoped']['absent_empty']} |",
        f"| **`qwen3_r98_v6_v8wide_nl_scoped`** | true_vlm_reinfer+S2 | **{nl['qwen3_r98_v6_v8wide_nl_scoped']['overall']['f1']:.4f}** | {nl['qwen3_r98_v6_v8wide_nl_scoped']['unauth_leaks']} | {nl['qwen3_r98_v6_v8wide_nl_scoped']['absent_empty']} |",
        f"| **`qwen3_r98_v6_v8wide_nl_cpu`** | cpu_filter_control | **{nl['qwen3_r98_v6_v8wide_nl_cpu']['overall']['f1']:.4f}** | {nl['qwen3_r98_v6_v8wide_nl_cpu']['unauth_leaks']} | {nl['qwen3_r98_v6_v8wide_nl_cpu']['absent_empty']} |",
        anchor,
        f"| **`qwen2_r98_union_v7_nl_cpu`** | cpu_filter_control | **{nl['qwen2_r98_union_v7_nl_cpu']['overall']['f1']:.4f}** | {nl['qwen2_r98_union_v7_nl_cpu']['unauth_leaks']} | {nl['qwen2_r98_union_v7_nl_cpu']['absent_empty']} |",
        f"| **`qwen2_r98_union_v4v6v7_nl_cpu`** | cpu_filter_control | **{nl['qwen2_r98_union_v4v6v7_nl_cpu']['overall']['f1']:.4f}** | {nl['qwen2_r98_union_v4v6v7_nl_cpu']['unauth_leaks']} | {nl['qwen2_r98_union_v4v6v7_nl_cpu']['absent_empty']} |",
    ]
    md_text = md_text.replace(anchor, "\n".join(e_rows), 1)

    fp_ref = r98["fpic12"]["ref_r89_v6_fpic12"]["fpic12_189gt"]
    fp_v8 = r98["fpic12"]["qwen3_r98_v8_wide_fpic12"]["fpic12_189gt"]
    fp_8v = r98["fpic12"]["qwen3_r98_v6_v8wide_fpic12_8v"]["fpic12_189gt"]
    rb_ref = r98["rob90"]["ref_r89_v6_rob90"]
    rb_8v = r98["rob90"]["qwen3_r98_v6_v8wide_rob90_8v"]

    extra_md = [
        "",
        "## 表 U（Round 98 新增）：`Qwen3 R97 Crop7-v8 Wide` 全外部压力/跨域泛化（`FPIC12` / `NL60` / `Rob90`）与 `Qwen2 R96 NL60` 升级",
        "",
        f"- **FPIC12 跨域零样本 (`189 GT`, 0 FPIC 训练)**: `R89 v6` `Micro={fp_ref['micro_iou50']['f1']:.4f}` (`Macro={fp_ref['macro_f1']:.4f}`) -> `v8_wide` **`Micro={fp_v8['micro_iou50']['f1']:.4f}` (`Macro={fp_v8['macro_f1']:.4f}`, `{_weak_str(fp_v8['per_class'])}`)** / **`v6+v8_wide (8v)` `Micro={fp_8v['micro_iou50']['f1']:.4f}` (`Macro={fp_8v['macro_f1']:.4f}`, `AP50={fp_8v['coco_ap']['micro_AP50']:.4f}`, `{_weak_str(fp_8v['per_class'])}`)**。",
        f"- **NL60 (`251` 域内 GT)**: Direct `v6+v8_wide Scoped` = **`{nl['qwen3_r98_v6_v8wide_nl_scoped']['overall']['f1']:.4f}`** (`leaks={nl['qwen3_r98_v6_v8wide_nl_scoped']['unauth_leaks']}`); Path F CPU Filter (`R97 v6+v8 8v`) = **`{nl['qwen3_r98_v6_v8wide_nl_cpu']['overall']['f1']:.4f}`**；`Qwen2 R96 Union_v467 CPU` **`0.3172 -> {nl['qwen2_r98_union_v4v6v7_nl_cpu']['overall']['f1']:.4f}`** (`Union_v7 = {nl['qwen2_r98_union_v7_nl_cpu']['overall']['f1']:.4f}`, 全部 `12/12` 缺席全空通过)。",
        f"- **Rob90 手机退化压力 (`5 x 176 GT`)**: `R89 v6` `mean_5cond={rb_ref['mean_5cond_f1']:.4f}` -> **`v6+v8_wide (8v)` `mean_5cond={rb_8v['mean_5cond_f1']:.4f}`** (`clean={rb_8v['clean']['f1']:.4f}`, `blur={rb_8v['blur_sigma1_5']['f1']:.4f}`, `jpeg={rb_8v['jpeg_q25']['f1']:.4f}`, `lowlight={rb_8v['lowlight_glare']['f1']:.4f}`, `persp={rb_8v['perspective_tilt']['f1']:.4f}`)。",
    ]
    (R98_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R98.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R98_OK")


if __name__ == "__main__":
    main()
