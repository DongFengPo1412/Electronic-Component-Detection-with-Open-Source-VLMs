"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R102)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R101_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213\master_tables_r68_r101.json")
R101_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213\PHASE1_THESIS_EVIDENCE_R68_R101.md")
R102_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round102-20261213\phase1_round102_score_report.json")
R102_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round102-20261213")


def main() -> None:
    master = json.loads(R101_MASTER_JSON.read_text(encoding="utf-8"))
    r102 = json.loads(R102_REPORT.read_text(encoding="utf-8"))
    assert r102.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r102_v1"
    master["sources_sha256"]["r102"] = {"path": str(R102_REPORT), "sha256": file_sha256(R102_REPORT)}
    master["round102_additions"] = {
        "nl60": r102["nl60"],
        "refs_matched": r102["refs_matched"],
        "s1_proposals_emitted": r102["s1_proposals_emitted"],
    }
    (R102_ARTIFACTS / "master_tables_r68_r102.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R101_MASTER_MD.read_text(encoding="utf-8").replace("R68–R101", "R68–R102")
    anchor = "| `qwen2_r85_rot4_nl_cpu` | cpu_filter_control | 0.3172 | 3 | 12/12 |"
    assert anchor in md_text, "Could not locate Table E anchor"

    nl = r102["nl60"]
    rf = r102["refs_matched"]
    e_rows = [
        f"| `qwen2_r76_s1_600_nl` (R78 untuned) | true_vlm_reinfer | {rf['ref_r78_qwen2_s1_nl']['overall']['f1']:.4f} | {rf['ref_r78_qwen2_s1_nl']['unauth_leaks']} | {rf['ref_r78_qwen2_s1_nl']['absent_empty']} |",
        f"| `qwen2_r102_nl_s1_v2` (warm-start S1 only) | true_vlm_reinfer | {nl['qwen2_r102_nl_s1_v2']['overall']['f1']:.4f} | {nl['qwen2_r102_nl_s1_v2']['unauth_leaks']} | {nl['qwen2_r102_nl_s1_v2']['absent_empty']} |",
        f"| **`qwen2_r102_nl_2stage_v7_pure`** | true_vlm_reinfer+S2 | **{nl['qwen2_r102_nl_2stage_v7_pure']['overall']['f1']:.4f}** | {nl['qwen2_r102_nl_2stage_v7_pure']['unauth_leaks']} | {nl['qwen2_r102_nl_2stage_v7_pure']['absent_empty']} |",
        f"| **`qwen2_r102_nl_2stage_v7_scoped`** | true_vlm_reinfer+S2 | **{nl['qwen2_r102_nl_2stage_v7_scoped']['overall']['f1']:.4f}** | {nl['qwen2_r102_nl_2stage_v7_scoped']['unauth_leaks']} | {nl['qwen2_r102_nl_2stage_v7_scoped']['absent_empty']} |",
        f"| **`qwen2_r102_nl_2stage_v6v7_scoped`** | true_vlm_reinfer+S2 | **{nl['qwen2_r102_nl_2stage_v6v7_scoped']['overall']['f1']:.4f}** | {nl['qwen2_r102_nl_2stage_v6v7_scoped']['unauth_leaks']} | {nl['qwen2_r102_nl_2stage_v6v7_scoped']['absent_empty']} |",
        f"| `deepseek_r75_sub384_nl` (R78 ref) | true_vlm_reinfer | {rf['ref_r78_deepseek_s1_nl']['overall']['f1']:.4f} | {rf['ref_r78_deepseek_s1_nl']['unauth_leaks']} | {rf['ref_r78_deepseek_s1_nl']['absent_empty']} |",
        anchor,
    ]
    md_text = md_text.replace(anchor, "\n".join(e_rows), 1)

    q2r = rf["ref_r78_qwen2_s1_nl"]
    s1v = nl["qwen2_r102_nl_s1_v2"]
    v7p = nl["qwen2_r102_nl_2stage_v7_pure"]
    v7s = nl["qwen2_r102_nl_2stage_v7_scoped"]
    v67s = nl["qwen2_r102_nl_2stage_v6v7_scoped"]
    extra_md = [
        "",
        "## 表 Y（Round 102 新增）：`Qwen2-VL-2B` 温启动直接自然语言指令重推理（`NL60`, 60 查询 / 251 GT）与三模型对称指令能力对照",
        "",
        f"- **R78 未微调指令基线 vs R102 温启动 NL S1 (`960` 条双语平衡语料)**: Direct S1 `Micro-F1 = {q2r['overall']['f1']:.4f} -> {s1v['overall']['f1']:.4f}`, 越权误报 (Leaks) `= {q2r['unauth_leaks']} -> {s1v['unauth_leaks']}`, 缺席全空通过 `= {q2r['absent_empty']} -> {s1v['absent_empty']}`, 切图响应率 `{s1v['switch_rate']:.2f}`。",
        f"- **直接重推理 + Stage-2 核验 (`R96 v7` & `v6+v7`)**: `2stage_v7_pure` = **{v7p['overall']['f1']:.4f}** (`leaks={v7p['unauth_leaks']}`), `2stage_v7_scoped` = **{v7s['overall']['f1']:.4f}** (`leaks={v7s['unauth_leaks']}`, `absent={v7s['absent_empty']}`), `2stage_v6v7_scoped` = **{v67s['overall']['f1']:.4f}** (`leaks={v67s['unauth_leaks']}`, `absent={v67s['absent_empty']}`)。",
        f"- **三模型对称 NL60 直接重推理对照**: Qwen3 (`R98 v6+v8_wide Scoped = 0.7115`, `leaks=1`, `absent=12/12`; CPU筛选 `0.8432`) > Qwen2 (`R102 v7/v6v7 Scoped = {max(v7s['overall']['f1'], v67s['overall']['f1']):.4f}`, CPU筛选 `0.5553`) >> DeepSeek (`R78 = 0.0055`, `absent=0/12`)。",
    ]
    (R102_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R102.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R102_OK")


if __name__ == "__main__":
    main()
