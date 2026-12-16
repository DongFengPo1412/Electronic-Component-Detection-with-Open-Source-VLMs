"""Round 98 Step 2: Render wide-context (504px, ctx=2.6, min_side=128.0, box_expand=0.05, box_width=2)
Rot4 evaluation views for all 3 non-DSLR-clean generalization suites (ZERO GT read):
  - fpic12_bf16: 161 proposals x 4 = 644 views
  - nl60_v2:     221 proposals x 4 = 884 views
  - rob90:       748 proposals x 4 = 2,992 views
Total = 4,520 wide-context Rot4 views, plus pre-registered R98 protocol.json.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from prepare_r84_corpora import render_redbox_crop_v5  # noqa: E402

R97_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213\adapters\qwen3_r97_crop7v8_wide")
R97_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213\raw\r97_crop7v8_wide_train_meta.json")

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R86_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\inputs\r86_rob90_rot4_inputs_only.json")
R87_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_fpic12_bf16_rot4_inputs_only.json")
R87_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_nl60_v2_rot4_inputs_only.json")

R98_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round98-20261213")
R98_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round98-20261213")


def _render_suite(
    proposals: List[Dict[str, Any]],
    src_by_key: Dict[str, Dict[str, Any]],
    key_field: str,
    crops_dir: Path,
    extra_keys: tuple[str, ...],
) -> List[Dict[str, Any]]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in proposals:
        grouped[p[key_field]].append(p)

    views: List[Dict[str, Any]] = []
    for k, plist in sorted(grouped.items()):
        src = src_by_key[k]
        ip = Path(src["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == src["image_sha256"], f"Source image SHA mismatch: {ip}"
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            for p in plist:
                cid = p["crop_id"]
                for rot_tag in ("orig", "rot90", "rot180", "rot270"):
                    vp = crops_dir / f"{cid}__{rot_tag}.png"
                    if not vp.is_file():
                        render_redbox_crop_v5(
                            rgb, p["bbox"], out_size=504, context_scale=2.6, min_side=128.0, aug=rot_tag, box_expand=0.05, box_width=2
                        ).save(vp, format="PNG")
                    row = {
                        "view_id": f"{cid}__{rot_tag}", "crop_id": cid, "view": rot_tag,
                        "orig_label": p["orig_label"], "bbox": p["bbox"],
                        "image_path": str(vp), "image_sha256": file_sha256(vp),
                    }
                    for ek in extra_keys:
                        row[ek] = p[ek]
                    views.append(row)
    return views


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("inputs", "raw"):
        (R98_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R98_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    r97_m = json.loads(R97_META.read_text(encoding="utf-8"))
    assert file_sha256(R97_ADAPTER / "adapter_model.safetensors") == r97_m["lora_sha256"]

    # 1. FPIC12 (161 proposals -> 644 views)
    fpic_wins = {w["window_id"]: w for w in json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]}
    fpic_props = json.loads(R87_FPIC_IN.read_text(encoding="utf-8"))["proposals"]
    for p in fpic_props:
        assert p["family"] not in FORBIDDEN_SEALED_BOARDS
    fpic_views = _render_suite(
        fpic_props, fpic_wins, "window_id",
        R98_CACHE / "inputs" / "fpic12_v8_wide_rot4",
        ("case_id", "window_id", "family"),
    )
    assert len(fpic_views) == 644
    fpic_out = R98_CACHE / "inputs" / "r98_fpic12_v8_wide_rot4_inputs_only.json"
    fpic_out.write_text(json.dumps({"schema_version": "r98_fpic12_v8_v1", "gt_included": False, "proposals": fpic_props, "views": fpic_views}, indent=2), encoding="utf-8")

    # 2. NL60 (221 proposals -> 884 views)
    nl_qs = {q["query_id"]: q for q in json.loads(R78_NL_IN.read_text(encoding="utf-8"))["queries"]}
    nl_props = json.loads(R87_NL_IN.read_text(encoding="utf-8"))["proposals"]
    for p in nl_props:
        assert_not_sealed_board(p["board_id"])
    nl_views = _render_suite(
        nl_props, nl_qs, "query_id",
        R98_CACHE / "inputs" / "nl60_v8_wide_rot4",
        ("query_id", "tile_key", "board_id"),
    )
    assert len(nl_views) == 884
    nl_out = R98_CACHE / "inputs" / "r98_nl60_v8_wide_rot4_inputs_only.json"
    nl_out.write_text(json.dumps({"schema_version": "r98_nl60_v8_v1", "gt_included": False, "proposals": nl_props, "views": nl_views}, indent=2), encoding="utf-8")

    # 3. Rob90 (748 proposals -> 2,992 views)
    rob_cases = {c["case_id"]: c for c in json.loads(R79_ROB_IN.read_text(encoding="utf-8"))["cases"]}
    rob_props = json.loads(R86_ROB_IN.read_text(encoding="utf-8"))["proposals"]
    for p in rob_props:
        assert_not_sealed_board(p["board_id"])
    rob_views = _render_suite(
        rob_props, rob_cases, "case_id",
        R98_CACHE / "inputs" / "rob90_v8_wide_rot4",
        ("case_id", "board_id"),
    )
    assert len(rob_views) == 2992
    rob_out = R98_CACHE / "inputs" / "r98_rob90_v8_wide_rot4_inputs_only.json"
    rob_out.write_text(json.dumps({"schema_version": "r98_rob90_v8_v1", "gt_included": False, "proposals": rob_props, "views": rob_views}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r98_protocol_v1",
        "round": "phase1_round98",
        "status": "PRE_REGISTERED",
        "goal": (
            "Evaluate frozen Qwen3 R97 Crop7-v8 Wide (ctx=2.6) & v6+v8 8-view ensemble across FPIC12 (189 GT), "
            "NL60 (251 GT), and Rob90 (5x176 GT), plus project Qwen2 R96 Multi-Scale Union onto NL60 CPU-filter."
        ),
        "r97_lora_sha256": r97_m["lora_sha256"],
        "inputs": {
            "fpic12": {"path": str(fpic_out), "sha256": file_sha256(fpic_out), "views": 644},
            "nl60": {"path": str(nl_out), "sha256": file_sha256(nl_out), "views": 884},
            "rob90": {"path": str(rob_out), "sha256": file_sha256(rob_out), "views": 2992},
        },
        "hypotheses": {
            "H1_fpic12": "v8_wide and v6+v8_wide 8v improve zero-shot cross-domain FPIC12 Micro-F1 & Macro-F1 over R89 v6 (0.3393 / 0.2749).",
            "H2_nl60": "v8_wide and v6+v8_wide lift Direct Scoped NL60 Micro-F1 over R89 v6 Scoped (0.6887) and Path F CPU-filter over 0.8161 while maintaining 12/12 absent empty.",
            "H3_rob90": "v6+v8_wide 8v improves Rob90 robustness across >=4/5 degradation conditions over R89 v6.",
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R98_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R98_V8_STRESS_OK fpic12={len(fpic_views)} nl60={len(nl_views)} rob90={len(rob_views)}")


if __name__ == "__main__":
    main()
