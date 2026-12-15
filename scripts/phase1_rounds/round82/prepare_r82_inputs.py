"""Prepare Round 82 inputs and frozen protocol (no GT read):
1. Extract 35 s20_front tiles from R81 Pareto inputs for Track A batched full-res 768px Stage-1 speedup.
2. Extract 12 768x768 FPIC12 windows (NAT6 + Extra6, zero overlap with FORBIDDEN_SEALED_BOARDS) for pure FICS-DSLR -> FPIC12 cross-domain evaluation.
3. Slice each 768x768 FPIC12 window into 2x2 non-overlapping 384x384 sub-tiles (48 total) for DeepSeek.
4. Freeze artifacts/protocol.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402

R13_NAT6_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\qwen3_r13_nat6_inputs_only.json")
R18_EXTRA6_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\qwen3_r18_fpic_extra6_inputs_only.json")
R75_DS_PROMPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\ds_sub384_s20_inputs_only.json")
R81_PARETO_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_pareto_s4_s20_101_inputs_only.json")

R82_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213")
R82_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round82-20261213")

SUB384_BOXES = (
    (0, 0, 384, 384),
    (384, 0, 768, 384),
    (0, 384, 384, 768),
    (384, 384, 768, 768),
)


def main() -> None:
    t0 = time.perf_counter()
    for sub in (
        "scripts",
        "inputs",
        "inputs/fpic12_sub384",
        "stage2_crops/s20_bf16_b4",
        "stage2_crops/s20_nf4_b4",
        "stage2_crops/fpic12_q3",
        "stage2_crops/fpic12_q2",
        "stage2_crops/fpic12_ds",
        "raw",
    ):
        (R82_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R82_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Track A: 35 s20_front tiles
    r81_doc = json.loads(R81_PARETO_IN.read_text(encoding="utf-8"))
    assert r81_doc.get("gt_included") is False
    s20_tiles = [dict(t) for t in r81_doc["tiles"] if t["side_id"] == "s20_front"]
    assert len(s20_tiles) == 35
    for t in s20_tiles:
        assert_not_sealed_board(t["board_id"])
        ip = Path(t["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == t["image_sha256"]

    s20_out = R82_CACHE / "inputs" / "r82_s20_35tiles_inputs_only.json"
    s20_out.write_text(
        json.dumps({"schema_version": "r82_s20_35tiles_v1", "gt_included": False, "tile_count": 35, "tiles": s20_tiles}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Track B: 12 FPIC12 768x768 windows + 48 DeepSeek 384x384 sub-tiles
    nat6_doc = json.loads(R13_NAT6_IN.read_text(encoding="utf-8"))
    ext6_doc = json.loads(R18_EXTRA6_IN.read_text(encoding="utf-8"))
    assert nat6_doc.get("gt_included") is False and ext6_doc.get("gt_included") is False

    ds_prompt = json.loads(R75_DS_PROMPTS.read_text(encoding="utf-8"))["tiles"][0]["prompt"]

    fpic_windows: List[Dict[str, Any]] = []
    ds_subtiles: List[Dict[str, Any]] = []
    seen_cases = set()
    for subset_name, src_doc in (("nat6", nat6_doc), ("extra6", ext6_doc)):
        six_cases = [c for c in src_doc["cases_768"] if c.get("query_kind") == "six_class"]
        assert len(six_cases) == 6, f"Expected 6 six_class in {subset_name}, got {len(six_cases)}"
        for c in six_cases:
            cid = c["case_id"]
            fam = c["family"]
            assert cid not in seen_cases
            seen_cases.add(cid)
            assert fam not in FORBIDDEN_SEALED_BOARDS, f"Sealed FPIC board leaked: {fam}"
            ip = Path(c["image_path"])
            assert_not_sealed_path(ip)
            assert file_sha256(ip) == c["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                assert rgb.size == (768, 768), f"Unexpected size {rgb.size} for {cid}"
                for qi, (qx1, qy1, qx2, qy2) in enumerate(SUB384_BOXES):
                    sub_p = R82_CACHE / "inputs" / "fpic12_sub384" / f"{c['window_id']}_q{qi}.png"
                    if not sub_p.is_file():
                        rgb.crop((qx1, qy1, qx2, qy2)).save(sub_p, format="PNG")
                    ds_subtiles.append(
                        {
                            "case_id": cid,
                            "window_id": c["window_id"],
                            "family": fam,
                            "subset": subset_name,
                            "quad_index": qi,
                            "offset_xy": [qx1, qy1],
                            "image_path": str(sub_p),
                            "image_sha256": file_sha256(sub_p),
                            "prompt": ds_prompt,
                        }
                    )
            fpic_windows.append(
                {
                    "case_id": cid,
                    "window_id": c["window_id"],
                    "family": fam,
                    "subset": subset_name,
                    "image_path": str(ip),
                    "image_sha256": c["image_sha256"],
                }
            )

    assert len(fpic_windows) == 12 and len(ds_subtiles) == 48
    fpic_out = R82_CACHE / "inputs" / "r82_fpic12_inputs_only.json"
    fpic_out.write_text(
        json.dumps(
            {
                "schema_version": "r82_fpic12_inputs_v1",
                "gt_included": False,
                "windows_count": len(fpic_windows),
                "ds_subtiles_count": len(ds_subtiles),
                "windows": fpic_windows,
                "ds_subtiles": ds_subtiles,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Freeze protocol.json
    protocol = {
        "schema_version": "r82_protocol_v1",
        "round": "phase1_round82",
        "title": "Full-Res 768px Batched Stage-1 Speedup & Pure FICS-DSLR -> FPIC12 Zero-Shot Cross-Domain 3-Model Benchmark",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_prepare": False,
        "frozen_inputs": {
            "s20_35tiles": {"path": str(s20_out), "sha256": file_sha256(s20_out)},
            "fpic12_inputs": {"path": str(fpic_out), "sha256": file_sha256(fpic_out)},
        },
        "frozen_adapters": {
            "qwen3_s1_600": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600",
            "qwen3_crop7_v4_s101": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101",
            "qwen2_s1_600": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600",
            "qwen2_r81_crop7v4": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4",
            "ds_sub384_s1": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\ds_sub384_s1",
            "ds_crop7_v2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_crop7_v2",
        },
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R82_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R82_OK s20_tiles=35 fpic_windows=12 ds_subtiles=48 wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
