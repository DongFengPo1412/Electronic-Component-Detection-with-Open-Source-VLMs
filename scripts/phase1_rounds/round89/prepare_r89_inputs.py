"""Prepare Round 89 Inputs & Freeze Protocol (no sealed GT read):
1. Verify Track A frozen Rot4 inputs:
   - R86 rob90 (2,992 views)
   - R87 fpic12_bf16 (644 views)
   - R87 nl60_v2 (884 views)
   - R88 qwen3_r88_crop7v6 adapter SHA-256
2. Prepare Track B Qwen2 2x2 zoomed 448x448 sub-tiles for s20_front (35 tiles x 4 = 140 sub-tiles)
   with exact partition of parent own_gx/own_gy regions and built-in coordinate unit check.
3. Freeze artifacts/protocol.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import TileSpec, inverse_map_box_from_tile  # noqa: E402

R86_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\inputs\r86_rob90_rot4_inputs_only.json")
R87_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_fpic12_bf16_rot4_inputs_only.json")
R87_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_nl60_v2_rot4_inputs_only.json")
R88_ADAPTER_V6 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\adapters\qwen3_r88_crop7v6\adapter_model.safetensors")
R88_TRAIN_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\raw\r88_crop7v6_train_meta.json")

R82_S20_TILES = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_s20_35tiles_inputs_only.json")
R76_Q2_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R76_Q2_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R81_Q2_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R81_Q2_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")

R89_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213")
R89_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213")


def unit_test_sub448_partition() -> None:
    parent = TileSpec(
        tile_index=0, row=0, col=0,
        roi_x1=1000, roi_y1=2000, roi_x2=1768, roi_y2=2768,
        valid_w=768, valid_h=768, tile_size=768,
        own_gx1=1000.0, own_gy1=2000.0, own_gx2=1691.0, own_gy2=2691.0,
        is_last_col=False, is_last_row=False,
    )
    # Test bottom-right quadrant center (x=544, y=544 inside 768 tile -> norm (500,500) in (320,320,448) subtile)
    sub_br = TileSpec(
        tile_index=3, row=1, col=1,
        roi_x1=1320, roi_y1=2320, roi_x2=1768, roi_y2=2768,
        valid_w=448, valid_h=448, tile_size=448,
        own_gx1=1384.0, own_gy1=2384.0, own_gx2=1691.0, own_gy2=2691.0,
        is_last_col=False, is_last_row=False,
    )
    gbb = inverse_map_box_from_tile([250.0, 250.0, 750.0, 750.0], sub_br)
    assert gbb["bbox"] == [1432.0, 2432.0, 1656.0, 2656.0], f"Unexpected subtile global box: {gbb}"
    _ = parent
    print("UNIT_TEST_SUB448_MAPPING_OK")


def build_q2_s20_sub448() -> Dict[str, Any]:
    doc = json.loads(R82_S20_TILES.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["tiles"]) == 35
    out_dir = R89_CACHE / "inputs" / "q2_s20_sub448"
    out_dir.mkdir(parents=True, exist_ok=True)

    quads = (
        ("q00", 0, 0, 0.0, 0.0, 384.0, 384.0),
        ("q01", 320, 0, 384.0, 0.0, 768.0, 384.0),
        ("q10", 0, 320, 0.0, 384.0, 384.0, 768.0),
        ("q11", 320, 320, 384.0, 384.0, 768.0, 768.0),
    )

    sub_tiles: List[Dict[str, Any]] = []
    sub_idx = 0
    for t in doc["tiles"]:
        assert_not_sealed_board(t["board_id"])
        ip = Path(t["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == t["image_sha256"]
        ts = t["tile_spec"]
        px1, py1 = int(ts["roi_x1"]), int(ts["roi_y1"])
        ogx1, ogy1, ogx2, ogy2 = float(ts["own_gx1"]), float(ts["own_gy1"]), float(ts["own_gx2"]), float(ts["own_gy2"])
        p_tidx = int(t["tile_index"])

        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (768, 768)
            for qtag, dx, dy, lx1, ly1, lx2, ly2 in quads:
                sub_p = out_dir / f"s20_t{p_tidx:03d}_{qtag}.png"
                if not sub_p.is_file():
                    rgb.crop((dx, dy, dx + 448, dy + 448)).save(sub_p, format="PNG")
                sub_spec = {
                    "tile_index": sub_idx,
                    "row": int(ts["row"]) * 2 + (1 if dy > 0 else 0),
                    "col": int(ts["col"]) * 2 + (1 if dx > 0 else 0),
                    "roi_x1": px1 + dx,
                    "roi_y1": py1 + dy,
                    "roi_x2": px1 + dx + 448,
                    "roi_y2": py1 + dy + 448,
                    "valid_w": 448,
                    "valid_h": 448,
                    "tile_size": 448,
                    "own_gx1": max(ogx1, px1 + lx1),
                    "own_gy1": max(ogy1, py1 + ly1),
                    "own_gx2": min(ogx2, px1 + lx2),
                    "own_gy2": min(ogy2, py1 + ly2),
                    "is_last_col": bool(ts["is_last_col"] and dx > 0),
                    "is_last_row": bool(ts["is_last_row"] and dy > 0),
                }
                sub_tiles.append(
                    {
                        "sub_id": f"s20_t{p_tidx:03d}_{qtag}",
                        "parent_tile_index": p_tidx,
                        "quad": qtag,
                        "side_id": t["side_id"],
                        "board_id": t["board_id"],
                        "tif_path": t["tif_path"],
                        "tile_index": sub_idx,
                        "tile_spec": sub_spec,
                        "image_path": str(sub_p),
                        "image_sha256": file_sha256(sub_p),
                    }
                )
                sub_idx += 1

    assert len(sub_tiles) == 140
    out_json = R89_CACHE / "inputs" / "r89_q2_s20_sub448_inputs_only.json"
    out_json.write_text(
        json.dumps({"schema_version": "r89_q2_s20_sub448_v1", "gt_included": False, "subtile_count": 140, "subtiles": sub_tiles}, indent=2),
        encoding="utf-8",
    )
    return {"subtile_count": 140, "inputs_sha256": file_sha256(out_json)}


def main() -> None:
    t0 = time.perf_counter()
    unit_test_sub448_partition()
    for sub in ("scripts", "inputs", "raw"):
        (R89_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R89_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    # Verify Track A inputs & Crop7-v6 adapter
    v6_tr = json.loads(R88_TRAIN_META.read_text(encoding="utf-8"))
    assert file_sha256(R88_ADAPTER_V6) == v6_tr["lora_sha256"]
    rob_doc = json.loads(R86_ROB_IN.read_text(encoding="utf-8"))
    fpic_doc = json.loads(R87_FPIC_IN.read_text(encoding="utf-8"))
    nl_doc = json.loads(R87_NL_IN.read_text(encoding="utf-8"))
    assert len(rob_doc["views"]) == 2992 and len(fpic_doc["views"]) == 644 and len(nl_doc["views"]) == 884

    # Verify Qwen2 frozen adapters
    q2_s1_m = json.loads(R76_Q2_S1_META.read_text(encoding="utf-8"))
    assert file_sha256(R76_Q2_S1_ADAPTER / "adapter_model.safetensors") == q2_s1_m["lora_sha256"]
    assert file_sha256(R76_Q2_S1_ADAPTER / "visual_merger_bf16.safetensors") == q2_s1_m["merger_sha256"]
    q2_s2_m = json.loads(R81_Q2_S2_META.read_text(encoding="utf-8"))
    assert file_sha256(R81_Q2_S2_ADAPTER / "adapter_model.safetensors") == q2_s2_m["lora_sha256"]
    assert file_sha256(R81_Q2_S2_ADAPTER / "visual_merger_bf16.safetensors") == q2_s2_m["merger_sha256"]

    sub_info = build_q2_s20_sub448()
    protocol = {
        "schema_version": "r89_protocol_v1",
        "round": "phase1_round89",
        "status": "FROZEN_PRE_EXECUTION",
        "tracks": {
            "track_a_v6_stress_and_bootstrap": {
                "hypothesis": "Replacing Crop7-v4 s101 with R88 Crop7-v6 improves precision, calibration, and overall F1 across Rob90 (clean/degraded), FPIC12 BF16, and NL60 v2, and achieves statistically robust paired family gains (>=+2.0 pp) on DSLR_DEV_6FAM.",
                "v6_lora_sha256": v6_tr["lora_sha256"],
                "rob90_views": len(rob_doc["views"]),
                "rob90_sha256": file_sha256(R86_ROB_IN),
                "fpic12_views": len(fpic_doc["views"]),
                "fpic12_sha256": file_sha256(R87_FPIC_IN),
                "nl60_views": len(nl_doc["views"]),
                "nl60_sha256": file_sha256(R87_NL_IN),
            },
            "track_b_qwen2_sub448_granularity": {
                "hypothesis": "Increasing Qwen2-VL-2B effective pixel density per component via pure-VLM 2x2 448px sub-tiling rescues <64px Stage-1 geometry recall on s20_front (111 GT) compared to native T768 tiling at identical weights.",
                "q2_s1_lora_sha256": q2_s1_m["lora_sha256"],
                "q2_s2_lora_sha256": q2_s2_m["lora_sha256"],
                **sub_info,
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R89_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PREPARE_R89_OK", **sub_info}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
