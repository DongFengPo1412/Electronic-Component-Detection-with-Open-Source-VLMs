"""Prepare strictly GT-free inputs for Round 77:
1. 5 fresh DSLR_DEV_6FAM boards (s1_front, s2_front, s3_front, s4_front, s30_front) @ 768x768 -> 471 tiles
2. s4_front @ 384x384 -> 264 sub-tiles for DeepSeek
3. Frozen protocol.json
Zero GT or CSV files read!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import generate_padded_tiles_768, render_tile_image  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R77_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213")
R77_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round77-20261213")

FRESH_SIDES = ("s1_front", "s2_front", "s3_front", "s4_front", "s30_front")


def main() -> None:
    R77_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    t768_dir = R77_CACHE / "inputs" / "t768"
    s4_sub_dir = R77_CACHE / "inputs" / "s4_sub384"
    t768_dir.mkdir(parents=True, exist_ok=True)
    s4_sub_dir.mkdir(parents=True, exist_ok=True)

    r70_doc = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    w_roi_by_sid = {b["side_id"]: b for b in r70_doc["w_roi_6board"]}

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    # Strictly copy ONLY non-GT metadata (never touch csv_path)
    idx_meta_by_sid = {
        e["side_id"]: {
            "board_id": e["board_id"],
            "side_id": e["side_id"],
            "family_id": e["family_id"],
            "tif_path": e["tif_path"],
        }
        for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"]
    }

    boards_t768: List[Dict[str, Any]] = []
    total_t768 = 0
    s4_sub_tiles: List[Dict[str, Any]] = []
    s4_roi_box: List[int] = []
    s4_stride = 0

    for sid in FRESH_SIDES:
        meta = idx_meta_by_sid[sid]
        roi_entry = w_roi_by_sid[sid]
        assert_not_sealed_board(meta["board_id"])
        tif_p = Path(meta["tif_path"])
        assert_not_sealed_path(tif_p)
        roi_box = [int(v) for v in roi_entry["roi_box"]]
        tiles_768, stride_768 = generate_padded_tiles_768(roi_box, tile_size=768, overlap=0.20)

        board_tiles: List[Dict[str, Any]] = []
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for t in tiles_768:
                out_p = t768_dir / f"{sid}_t{t.tile_index:03d}.png"
                render_tile_image(board_rgb, t).save(out_p, format="PNG")
                board_tiles.append(
                    {
                        "side_id": sid,
                        "board_id": meta["board_id"],
                        "family_id": meta["family_id"],
                        "tile_index": t.tile_index,
                        "tile_spec": t.to_dict(),
                        "image_path": str(out_p),
                        "image_sha256": file_sha256(out_p),
                    }
                )

            if sid == "s4_front":
                s4_roi_box = roi_box
                tiles_384, s4_stride = generate_padded_tiles_768(roi_box, tile_size=384, overlap=0.20)
                for t in tiles_384:
                    out_p = s4_sub_dir / f"s4_front_sub384_t{t.tile_index:03d}.png"
                    render_tile_image(board_rgb, t).save(out_p, format="PNG")
                    s4_sub_tiles.append(
                        {
                            "side_id": sid,
                            "board_id": meta["board_id"],
                            "family_id": meta["family_id"],
                            "tile_index": t.tile_index,
                            "tile_size": 384,
                            "stride": s4_stride,
                            "tile_spec": t.to_dict(),
                            "image_path": str(out_p),
                            "image_sha256": file_sha256(out_p),
                        }
                    )

        total_t768 += len(board_tiles)
        boards_t768.append(
            {
                "side_id": sid,
                "board_id": meta["board_id"],
                "family_id": meta["family_id"],
                "tif_path": str(tif_p),
                "roi_box": roi_box,
                "stride": stride_768,
                "tile_count": len(board_tiles),
                "tiles": board_tiles,
            }
        )
        print(f"[prepare_r77] {sid}: t768={len(board_tiles)}", flush=True)

    assert total_t768 == 471, f"Expected 471 t768 tiles, got {total_t768}"
    assert len(s4_sub_tiles) == 264, f"Expected 264 s4 sub384 tiles, got {len(s4_sub_tiles)}"

    t768_json = R77_CACHE / "inputs" / "r77_5board_t768_inputs_only.json"
    t768_json.write_text(
        json.dumps(
            {
                "schema_version": "r77_5board_t768_inputs_only_v1",
                "gt_included": False,
                "gt_read_during_build": False,
                "total_tiles": total_t768,
                "boards": boards_t768,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    s4_sub_json = R77_CACHE / "inputs" / "r77_s4_sub384_inputs_only.json"
    s4_sub_json.write_text(
        json.dumps(
            {
                "schema_version": "r77_s4_sub384_inputs_only_v1",
                "gt_included": False,
                "gt_read_during_build": False,
                "side_id": "s4_front",
                "board_id": "s4",
                "family_id": "FICS_UNIQ_S4",
                "tif_path": idx_meta_by_sid["s4_front"]["tif_path"],
                "roi_box": s4_roi_box,
                "tile_size": 384,
                "stride": s4_stride,
                "tile_count": len(s4_sub_tiles),
                "tiles": s4_sub_tiles,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    protocol = {
        "round": "phase1_round77",
        "objective": "Zero-training frozen-checkpoint 6-family DSLR_DEV_6FAM generalization validation (5 fresh boards + s20_front = 583 GT)",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "fresh_sides": list(FRESH_SIDES),
        "full_6fam_sides": ["s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"],
        "inputs": {
            "r77_5board_t768_inputs_only": {"path": str(t768_json), "sha256": file_sha256(t768_json), "total_tiles": total_t768, "gt_included": False},
            "r77_s4_sub384_inputs_only": {"path": str(s4_sub_json), "sha256": file_sha256(s4_sub_json), "tile_count": len(s4_sub_tiles), "gt_included": False},
        },
        "frozen_adapters": {
            "qwen3_s1": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600",
            "qwen3_s2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen3_crop7_v3",
            "qwen2_s1": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600",
            "qwen2_s2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\qwen2_crop7_v2",
            "deepseek_s1": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\ds_sub384_s1",
            "deepseek_s2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_crop7_v2",
        },
    }
    (R77_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"STEP1_R77_OK t768={total_t768} s4_sub384={len(s4_sub_tiles)}")


if __name__ == "__main__":
    main()
