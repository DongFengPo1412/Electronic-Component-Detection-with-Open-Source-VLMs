"""Round 95 Step 1: Slice s1_front (104) and s30_front (117) parent T768 tiles into
884 matched-scale 448x448 sub-tiles (s1=416, s30=468), verify R93/R81/R91 adapter SHAs,
and freeze R95 protocol.json (zero GT read).
CRITICAL ENV ISOLATION: NEVER add Qwen3 dependency-overlay to sys.path.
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
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402

R77_5BOARD_T768 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_5board_t768_inputs_only.json")
R93_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\adapters\qwen2_r93_s1_sub448")
R93_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw\r93_q2_s1_sub448_train_meta.json")
R81_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R91_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\adapters\qwen2_r91_crop7v6")
R91_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_crop7v6_train_meta.json")

R95_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213")
R95_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213")
TARGET_SIDES = ("s1_front", "s30_front")
QUADS = (
    ("q00", 0, 0, 0.0, 0.0, 384.0, 384.0),
    ("q01", 320, 0, 384.0, 0.0, 768.0, 384.0),
    ("q10", 0, 320, 0.0, 384.0, 384.0, 768.0),
    ("q11", 320, 320, 384.0, 384.0, 768.0, 768.0),
)


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "inputs/q2_2boards_sub448", "raw"):
        (R95_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R95_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    adapter_hashes = {}
    for ad_dir, meta_p, tag in (
        (R93_S1_ADAPTER, R93_S1_META, "r93_s1_sub448"),
        (R81_S2_ADAPTER, R81_S2_META, "r81_v4"),
        (R91_S2_ADAPTER, R91_S2_META, "r91_v6"),
    ):
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        assert file_sha256(ad_dir / "adapter_model.safetensors") == m["lora_sha256"], f"LoRA SHA mismatch: {tag}"
        assert file_sha256(ad_dir / "visual_merger_bf16.safetensors") == m["merger_sha256"], f"Merger SHA mismatch: {tag}"
        adapter_hashes[tag] = {"lora_sha256": m["lora_sha256"], "merger_sha256": m["merger_sha256"]}

    doc = json.loads(R77_5BOARD_T768.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    boards_by_side = {b["side_id"]: b for b in doc["boards"]}

    subtiles: List[Dict[str, Any]] = []
    counts_by_side: Dict[str, int] = defaultdict(int)
    for sid in TARGET_SIDES:
        b = boards_by_side[sid]
        out_dir = R95_CACHE / "inputs" / "q2_2boards_sub448" / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        sub_idx = 0  # reset 0..N-1 per side_id!
        for t in b["tiles"]:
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
                for qtag, dx, dy, lx1, ly1, lx2, ly2 in QUADS:
                    sub_p = out_dir / f"{sid}_t{p_tidx:03d}_{qtag}.png"
                    if not sub_p.is_file():
                        rgb.crop((dx, dy, dx + 448, dy + 448)).save(sub_p, format="PNG")
                    sub_spec = {
                        "tile_index": sub_idx,
                        "row": int(ts["row"]) * 2 + (1 if dy > 0 else 0),
                        "col": int(ts["col"]) * 2 + (1 if dx > 0 else 0),
                        "roi_x1": px1 + dx, "roi_y1": py1 + dy,
                        "roi_x2": px1 + dx + 448, "roi_y2": py1 + dy + 448,
                        "valid_w": 448, "valid_h": 448, "tile_size": 448,
                        "own_gx1": max(ogx1, px1 + lx1), "own_gy1": max(ogy1, py1 + ly1),
                        "own_gx2": min(ogx2, px1 + lx2), "own_gy2": min(ogy2, py1 + ly2),
                        "is_last_col": bool(ts["is_last_col"] and dx > 0),
                        "is_last_row": bool(ts["is_last_row"] and dy > 0),
                    }
                    subtiles.append({
                        "sub_id": f"{sid}_t{p_tidx:03d}_{qtag}",
                        "parent_tile_index": p_tidx,
                        "quad": qtag,
                        "side_id": sid,
                        "board_id": t["board_id"],
                        "tile_index": sub_idx,
                        "tile_spec": sub_spec,
                        "image_path": str(sub_p),
                        "image_sha256": file_sha256(sub_p),
                    })
                    sub_idx += 1
                    counts_by_side[sid] += 1

    assert len(subtiles) == 884
    assert counts_by_side["s1_front"] == 416 and counts_by_side["s30_front"] == 468

    out_in = R95_CACHE / "inputs" / "r95_q2_2boards_sub448_inputs_only.json"
    out_in.write_text(
        json.dumps({"schema_version": "r95_q2_2boards_sub448_v1", "gt_included": False, "subtile_count": 884, "counts_by_side": dict(counts_by_side), "subtiles": subtiles}, indent=2),
        encoding="utf-8",
    )

    protocol = {
        "schema_version": "r95_protocol_v1",
        "round": "phase1_round95",
        "status": "PRE_REGISTERED",
        "goal": (
            "Complete R93/R94 Qwen2-VL-2B Sub-448 Stage-1 (qwen2_r93_s1_sub448) + frozen R81 v4 & R91 v6 Rot4 Stage-2 "
            "+ Multi-Scale Union (T768+Sub448) across remaining s1_front & s30_front (884 sub-tiles) and merge all 6 physical "
            "families (DSLR_DEV_6FAM, 583 GT; 5-fresh 472 GT) for official Table C upgrade, 10k bootstrap, ECE/AP, and threshold sweep."
        ),
        "adapters": adapter_hashes,
        "inputs_path": str(out_in),
        "inputs_sha256": file_sha256(out_in),
        "counts_by_side": dict(counts_by_side),
        "hypotheses": {
            "H1_full_6fam_upgrade": (
                "Across full DSLR_DEV_6FAM (583 GT) and 5-fresh (472 GT), qwen2_r95_union_v4_rot4 and qwen2_r95_union_v6_rot4 "
                "beat R85 T768+v4 Rot4 (0.4117) and R91 T768+v6 Rot4 (0.4082) on >= 5/6 families, achieve Micro-F1 >= 0.50, "
                "and materially raise Stage-1 Geometry Recall & Oracle F1 ceiling."
            ),
            "H2_calibration_and_threshold_sweep": (
                "Dual-scoring Union+v4 vs Union+v6 across conf thresholds (0.0, 0.50, 0.70), 10-bin ECE, COCO AP, and weak classes "
                "quantifies v6 calibration/precision advantage vs v4 recall and establishes official Table C standings."
            ),
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R95_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R95_Q2_2BOARDS_OK subtiles=884 s1={counts_by_side['s1_front']} s30={counts_by_side['s30_front']}")


if __name__ == "__main__":
    main()
