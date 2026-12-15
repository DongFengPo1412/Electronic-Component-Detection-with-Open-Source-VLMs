"""Prepare Round 85 inputs & frozen protocol (no GT read):
1. Render 3 extra orientations (rot90, rot180, rot270) at 448px ctx=1.8 (matching R81 orig geometry)
   for all 550 frozen Qwen2 6-board proposals -> 1,650 views (2,200 total with frozen R81 orig).
2. Verify SHAs of frozen R81 orig calls, R84 locked calls (v4_rot4 & v5_rot4), and R78 NL queries.
3. Freeze artifacts/protocol.json.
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

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from prepare_r84_corpora import SIDE_TIF_MAP, render_redbox_crop_v5  # noqa: E402

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R81_Q2_550 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R81_Q2_ORIG_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_550_crop7v4_conf_calls.jsonl")
R84_LOCK = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round84-20261213\pre_gt_lock.json")

R85_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213")
R85_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round85-20261213")


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "inputs/q2_rot3", "raw"):
        (R85_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R85_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    q2_doc = json.loads(R81_Q2_550.read_text(encoding="utf-8"))
    assert q2_doc.get("gt_included") is False
    props = q2_doc["proposals"]
    assert len(props) == 550

    orig_rows = [json.loads(ln) for ln in R81_Q2_ORIG_CALLS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(orig_rows) == 550
    orig_ids = {r["crop_id"] for r in orig_rows}
    assert all(p["crop_id"] in orig_ids for p in props)
    assert all("probs_7" in r for r in orig_rows)

    by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        assert_not_sealed_board(p["board_id"])
        by_side[p["side_id"]].append(p)

    rot3_views: List[Dict[str, Any]] = []
    for sid in ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"):
        tif_p = SIDE_TIF_MAP[sid]
        assert_not_sealed_path(tif_p)
        out_dir = R85_CACHE / "inputs" / "q2_rot3" / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for p in by_side[sid]:
                cid = p["crop_id"]
                for view_tag in ("rot90", "rot180", "rot270"):
                    out_p = out_dir / f"{cid}__{view_tag}.png"
                    if not out_p.is_file():
                        render_redbox_crop_v5(
                            board_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=view_tag, box_expand=0.0, box_width=3
                        ).save(out_p, format="PNG")
                    rot3_views.append(
                        {
                            "view_id": f"{cid}__{view_tag}",
                            "crop_id": cid,
                            "view": view_tag,
                            "side_id": sid,
                            "board_id": p["board_id"],
                            "orig_label": p["orig_label"],
                            "bbox": p["bbox"],
                            "image_path": str(out_p),
                            "image_sha256": file_sha256(out_p),
                        }
                    )

    assert len(rot3_views) == 1650
    rot3_in_p = R85_CACHE / "inputs" / "r85_q2_550_rot3_inputs_only.json"
    rot3_in_p.write_text(
        json.dumps({"schema_version": "r85_q2_rot3_v1", "gt_included": False, "proposals_count": 550, "views_count": 1650, "views": rot3_views}, indent=2),
        encoding="utf-8",
    )

    r84_lock = json.loads(R84_LOCK.read_text(encoding="utf-8"))
    for k in ("r84_v4_rot4_calls.jsonl", "r84_v5_rot4_calls.jsonl"):
        info = r84_lock["artifacts"][k]
        assert file_sha256(Path(info["path"])) == info["sha256"]

    r78_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert r78_doc.get("gt_included") is False and len(r78_doc["queries"]) == 60

    protocol = {
        "schema_version": "r85_protocol_v1",
        "round": "phase1_round85",
        "title": "Symmetric Qwen2 4-View Rotation-TTA, Pure-Qwen3 Dual-Scale (v4+v5) Fusion, Upgraded 60-Query NL Benchmark & Master Ledger (R68-R85)",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_prepare": False,
        "frozen_inputs": {
            "q2_550_proposals": {"path": str(R81_Q2_550), "sha256": file_sha256(R81_Q2_550)},
            "q2_550_orig_calls": {"path": str(R81_Q2_ORIG_CALLS), "sha256": file_sha256(R81_Q2_ORIG_CALLS)},
            "q2_1650_rot3_views": {"path": str(rot3_in_p), "sha256": file_sha256(rot3_in_p)},
            "r84_v4_rot4_calls": r84_lock["artifacts"]["r84_v4_rot4_calls.jsonl"],
            "r84_v5_rot4_calls": r84_lock["artifacts"]["r84_v5_rot4_calls.jsonl"],
            "r78_nl_60_queries": {"path": str(R78_NL_IN), "sha256": file_sha256(R78_NL_IN)},
        },
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R85_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R85_OK q2_rot3_views=1650 wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
