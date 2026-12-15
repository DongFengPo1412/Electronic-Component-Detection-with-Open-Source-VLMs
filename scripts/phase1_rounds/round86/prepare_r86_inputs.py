"""Prepare Round 86 unified stress-test inputs (no GT read):
1. Verify frozen R79 90-image robustness inputs, R82 FPIC12 12-window inputs, and R78 60-query NL inputs + nl_inst calls.
2. Normalize R78 nl_inst Stage-1 boxes (174 boxes across 60 queries) and render 4-view (orig, rot90, rot180, rot270)
   448x448 ctx=1.8 crops -> inputs/r86_nl60_rot4_inputs_only.json.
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
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import TileSpec  # noqa: E402
from lock_and_score_r78 import norm_boxes_to_tile_px  # noqa: E402
from prepare_r84_corpora import render_redbox_crop_v5  # noqa: E402

R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R78_NL_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\raw\r78_qwen3_nl_inst_calls.jsonl")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R86_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213")
R86_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round86-20261213")


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "inputs", "stage2_crops/rob90_rot4", "stage2_crops/fpic12_rot4", "stage2_crops/nl60_rot4", "raw"):
        (R86_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R86_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    r79_doc = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))
    assert r79_doc.get("gt_included") is False and len(r79_doc["cases"]) == 90
    for c in r79_doc["cases"]:
        assert_not_sealed_board(c["board_id"])
        ip = Path(c["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == c["image_sha256"]

    r82_doc = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))
    assert r82_doc.get("gt_included") is False and len(r82_doc["windows"]) == 12
    for w in r82_doc["windows"]:
        assert w["family"] not in FORBIDDEN_SEALED_BOARDS
        ip = Path(w["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == w["image_sha256"]

    r78_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert r78_doc.get("gt_included") is False and len(r78_doc["queries"]) == 60
    r78_calls = [json.loads(ln) for ln in R78_NL_CALLS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(r78_calls) == 60
    by_qid = {c["query_id"]: c for c in r78_calls}

    nl_props: List[Dict[str, Any]] = []
    nl_views: List[Dict[str, Any]] = []
    out_dir = R86_CACHE / "stage2_crops" / "nl60_rot4"
    for q in r78_doc["queries"]:
        qid = q["query_id"]
        assert_not_sealed_board(q["board_id"])
        ip = Path(q["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == q["image_sha256"]
        tspec = TileSpec(**q["tile_spec"])
        px_boxes = norm_boxes_to_tile_px(by_qid[qid]["parsed"]["items"], tspec)
        if not px_boxes:
            continue
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            for idx, b in enumerate(px_boxes):
                cid = f"nl60_{qid}_p{idx:03d}"
                nl_props.append(
                    {
                        "crop_id": cid,
                        "query_id": qid,
                        "tile_key": q["tile_key"],
                        "board_id": q["board_id"],
                        "orig_label": b["label"],
                        "bbox": b["bbox"],
                        "score": b.get("score", 1.0),
                    }
                )
                for view_tag in ("orig", "rot90", "rot180", "rot270"):
                    cp = out_dir / f"{cid}__{view_tag}.png"
                    if not cp.is_file():
                        render_redbox_crop_v5(
                            rgb, b["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=view_tag, box_expand=0.0, box_width=3
                        ).save(cp, format="PNG")
                    nl_views.append(
                        {
                            "view_id": f"{cid}__{view_tag}",
                            "crop_id": cid,
                            "view": view_tag,
                            "query_id": qid,
                            "board_id": q["board_id"],
                            "orig_label": b["label"],
                            "bbox": b["bbox"],
                            "image_path": str(cp),
                            "image_sha256": file_sha256(cp),
                        }
                    )

    nl_in_p = R86_CACHE / "inputs" / "r86_nl60_rot4_inputs_only.json"
    nl_in_p.write_text(
        json.dumps(
            {"schema_version": "r86_nl60_rot4_v1", "gt_included": False, "proposals_count": len(nl_props), "views_count": len(nl_views), "proposals": nl_props, "views": nl_views},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    protocol = {
        "schema_version": "r86_protocol_v1",
        "round": "phase1_round86",
        "title": "Unified Final-Candidate Stress Verification (NF4-LLM+BF16-Vis S1-b4 + Crop7-v4 Rot4-TTA) Across Mobile Robustness, Cross-Domain FPIC12, and Direct 2-Stage NL",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_prepare": False,
        "frozen_inputs": {
            "rob90_inputs": {"path": str(R79_ROB_IN), "sha256": file_sha256(R79_ROB_IN)},
            "fpic12_inputs": {"path": str(R82_FPIC_IN), "sha256": file_sha256(R82_FPIC_IN)},
            "nl60_queries": {"path": str(R78_NL_IN), "sha256": file_sha256(R78_NL_IN)},
            "nl60_r78_s1_calls": {"path": str(R78_NL_CALLS), "sha256": file_sha256(R78_NL_CALLS)},
            "nl60_rot4_inputs": {"path": str(nl_in_p), "sha256": file_sha256(nl_in_p), "proposals": len(nl_props), "views": len(nl_views)},
        },
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R86_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R86_OK nl60_props={len(nl_props)} nl60_views={len(nl_views)} wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
