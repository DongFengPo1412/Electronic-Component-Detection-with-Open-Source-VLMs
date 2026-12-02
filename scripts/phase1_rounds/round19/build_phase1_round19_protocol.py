"""Phase 1 Round 19 CPU Data Preparation: Sorted-Box 384-Sample Native Mix."""
from __future__ import annotations

import json
import pathlib
import random
import sys
from typing import Any, Dict, List

SEED = 2026112919
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R17_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts"
for _p in (R28_SCRIPTS, R12_SCRIPTS, R17_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

R18_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\train_schedule_qwen3_r18_mix384_native.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129")


def extract_json_list(target_text: str) -> List[Dict[str, Any]]:
    lines = [ln for ln in target_text.strip().splitlines()]
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    objs = json.loads("\n".join(lines))
    assert isinstance(objs, list) and len(objs) > 0
    return objs


def main() -> None:
    rng = random.Random(SEED)
    r18 = json.loads(R18_SCHED.read_text(encoding="utf-8"))
    all_ms = [ms for st in r18["steps"] for ms in st["micro_steps"]]
    assert len(all_ms) == 384

    reordered_count = 0
    pos_verified = 0
    emp_verified = 0
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "fics_six": [], "fpic_six": [],
        "fics_target": [], "fpic_target": [],
        "fics_empty": [], "fpic_empty": [],
    }

    for ms in all_ms:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        if ms["target_text"].strip() == "[]":
            new_t = "[]"
            emp_verified += 1
        else:
            objs = extract_json_list(ms["target_text"])
            objs_sorted = sorted(
                objs,
                key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
            )
            if objs_sorted != objs:
                reordered_count += 1
            new_t = format_qwen3_native(objs_sorted)
            parsed, status, _ = parse_boxes_from_text(new_t, 768, 768, mode="json")
            assert status == "ok" and len(parsed) == len(objs_sorted)
            keys = [(o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2]) for o in objs_sorted]
            assert keys == sorted(keys)
            pos_verified += 1

        bkey = f"{ms['source']}_{ms['category']}"
        buckets[bkey].append({**ms, "target_text": new_t})

    assert len(buckets["fics_six"]) == 96 and len(buckets["fpic_six"]) == 96
    assert len(buckets["fics_target"]) == 48 and len(buckets["fpic_target"]) == 48
    assert len(buckets["fics_empty"]) == 48 and len(buckets["fpic_empty"]) == 48
    assert pos_verified == 288 and emp_verified == 96

    for k in sorted(buckets.keys()):
        rng.shuffle(buckets[k])

    steps = []
    for k in range(48):
        steps.append({"update_step": 4 * k + 1, "micro_steps": [buckets["fics_six"][2 * k], buckets["fpic_target"][k]]})
        steps.append({"update_step": 4 * k + 2, "micro_steps": [buckets["fpic_six"][2 * k], buckets["fics_empty"][k]]})
        steps.append({"update_step": 4 * k + 3, "micro_steps": [buckets["fics_six"][2 * k + 1], buckets["fpic_empty"][k]]})
        steps.append({"update_step": 4 * k + 4, "micro_steps": [buckets["fpic_six"][2 * k + 1], buckets["fics_target"][k]]})
    assert len(steps) == 192

    sched_p = CACHE_DIR / "train_schedule_qwen3_r19_mix384_sorted.json"
    write_json(sched_p, {"schema": "phase1_round19_qwen3_mix384_sorted_v1", "steps": steps})
    proto = {
        "schema_version": "phase1_round19_frozen_protocol_v1",
        "seed": SEED,
        "single_factor": "Strict (y1,x1,y2,x2) box-order sorting & uniform 384-sample interleaving (192 updates)",
        "reordered_count": reordered_count,
        "positive_verified": pos_verified,
        "empty_verified": emp_verified,
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p)},
    }
    write_json(ART_DIR / "phase1_round19_frozen_protocol.json", proto)
    print(f"R19_PROTOCOL_OK updates=192 samples=384 reordered={reordered_count}")


if __name__ == "__main__":
    main()
