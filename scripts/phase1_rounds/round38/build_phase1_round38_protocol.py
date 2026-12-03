"""Phase 1 Round 38 Protocol Builder: 2x Data Diversity via 180-deg Rotation Augmentation (grad_accum=4, 512 micro-steps)."""
from __future__ import annotations

import collections
import copy
import json
import pathlib
import sys
from typing import Any, Dict, List

from PIL import Image

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R17_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts"
R21_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129\scripts"
for _p in (R12_SCRIPTS, R17_SCRIPTS, R21_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from build_phase1_round21_protocol import verify_sorted_native  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R22_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")
R27_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round38-20261129")
IMG_ROT_DIR = CACHE_DIR / "images_rot180"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round38-20261129")
SCHED_PATH = CACHE_DIR / "train_schedule_qwen3_r38_clean512_rot180_ga4.json"


def _make_rot180_ms(ms: Dict[str, Any], idx: int) -> Dict[str, Any]:
    src_p = pathlib.Path(ms["tile_png_path"])
    assert sha256_file(src_p) == ms["tile_sha256"], f"Tile SHA mismatch on {ms['sample_id']}"
    rot_p = IMG_ROT_DIR / f"{idx:03d}_{ms['sample_id']}_rot180.png"
    with Image.open(src_p) as im:
        rgb = im.convert("RGB")
        assert rgb.width == 768 and rgb.height == 768
        rgb.rotate(180).save(rot_p, format="PNG")
    rot_sha = sha256_file(rot_p)

    if ms["category"] == "empty":
        assert ms["target_text"] == "[]"
        new_tgt = "[]"
    else:
        objs = json.loads(ms["target_text"].replace("```json", "").replace("```", "").strip())
        rot_objs = []
        for o in objs:
            x1, y1, x2, y2 = [int(v) for v in o["bbox_2d"]]
            nx1 = max(0, min(1000, 1000 - x2))
            ny1 = max(0, min(1000, 1000 - y2))
            nx2 = max(0, min(1000, 1000 - x1))
            ny2 = max(0, min(1000, 1000 - y1))
            assert nx1 < nx2 and ny1 < ny2, f"Degenerate rot180 box on {ms['sample_id']}: {[nx1, ny1, nx2, ny2]}"
            rot_objs.append({"bbox_2d": [nx1, ny1, nx2, ny2], "label": o["label"]})
        rot_objs.sort(key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]))
        new_tgt = format_qwen3_native(rot_objs)
        verify_sorted_native(new_tgt, len(rot_objs))

    out = copy.deepcopy(ms)
    out["sample_id"] = f"{ms['sample_id']}_rot180"
    out["tile_png_path"] = str(rot_p)
    out["tile_sha256"] = rot_sha
    out["target_text"] = new_tgt
    out["rotation"] = 180
    return out


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    IMG_ROT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    assert sha256_file(R22_SCHED) == EXPECTED_R22_SHA
    orig_steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]
    assert len(orig_steps) == 128

    rot_steps: List[List[Dict[str, Any]]] = []
    idx = 0
    for st in orig_steps:
        pair_rot = []
        for ms in st["micro_steps"]:
            pair_rot.append(_make_rot180_ms(ms, idx))
            idx += 1
        rot_steps.append(pair_rot)

    steps_r38 = []
    for i in range(128):
        upright_pair = [dict(copy.deepcopy(ms), rotation=0) for ms in orig_steps[i]["micro_steps"]]
        rot_pair = rot_steps[(i + 64) % 128]
        steps_r38.append({"update_step": i + 1, "micro_steps": upright_pair + rot_pair})

    all_ms = [ms for st in steps_r38 for ms in st["micro_steps"]]
    assert len(steps_r38) == 128 and len(all_ms) == 512
    for st in steps_r38:
        srcs = collections.Counter(ms["source"] for ms in st["micro_steps"])
        rots = collections.Counter(ms["rotation"] for ms in st["micro_steps"])
        assert srcs["fics"] == 2 and srcs["fpic"] == 2, f"Source balance broken at step {st['update_step']}: {srcs}"
        assert rots[0] == 2 and rots[180] == 2, f"Rotation balance broken at step {st['update_step']}: {rots}"
    assert all(ms["target_text"] == "[]" for ms in all_ms if ms["category"] == "empty")

    cat_counts = dict(collections.Counter(ms["category"] for ms in all_ms))
    assert cat_counts == {"six": 256, "target": 128, "empty": 128}
    empty_cnt = cat_counts["empty"]
    pos_cnt = cat_counts["six"] + cat_counts["target"]

    frozen_receipts = {}
    for name, rp in (("r22", R22_RECEIPT), ("r27", R27_RECEIPT)):
        rec = json.loads(rp.read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        w_p = pathlib.Path(ckpt["weights_file"])
        assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"]
        frozen_receipts[name] = {
            "receipt_path": str(rp),
            "receipt_sha256": sha256_file(rp),
            "dir": ckpt["dir"],
            "weights_file": str(w_p),
            "weights_sha256": ckpt["weights_sha256"],
        }

    write_json(SCHED_PATH, {"schema_version": "r38_clean512_rot180_ga4_v1", "steps": steps_r38})
    proto_obj = {
        "schema_version": "phase1_round38_frozen_protocol_v1",
        "schedule": {
            "path": str(SCHED_PATH),
            "sha256": sha256_file(SCHED_PATH),
            "updates": 128,
            "micro_steps": 512,
            "grad_accum": 4,
            "category_counts": cat_counts,
        },
        "arms": {
            "armA_r38_ga4_rot180_ew10": {"empty_loss_weight": 1.0},
            "armB_r38_ga4_rot180_ew15": {"empty_loss_weight": 1.5},
        },
        "frozen_control_receipts": frozen_receipts,
        "fastcons_params": {"nms_same_iou": 0.45, "nms_cross_iou": 0.65, "cons_cluster_iou": 0.40},
    }
    write_json(ART_DIR / "phase1_round38_frozen_protocol.json", proto_obj)
    print(f"R38_PROTOCOL_OK updates=128 micro_steps=512 empty={empty_cnt} pos={pos_cnt}")


if __name__ == "__main__":
    main()
