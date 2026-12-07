"""Phase 1 Round 56 Protocol & Tiny (<42px) Macro-Zoom Box List Builder (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R54_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round54-20261129\phase1_round54_frozen_protocol.json")
R55_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round55-20261129\phase1_round55_frozen_protocol.json")
R55_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round56-20261129")

TINY_MAX_SIDE = 42.0
AGREE_IOU = 0.30
P2_SHIFT_IOU = 0.78


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _fuse_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    r54_proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    r55_proto = json.loads(R55_PROTO.read_text(encoding="utf-8"))

    verifiers: Dict[str, Dict[str, str]] = {}
    for k, info in r54_proto["r49_verifiers"].items():
        assert sha256_file(pathlib.Path(info["weights_file"])) == info["weights_sha256"]
        verifiers[k] = info
    for k, info in r54_proto["r52_verifiers"].items():
        assert sha256_file(pathlib.Path(info["weights_file"])) == info["weights_sha256"]
        verifiers[k] = info
    for arm in ("armA_r55_ver3_vis_s56", "armB_r55_ver3_vis_s57"):
        rp = R55_RAW / f"stage1_qwen3_r55_{arm}_train_receipt.json"
        ckpt = json.loads(rp.read_text(encoding="utf-8"))["saved_checkpoints"]["step_550"]
        assert sha256_file(pathlib.Path(ckpt["weights_file"])) == ckpt["weights_sha256"]
        verifiers[arm] = {"dir": ckpt["dir"], "weights_file": ckpt["weights_file"], "weights_sha256": ckpt["weights_sha256"]}

    cached_files = dict(r55_proto["cached_files"])
    r55_ver_p = R55_RAW / "stage1_qwen3_r55_ver3_tta4.json"
    assert r55_ver_p.exists()
    cached_files["r55_ver3_tta4"] = {"path": str(r55_ver_p), "sha256": sha256_file(r55_ver_p)}
    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Collect unique tiny (<42px) P2-final refined boxes across union10 (R50 + R54)
    u8 = json.loads(pathlib.Path(cached_files["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(cached_files["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    r50_u8_p1a = json.loads(pathlib.Path(cached_files["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p1b = json.loads(pathlib.Path(cached_files["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2a = json.loads(pathlib.Path(cached_files["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2b = json.loads(pathlib.Path(cached_files["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1a = json.loads(pathlib.Path(cached_files["r53_armA_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1b = json.loads(pathlib.Path(cached_files["r53_armB_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2a = json.loads(pathlib.Path(cached_files["r53_armA_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2b = json.loads(pathlib.Path(cached_files["r53_armB_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    r54_p1a = json.loads(pathlib.Path(cached_files["r54_armA_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p1b = json.loads(pathlib.Path(cached_files["r54_armB_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2a = json.loads(pathlib.Path(cached_files["r54_armA_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2b = json.loads(pathlib.Path(cached_files["r54_armB_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    tiny_map: Dict[str, Dict[str, Any]] = {}
    suite_cnt: Counter = Counter()

    def _maybe_add(sname: str, cid: str, bb: Optional[List[float]]) -> None:
        if bb is None:
            return
        if max(bb[2] - bb[0], bb[3] - bb[1]) < TINY_MAX_SIDE:
            rk = _box_key(sname, cid, bb)
            if rk not in tiny_map:
                tiny_map[rk] = {"key": rk, "suite": sname, "case_id": cid, "bbox_xyxy": bb}
                suite_cnt[sname] += 1

    seen_cand = set()
    for src, lst in (("u8", u8), ("z", zn)):
        for c in lst:
            k = c["key"]
            if k in seen_cand:
                continue
            seen_cand.add(k)
            sname, cid = c["suite"], c["case_id"]
            if src == "u8":
                r50_1 = _fuse_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
                r50_2 = None
                if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < P2_SHIFT_IOU:
                    r1k = _box_key(sname, cid, r50_1)
                    r50_2 = _fuse_pair(r50_u8_p2a[r1k]["refined_bbox_xyxy"], r50_u8_p2b[r1k]["refined_bbox_xyxy"], AGREE_IOU)
            else:
                r50_1 = _fuse_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
                r50_2 = None
                if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < P2_SHIFT_IOU:
                    r1k = _box_key(sname, cid, r50_1)
                    r50_2 = _fuse_pair(r50_z_p2a[r1k]["refined_bbox_xyxy"], r50_z_p2b[r1k]["refined_bbox_xyxy"], AGREE_IOU)
            _maybe_add(sname, cid, r50_2 if r50_2 is not None else r50_1)

            r54_1 = _fuse_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
            r54_2 = None
            if r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < P2_SHIFT_IOU:
                r1k = _box_key(sname, cid, r54_1)
                r54_2 = _fuse_pair(r54_p2a[r1k]["refined_bbox_xyxy"], r54_p2b[r1k]["refined_bbox_xyxy"], AGREE_IOU)
            _maybe_add(sname, cid, r54_2 if r54_2 is not None else r54_1)

    tiny_list = [tiny_map[k] for k in sorted(tiny_map.keys())]
    tiny_p = CACHE_DIR / "r56_tiny42_boxes.json"
    write_json(tiny_p, {"total": len(tiny_list), "suite_counts": dict(suite_cnt), "boxes": tiny_list})

    proto = {
        "schema_version": "phase1_round56_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "macro_crop_params": {"out_size": 256, "context_scale": 1.8, "min_crop_side": 56.0, "tiny_max_side": TINY_MAX_SIDE},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "wbf_iou": 0.55, "ref_agree_iou": AGREE_IOU, "p2_shift_iou": P2_SHIFT_IOU},
        "tiny_boxes_file": str(tiny_p),
        "tiny_boxes_sha256": sha256_file(tiny_p),
        "verifiers": verifiers,
        "cached_files": cached_files,
        "template_files": r55_proto["template_files"],
    }
    write_json(ART_DIR / "phase1_round56_frozen_protocol.json", proto)
    print(f"R56_PROTOCOL_OK tiny42_boxes={len(tiny_list)} suite_counts={dict(suite_cnt)}", flush=True)


if __name__ == "__main__":
    main()
