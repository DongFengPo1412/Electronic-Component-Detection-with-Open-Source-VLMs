"""Round 99 Step 2a: Verify Qwen2 adapters (R76 S1 T768, R93 S1 Sub-448, R96 S2 Crop7-v7),
slice FPIC12 (12 windows -> 48 sub-tiles) and Rob90 (90 cases -> 360 sub-tiles) into 448x448 sub-tiles,
and freeze R99 protocol.json (zero GT read).
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; base transformers 4.46.x only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
for p in (R68_SCRIPTS,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402

R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R93_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\adapters\qwen2_r93_s1_sub448")
R93_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw\r93_q2_s1_sub448_train_meta.json")
R96_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\adapters\qwen2_r96_crop7v7")
R96_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\raw\r96_q2_crop7v7_train_meta.json")

R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")
R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")

R99_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round99-20261213")
R99_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round99-20261213")

QUADS = (
    ("q00", 0, 0, 0.0, 0.0, 384.0, 384.0),
    ("q01", 320, 0, 384.0, 0.0, 768.0, 384.0),
    ("q10", 0, 320, 0.0, 384.0, 384.0, 768.0),
    ("q11", 320, 320, 384.0, 384.0, 768.0, 768.0),
)


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("inputs/fpic12_sub448", "inputs/rob90_sub448", "inputs/s2_rot4_crops", "raw"):
        (R99_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R99_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    ad_hashes = {}
    for ad_dir, meta_p, tag in (
        (R76_S1_ADAPTER, R76_S1_META, "r76_s1_t768"),
        (R93_S1_ADAPTER, R93_S1_META, "r93_s1_sub448"),
        (R96_S2_ADAPTER, R96_S2_META, "r96_s2_v7"),
    ):
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        assert file_sha256(ad_dir / "adapter_model.safetensors") == m["lora_sha256"], f"LoRA SHA mismatch: {tag}"
        assert file_sha256(ad_dir / "visual_merger_bf16.safetensors") == m["merger_sha256"], f"Merger SHA mismatch: {tag}"
        ad_hashes[tag] = {"lora_sha256": m["lora_sha256"], "merger_sha256": m["merger_sha256"]}

    # 1. FPIC12 (12 t768 + 48 sub448)
    fpic_doc = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))
    assert fpic_doc.get("gt_included") is False and len(fpic_doc["windows"]) == 12
    fpic_t768: List[Dict[str, Any]] = []
    fpic_sub: List[Dict[str, Any]] = []
    for w in fpic_doc["windows"]:
        assert w["family"] not in FORBIDDEN_SEALED_BOARDS
        ip = Path(w["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == w["image_sha256"]
        fpic_t768.append({
            "case_id": w["case_id"], "window_id": w["window_id"], "family": w["family"], "subset": w["subset"],
            "image_path": str(ip), "image_sha256": w["image_sha256"],
        })
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (768, 768)
            for qtag, dx, dy, ox1, oy1, ox2, oy2 in QUADS:
                sp = R99_CACHE / "inputs" / "fpic12_sub448" / f"{w['window_id']}_{qtag}.png"
                if not sp.is_file():
                    rgb.crop((dx, dy, dx + 448, dy + 448)).save(sp, format="PNG")
                fpic_sub.append({
                    "sub_id": f"{w['window_id']}_{qtag}", "case_id": w["case_id"], "window_id": w["window_id"],
                    "family": w["family"], "subset": w["subset"], "quad": qtag,
                    "dx": dx, "dy": dy, "own_box": [ox1, oy1, ox2, oy2],
                    "image_path": str(sp), "image_sha256": file_sha256(sp),
                })

    # 2. Rob90 (90 t768 + 360 sub448)
    rob_doc = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))
    assert rob_doc.get("gt_included") is False and len(rob_doc["cases"]) == 90
    rob_t768: List[Dict[str, Any]] = []
    rob_sub: List[Dict[str, Any]] = []
    for c in rob_doc["cases"]:
        assert_not_sealed_board(c["board_id"])
        ip = Path(c["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == c["image_sha256"]
        rob_t768.append({
            "case_id": c["case_id"], "condition": c["condition"], "board_id": c["board_id"],
            "image_path": str(ip), "image_sha256": c["image_sha256"],
        })
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (768, 768)
            for qtag, dx, dy, ox1, oy1, ox2, oy2 in QUADS:
                sp = R99_CACHE / "inputs" / "rob90_sub448" / f"{c['case_id']}_{qtag}.png"
                if not sp.is_file():
                    rgb.crop((dx, dy, dx + 448, dy + 448)).save(sp, format="PNG")
                rob_sub.append({
                    "sub_id": f"{c['case_id']}_{qtag}", "case_id": c["case_id"], "condition": c["condition"],
                    "board_id": c["board_id"], "quad": qtag,
                    "dx": dx, "dy": dy, "own_box": [ox1, oy1, ox2, oy2],
                    "image_path": str(sp), "image_sha256": file_sha256(sp),
                })

    fpic_in_p = R99_CACHE / "inputs" / "r99_fpic12_q2_inputs_only.json"
    rob_in_p = R99_CACHE / "inputs" / "r99_rob90_q2_inputs_only.json"
    fpic_in_p.write_text(json.dumps({"schema_version": "r99_fpic12_q2_v1", "gt_included": False, "t768_cases": fpic_t768, "subtiles": fpic_sub}, indent=2), encoding="utf-8")
    rob_in_p.write_text(json.dumps({"schema_version": "r99_rob90_q2_v1", "gt_included": False, "t768_cases": rob_t768, "subtiles": rob_sub}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r99_protocol_v1",
        "round": "phase1_round99",
        "status": "PRE_REGISTERED",
        "goal": (
            "Evaluate upgraded Qwen2-VL-2B R96 Multi-Scale Union Pipeline (R76 T768 + R93 Sub-448 -> R96 Crop7-v7 Rot4) "
            "symmetrically on zero-shot cross-domain FPIC12 (189 GT) and Rob90 mobile-degradation stress (5x176 GT)."
        ),
        "adapters": ad_hashes,
        "inputs": {
            "fpic12": {"path": str(fpic_in_p), "sha256": file_sha256(fpic_in_p), "t768": len(fpic_t768), "subtiles": len(fpic_sub)},
            "rob90": {"path": str(rob_in_p), "sha256": file_sha256(rob_in_p), "t768": len(rob_t768), "subtiles": len(rob_sub)},
        },
        "hypotheses": {
            "H1_fpic12": "qwen2_r99_fpic12_union_v7_rot4 and sub448_v7_rot4 substantially outperform R82 Qwen2 0.0279.",
            "H2_rob90": "qwen2_r99_rob90_union_v7_rot4 outperforms t768_v7_rot4 across >=4/5 degradation conditions.",
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R99_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R99_Q2_STRESS_OK fpic12_t768={len(fpic_t768)} fpic12_sub={len(fpic_sub)} rob90_t768={len(rob_t768)} rob90_sub={len(rob_sub)}")


if __name__ == "__main__":
    main()
