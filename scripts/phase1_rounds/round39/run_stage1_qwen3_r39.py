"""Phase 1 Round 39: Exact Unmerged PeftModel Evaluation (ng24 + fastcons85)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
R36_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round36-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS, R36_SCRIPTS, R37_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r36 import _iou, _valid_box, run_single_vlm_pass  # noqa: E402
from run_stage1_qwen3_r37 import _make_row, fuse_distinct_views  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R39_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round39-20261129\phase1_round39_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129")
RAW_DIR = CACHE_DIR / "raw"


def dedup_same_label(boxes: List[Dict[str, Any]], iou_thr: float = 0.85) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for b in boxes:
        bb = [float(v) for v in b["bbox_xyxy"]]
        dup = False
        for k in kept:
            if k["label"] == b["label"] and _iou(k["bbox_xyxy"], bb) >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append({"label": b["label"], "bbox_xyxy": bb})
    return kept


def run_unmerged_bundle(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    bundle: str,
    suite_name: str,
    eos_set: set,
    gen_cfg: GenerationConfig,
    fparams: Dict[str, Any],
) -> None:
    ng24_name = f"{bundle}_ng24"
    fast_name = f"{bundle}_fastcons85"
    ng_f = (RAW_DIR / f"stage1_qwen3_r39_{ng24_name}_{suite_name}.jsonl").open("w", encoding="utf-8")
    fc_f = (RAW_DIR / f"stage1_qwen3_r39_{fast_name}_{suite_name}.jsonl").open("w", encoding="utf-8")

    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])
    max_tok = int(gen_cfg.max_new_tokens)

    torch.cuda.reset_peak_memory_stats(0)
    try:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")

            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_single_vlm_pass(
                model, processor, rgb, c["prompt"], eos_set, gen_cfg
            )
            g0_in = [b for b in g0_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
            unauth0 = [] if c["task"] == "six_class" else [b for b in g0_boxes if b["label"] != c["task"]]

            ng_row = _make_row(ng24_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, g0_in, unauth0, g0_toks, g0_trunc, g0_wall)
            ng_f.write(json.dumps(ng_row, ensure_ascii=False, allow_nan=False) + "\n")
            ng_f.flush()

            if c["task"] == "six_class":
                fast_final = dedup_same_label(g0_in, dedup_iou)
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            elif len(g0_in) == 0:
                fast_final = []
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            else:
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_single_vlm_pass(
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gen_cfg
                )
                g1_in = [b for b in g1_boxes if b["label"] == c["task"]]
                unauth_fast = unauth0 + [b for b in g1_boxes if b["label"] != c["task"]]
                views = [
                    {"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]}
                    for b in g0_in if _valid_box([float(v) for v in b["bbox_xyxy"]])
                ]
                for b in g1_in:
                    x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
                    bb = [max(0.0, min(768.0, 768.0 - x2)), max(0.0, min(768.0, 768.0 - y2)),
                          max(0.0, min(768.0, 768.0 - x1)), max(0.0, min(768.0, 768.0 - y1))]
                    if _valid_box(bb):
                        views.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})
                fast_final = fuse_distinct_views(views, cons_iou, min_votes=min_votes, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                fast_toks, fast_trunc, fast_wall = g0_toks + g1_toks, g0_trunc or g1_trunc, g0_wall + g1_wall

            fc_row = _make_row(fast_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            fc_f.write(json.dumps(fc_row, ensure_ascii=False, allow_nan=False) + "\n")
            fc_f.flush()
            print(f"QWEN3_R39_{bundle}_{suite_name} {c['case_id']} g0={len(g0_in)} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)
    finally:
        ng_f.close()
        fc_f.close()


def do_infer(bundle: str) -> None:
    proto = json.loads(R39_PROTO.read_text(encoding="utf-8"))
    assert bundle in proto["frozen_checkpoints"], f"Unknown bundle: {bundle}"
    ckpt = proto["frozen_checkpoints"][bundle]
    fparams = proto["fastcons85_params"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    # CRITICAL: DO NOT call merge_and_unload() in bfloat16 (causes 82.9% deltaW truncation!)
    assert isinstance(model, PeftModel), "Expected unmerged PeftModel!"
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(fparams["max_new_tokens"]),
        do_sample=False,
        repetition_penalty=1.0,
        no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
        eos_token_id=e,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    run_unmerged_bundle(model, processor, fics_cases, bundle, "fics_dev6", eos_set, gen_cfg, fparams)
    run_unmerged_bundle(model, processor, nat6_cases, bundle, "nat6", eos_set, gen_cfg, fparams)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer",))
    ap.add_argument("arg")
    args = ap.parse_args()
    do_infer(args.arg)


if __name__ == "__main__":
    main()
