"""Phase 1 Round 37: Pure-VLM 0+180 Dual-Scan (rot180_wbf) & 6-View Consensus (mv6_cons2)."""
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
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS, R36_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file, sha256_text  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r36 import _iou, _valid_box, run_single_vlm_pass  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R37_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round37-20261129\phase1_round37_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129")
RAW_DIR = CACHE_DIR / "raw"


def fuse_distinct_views(
    view_boxes: List[Dict[str, Any]],
    cluster_iou: float,
    min_votes: int,
    prefer_tiles: bool,
    nms_same_iou: float = 0.45,
    nms_cross_iou: float = 0.65,
) -> List[Dict[str, Any]]:
    clustered: List[Dict[str, Any]] = []
    used = [False] * len(view_boxes)
    for i in range(len(view_boxes)):
        if used[i]:
            continue
        used[i] = True
        cluster = [view_boxes[i]]
        for j in range(i + 1, len(view_boxes)):
            if used[j] or view_boxes[j]["label"] != view_boxes[i]["label"]:
                continue
            if _iou(view_boxes[i]["bbox_xyxy"], view_boxes[j]["bbox_xyxy"]) >= cluster_iou:
                used[j] = True
                cluster.append(view_boxes[j])
        distinct_votes = len({c["view_id"] for c in cluster})
        if distinct_votes < min_votes:
            continue
        tile_members = [c for c in cluster if c["is_tile"] == 1]
        has_tile = 1 if tile_members else 0
        src = tile_members if (prefer_tiles and tile_members) else cluster
        n = float(len(src))
        avg_bb = [round(sum(c["bbox_xyxy"][k] for c in src) / n, 2) for k in range(4)]
        clustered.append({
            "label": view_boxes[i]["label"],
            "bbox_xyxy": avg_bb,
            "votes": distinct_votes,
            "has_tile": has_tile,
        })

    clustered.sort(
        key=lambda c: (
            -c["votes"],
            -c["has_tile"],
            (c["bbox_xyxy"][2] - c["bbox_xyxy"][0]) * (c["bbox_xyxy"][3] - c["bbox_xyxy"][1]),
        )
    )
    kept: List[Dict[str, Any]] = []
    for c in clustered:
        suppress = False
        for k in kept:
            v = _iou(c["bbox_xyxy"], k["bbox_xyxy"])
            if (c["label"] == k["label"] and v >= nms_same_iou) or (v >= nms_cross_iou):
                suppress = True
                break
        if not suppress:
            kept.append({"label": c["label"], "bbox_xyxy": c["bbox_xyxy"]})
    return kept


def _make_row(
    target: str,
    suite_name: str,
    c: Dict[str, Any],
    max_tok: int,
    g_vis: int,
    g_raw: str,
    g_eos: bool,
    g_pstat: str,
    g_degen: bool,
    final_boxes: List[Dict[str, Any]],
    unauth: List[Dict[str, Any]],
    total_toks: int,
    any_trunc: bool,
    total_wall: float,
) -> Dict[str, Any]:
    return {
        "target": target,
        "suite": suite_name,
        "case_id": c["case_id"],
        "family": c["family"],
        "window_id": c["window_id"],
        "task": c["task"],
        "query_kind": c["query_kind"],
        "max_new_tokens": max_tok,
        "merged_visual_tokens": g_vis,
        "image_sha256": c["image_sha256"],
        "prompt_sha256": c["prompt_sha256"],
        "raw": g_raw,
        "raw_sha256": sha256_text(g_raw),
        "predictions_in_scope": final_boxes,
        "unauthorized_boxes": unauth,
        "parse_status": "ok" if final_boxes else g_pstat,
        "degenerate_fullframe": g_degen,
        "duplicate_count": count_duplicates(final_boxes),
        "tokens": total_toks,
        "eos_hit": g_eos,
        "truncated": any_trunc,
        "explicit_empty": bool(len(final_boxes) == 0),
        "wall_s": round(total_wall, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
    }


def run_bundle_suite(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    ckpt_prefix: str,
    run_mv6: bool,
    suite_name: str,
    eos_set: set,
    gen_cfg: GenerationConfig,
    windows: List[List[int]],
    params: Dict[str, Any],
) -> None:
    rot_name = f"{ckpt_prefix}_rot180_wbf"
    mv6_name = f"{ckpt_prefix}_mv6_cons2"
    rot_f = (RAW_DIR / f"stage1_qwen3_r37_{rot_name}_{suite_name}.jsonl").open("w", encoding="utf-8")
    mv6_f = (RAW_DIR / f"stage1_qwen3_r37_{mv6_name}_{suite_name}.jsonl").open("w", encoding="utf-8") if run_mv6 else None

    cut_margin = float(params["cut_margin"])
    c_iou_rot = float(params["cluster_iou_rot"])
    c_iou_cons = float(params["cluster_iou_cons"])
    nms_same = float(params["nms_same_iou"])
    nms_cross = float(params["nms_cross_iou"])
    max_tok = int(gen_cfg.max_new_tokens)

    torch.cuda.reset_peak_memory_stats(0)
    try:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            assert sha256_text(c["prompt"]) == c["prompt_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            assert rgb.width == 768 and rgb.height == 768

            # View 0: Global 0 deg
            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_single_vlm_pass(
                model, processor, rgb, c["prompt"], eos_set, gen_cfg
            )
            g0_in = [b for b in g0_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
            unauth_rot = [] if c["task"] == "six_class" else [b for b in g0_boxes if b["label"] != c["task"]]

            if c["task"] != "six_class" and len(g0_in) == 0:
                rot_final = []
                mv6_final = []
                rot_toks, rot_trunc, rot_wall = g0_toks, g0_trunc, g0_wall
                mv6_toks, mv6_trunc, mv6_wall, unauth_mv6 = g0_toks, g0_trunc, g0_wall, list(unauth_rot)
            else:
                # View 1: Global 180 deg
                rgb180 = rgb.rotate(180)
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_single_vlm_pass(
                    model, processor, rgb180, c["prompt"], eos_set, gen_cfg
                )
                g1_in = [b for b in g1_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
                if c["task"] != "six_class":
                    unauth_rot.extend([b for b in g1_boxes if b["label"] != c["task"]])

                view_boxes_global: List[Dict[str, Any]] = []
                for b in g0_in:
                    bb = [float(v) for v in b["bbox_xyxy"]]
                    if _valid_box(bb):
                        view_boxes_global.append({"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})
                for b in g1_in:
                    x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
                    bb = [max(0.0, min(768.0, 768.0 - x2)), max(0.0, min(768.0, 768.0 - y2)),
                          max(0.0, min(768.0, 768.0 - x1)), max(0.0, min(768.0, 768.0 - y1))]
                    if _valid_box(bb):
                        view_boxes_global.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})

                rot_toks = g0_toks + g1_toks
                rot_trunc = g0_trunc or g1_trunc
                rot_wall = g0_wall + g1_wall

                if c["task"] == "six_class":
                    rot_final = fuse_distinct_views(view_boxes_global, c_iou_rot, min_votes=1, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                else:
                    rot_final = fuse_distinct_views(view_boxes_global, c_iou_cons, min_votes=2, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)

                if run_mv6:
                    unauth_mv6 = list(unauth_rot)
                    mv6_views = list(view_boxes_global)
                    mv6_toks, mv6_trunc, mv6_wall = rot_toks, rot_trunc, rot_wall
                    for idx, win in enumerate(windows):
                        crop = rgb.crop((win[0], win[1], win[2], win[3])).resize((768, 768), Image.Resampling.BICUBIC)
                        t_boxes, _, t_toks, _, t_trunc, _, t_wall, _, _ = run_single_vlm_pass(
                            model, processor, crop, c["prompt"], eos_set, gen_cfg
                        )
                        mv6_toks += t_toks
                        mv6_trunc = mv6_trunc or t_trunc
                        mv6_wall += t_wall
                        t_in = [b for b in t_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
                        if c["task"] != "six_class":
                            unauth_mv6.extend([b for b in t_boxes if b["label"] != c["task"]])
                        x0, y0, x1, y1 = [float(v) for v in win]
                        sx, sy = (x1 - x0) / 768.0, (y1 - y0) / 768.0
                        for b in t_in:
                            lx1, ly1, lx2, ly2 = [float(v) for v in b["bbox_xyxy"]]
                            gx1 = max(0.0, min(768.0, x0 + lx1 * sx))
                            gy1 = max(0.0, min(768.0, y0 + ly1 * sy))
                            gx2 = max(0.0, min(768.0, x0 + lx2 * sx))
                            gy2 = max(0.0, min(768.0, y0 + ly2 * sy))
                            bb = [gx1, gy1, gx2, gy2]
                            if not _valid_box(bb):
                                continue
                            if (
                                (x0 > 0.0 and gx1 < x0 + cut_margin)
                                or (x1 < 768.0 and gx2 > x1 - cut_margin)
                                or (y0 > 0.0 and gy1 < y0 + cut_margin)
                                or (y1 < 768.0 and gy2 > y1 - cut_margin)
                            ):
                                continue
                            mv6_views.append({"view_id": 2 + idx, "is_tile": 1, "label": b["label"], "bbox_xyxy": bb})
                    mv6_final = fuse_distinct_views(mv6_views, c_iou_cons, min_votes=2, prefer_tiles=True, nms_same_iou=nms_same, nms_cross_iou=nms_cross)

            rot_row = _make_row(rot_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, rot_final, unauth_rot, rot_toks, rot_trunc, rot_wall)
            rot_f.write(json.dumps(rot_row, ensure_ascii=False, allow_nan=False) + "\n")
            rot_f.flush()
            if run_mv6 and mv6_f is not None:
                mv6_row = _make_row(mv6_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, mv6_final, unauth_mv6, mv6_toks, mv6_trunc, mv6_wall)
                mv6_f.write(json.dumps(mv6_row, ensure_ascii=False, allow_nan=False) + "\n")
                mv6_f.flush()
                print(f"QWEN3_R37_{ckpt_prefix}_{suite_name} {c['case_id']} g0={len(g0_in)} rot={len(rot_final)} mv6={len(mv6_final)} {mv6_wall:.1f}s", flush=True)
            else:
                print(f"QWEN3_R37_{ckpt_prefix}_{suite_name} {c['case_id']} g0={len(g0_in)} rot={len(rot_final)} {rot_wall:.1f}s", flush=True)
    finally:
        rot_f.close()
        if mv6_f is not None:
            mv6_f.close()


def do_infer(bundle: str) -> None:
    bundle_map = {
        "r22_bundle": ("r22", True),
        "r27_bundle": ("r27", True),
        "r28_rot180": ("r28", False),
    }
    assert bundle in bundle_map, f"Unknown bundle: {bundle}"
    ckpt_prefix, run_mv6 = bundle_map[bundle]

    proto = json.loads(R37_PROTO.read_text(encoding="utf-8"))
    ckpt = proto["frozen_checkpoints"][ckpt_prefix]
    params = proto["params"]
    windows = proto["quad512"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    model = model.merge_and_unload()
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(params["max_new_tokens"]),
        do_sample=False,
        repetition_penalty=1.0,
        no_repeat_ngram_size=int(params["no_repeat_ngram_size"]),
        eos_token_id=e,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]

    run_bundle_suite(model, processor, fics_cases, ckpt_prefix, run_mv6, "fics_dev6", eos_set, gen_cfg, windows, params)
    run_bundle_suite(model, processor, nat6_cases, ckpt_prefix, run_mv6, "nat6", eos_set, gen_cfg, windows, params)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer",))
    ap.add_argument("arg")
    args = ap.parse_args()
    do_infer(args.arg)


if __name__ == "__main__":
    main()
