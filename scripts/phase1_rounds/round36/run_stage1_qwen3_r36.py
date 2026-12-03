"""Phase 1 Round 36: Pure-VLM Coarse-to-Fine Multi-Scale Quad-Tile Inference + R35 Arm B step_96."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R19_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file, sha256_text  # noqa: E402
from run_stage1_qwen3_r19 import infer_suite_r19  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R36_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round36-20261129\phase1_round36_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round36-20261129")
RAW_DIR = CACHE_DIR / "raw"


def _iou(a: List[float], b: List[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def run_single_vlm_pass(
    model: Any,
    processor: Any,
    rgb: Image.Image,
    prompt: str,
    eos_set: set,
    gen_cfg: GenerationConfig,
) -> Tuple[List[Dict[str, Any]], str, int, bool, bool, int, float, str, bool]:
    msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
    vis_tok = int(inputs["pixel_values"].shape[0] // 4)
    assert vis_tok == 576, f"Expected 576 visual tokens, got {vis_tok}"
    t0 = time.perf_counter()
    with torch.inference_mode():
        out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
    wall_s = round(time.perf_counter() - t0, 3)
    toks = out_ids[0, inputs["input_ids"].shape[1]:].tolist()
    eos_hit = bool(toks and toks[-1] in eos_set)
    max_tok = int(gen_cfg.max_new_tokens)
    trunc = bool((not eos_hit) and len(toks) >= max_tok)
    raw = processor.decode(toks, skip_special_tokens=True)
    boxes, pstatus, degen = parse_boxes_from_text(raw, rgb.width, rgb.height, mode="json")
    if trunc and boxes:
        pstatus = "truncated_with_boxes"
    elif trunc and not boxes:
        pstatus = "truncated_empty"
    return boxes, raw, len(toks), eos_hit, trunc, vis_tok, wall_s, pstatus, degen


def _valid_box(bb: List[float]) -> bool:
    w = bb[2] - bb[0]
    h = bb[3] - bb[1]
    return w >= 4.0 and h >= 4.0 and max(w, h) <= 650.0


def fuse_global_and_quad(
    global_in_scope: List[Dict[str, Any]],
    tile_in_scope_list: List[Tuple[List[int], List[Dict[str, Any]]]],
    cut_margin: float = 6.0,
    global_min_size: float = 140.0,
    tile_max_size: float = 180.0,
    same_iou: float = 0.45,
    cross_iou: float = 0.65,
) -> List[Dict[str, Any]]:
    # 1. Global large boxes
    global_large: List[Dict[str, Any]] = []
    for b in global_in_scope:
        bb = [float(v) for v in b["bbox_xyxy"]]
        if not _valid_box(bb):
            continue
        if max(bb[2] - bb[0], bb[3] - bb[1]) >= global_min_size:
            global_large.append({"label": b["label"], "bbox_xyxy": bb, "votes": 1, "is_tile": 0})

    # 2. Tile boxes mapped to global [0, 768] with interior cut-edge filter
    tile_cands: List[Dict[str, Any]] = []
    for win, tboxes in tile_in_scope_list:
        x0, y0, x1, y1 = [float(v) for v in win]
        sx = (x1 - x0) / 768.0
        sy = (y1 - y0) / 768.0
        for b in tboxes:
            lx1, ly1, lx2, ly2 = [float(v) for v in b["bbox_xyxy"]]
            gx1 = max(0.0, min(768.0, x0 + lx1 * sx))
            gy1 = max(0.0, min(768.0, y0 + ly1 * sy))
            gx2 = max(0.0, min(768.0, x0 + lx2 * sx))
            gy2 = max(0.0, min(768.0, y0 + ly2 * sy))
            bb = [gx1, gy1, gx2, gy2]
            if not _valid_box(bb):
                continue
            if max(gx2 - gx1, gy2 - gy1) >= tile_max_size:
                continue
            if (
                (x0 > 0.0 and gx1 < x0 + cut_margin)
                or (x1 < 768.0 and gx2 > x1 - cut_margin)
                or (y0 > 0.0 and gy1 < y0 + cut_margin)
                or (y1 < 768.0 and gy2 > y1 - cut_margin)
            ):
                continue
            tile_cands.append({"label": b["label"], "bbox_xyxy": bb})

    # 3. WBF cluster averaging among same-label tile boxes (pairwise IoU >= same_iou)
    clustered_tiles: List[Dict[str, Any]] = []
    used = [False] * len(tile_cands)
    for i in range(len(tile_cands)):
        if used[i]:
            continue
        used[i] = True
        cluster = [tile_cands[i]]
        for j in range(i + 1, len(tile_cands)):
            if used[j] or tile_cands[j]["label"] != tile_cands[i]["label"]:
                continue
            if _iou(tile_cands[i]["bbox_xyxy"], tile_cands[j]["bbox_xyxy"]) >= same_iou:
                used[j] = True
                cluster.append(tile_cands[j])
        n = float(len(cluster))
        avg_bb = [
            round(sum(c["bbox_xyxy"][k] for c in cluster) / n, 2)
            for k in range(4)
        ]
        clustered_tiles.append({"label": tile_cands[i]["label"], "bbox_xyxy": avg_bb, "votes": len(cluster), "is_tile": 1})

    # 4. Combine + greedy NMS
    combined = clustered_tiles + global_large
    combined.sort(
        key=lambda c: (
            -c["votes"],
            -c["is_tile"],
            (c["bbox_xyxy"][2] - c["bbox_xyxy"][0]) * (c["bbox_xyxy"][3] - c["bbox_xyxy"][1]),
        )
    )
    kept: List[Dict[str, Any]] = []
    for c in combined:
        suppress = False
        for k in kept:
            v = _iou(c["bbox_xyxy"], k["bbox_xyxy"])
            if (c["label"] == k["label"] and v >= same_iou) or (v >= cross_iou):
                suppress = True
                break
        if not suppress:
            kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in c["bbox_xyxy"]]})
    return kept


def infer_suite_quad(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    target: str,
    suite_name: str,
    out_path: pathlib.Path,
    eos_set: set,
    gen_cfg: GenerationConfig,
    windows: List[List[int]],
    fparams: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(0)
    with out_path.open("w", encoding="utf-8") as f:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            assert sha256_text(c["prompt"]) == c["prompt_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            assert rgb.width == 768 and rgb.height == 768

            g_boxes, g_raw, g_toks, g_eos, g_trunc, g_vis, g_wall, g_pstat, g_degen = run_single_vlm_pass(
                model, processor, rgb, c["prompt"], eos_set, gen_cfg
            )
            g_in_scope = [b for b in g_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
            unauth = [] if c["task"] == "six_class" else [b for b in g_boxes if b["label"] != c["task"]]

            total_wall = g_wall
            total_toks = g_toks
            any_trunc = g_trunc
            tile_runs = 0
            if c["task"] != "six_class" and len(g_in_scope) == 0:
                final_boxes = []
                pstatus = g_pstat
            else:
                tile_in_scope_list: List[Tuple[List[int], List[Dict[str, Any]]]] = []
                for win in windows:
                    crop = rgb.crop((win[0], win[1], win[2], win[3])).resize((768, 768), Image.Resampling.BICUBIC)
                    t_boxes, _, t_toks, _, t_trunc, _, t_wall, _, _ = run_single_vlm_pass(
                        model, processor, crop, c["prompt"], eos_set, gen_cfg
                    )
                    total_wall = round(total_wall + t_wall, 3)
                    total_toks += t_toks
                    any_trunc = any_trunc or t_trunc
                    tile_runs += 1
                    t_in = [b for b in t_boxes if c["task"] == "six_class" or b["label"] == c["task"]]
                    t_un = [] if c["task"] == "six_class" else [b for b in t_boxes if b["label"] != c["task"]]
                    unauth.extend(t_un)
                    tile_in_scope_list.append((win, t_in))
                final_boxes = fuse_global_and_quad(
                    g_in_scope,
                    tile_in_scope_list,
                    cut_margin=float(fparams["cut_margin"]),
                    global_min_size=float(fparams["global_min_size"]),
                    tile_max_size=float(fparams["tile_max_size"]),
                    same_iou=float(fparams["same_iou"]),
                    cross_iou=float(fparams["cross_iou"]),
                )
                pstatus = "ok"

            row = {
                "target": target,
                "suite": suite_name,
                "case_id": c["case_id"],
                "family": c["family"],
                "window_id": c["window_id"],
                "task": c["task"],
                "query_kind": c["query_kind"],
                "max_new_tokens": int(gen_cfg.max_new_tokens),
                "merged_visual_tokens": g_vis,
                "image_sha256": c["image_sha256"],
                "prompt_sha256": c["prompt_sha256"],
                "raw": g_raw,
                "raw_sha256": sha256_text(g_raw),
                "predictions_in_scope": final_boxes,
                "unauthorized_boxes": unauth,
                "parse_status": pstatus,
                "degenerate_fullframe": g_degen,
                "duplicate_count": count_duplicates(final_boxes),
                "tokens": total_toks,
                "eos_hit": g_eos,
                "truncated": any_trunc,
                "explicit_empty": bool(len(final_boxes) == 0),
                "wall_s": total_wall,
                "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
                "tiled_meta": {"tile_runs": tile_runs, "global_in_scope": len(g_in_scope), "fused_boxes": len(final_boxes)},
            }
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(
                f"QWEN3_R36_INFER_{target}_{suite_name} {c['case_id']} tiles={tile_runs} g={len(g_in_scope)} -> fused={len(final_boxes)} {total_wall}s",
                flush=True,
            )


def do_infer(target: str) -> None:
    proto = json.loads(R36_PROTO.read_text(encoding="utf-8"))
    assert target in proto["targets"], f"Unknown target: {target}"
    tinfo = proto["targets"][target]
    ckpt = proto["frozen_checkpoints"][tinfo["ckpt"]]
    fparams = proto["fusion_params"]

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

    if tinfo["mode"] == "single":
        infer_suite_r19(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_r36_{target}_fics_dev6.jsonl", eos_set, gen_cfg)
        infer_suite_r19(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_r36_{target}_nat6.jsonl", eos_set, gen_cfg)
    else:
        windows = proto["quad_configs"][tinfo["mode"]]
        infer_suite_quad(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_r36_{target}_fics_dev6.jsonl", eos_set, gen_cfg, windows, fparams)
        infer_suite_quad(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_r36_{target}_nat6.jsonl", eos_set, gen_cfg, windows, fparams)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer",))
    ap.add_argument("arg")
    args = ap.parse_args()
    do_infer(args.arg)


if __name__ == "__main__":
    main()
