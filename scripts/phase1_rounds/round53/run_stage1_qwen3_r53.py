"""Phase 1 Round 53: 3x3 Nine-Tile Ultra-Zoom (320->768) + Incremental Stage-2 Refiner & 4-Verifier Ensemble."""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R40_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import render_refiner_crop  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R53_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round53-20261129\phase1_round53_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129")
RAW_DIR = CACHE_DIR / "raw"

REFINER_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. If a real SMD component "
    "(capacitor, resistor, inductor, transistor, diode, or ic) is centered or partially inside the red box, "
    "output its exact tight bounding box in [0,1000] crop coordinates and true class as JSON: "
    '{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}. '
    'If the red box contains only background, via, trace, silkscreen, or no valid component, output: {"label": "none"}.'
)
VALID_CLASSES = {"capacitor", "resistor", "inductor", "transistor", "diode", "ic"}

R49_CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = [
    ("fics_dev6", R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    ("nat6", R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    ("fpic_extra6", R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    ("phone2", R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
]

ARM_A_REF = "armA_r50_refiner_vis_s50"
ARM_B_REF = "armB_r50_refiner_vis_s51"


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, inp_p, kname in SUITE_INPUTS:
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def _get_img(img_cache: Dict[str, Image.Image], ip: str) -> Image.Image:
    if ip not in img_cache:
        with Image.open(ip) as im:
            img_cache[ip] = im.convert("RGB")
    return img_cache[ip]


def _nonet_windows(w_img: int, h_img: int, tile_frac: float) -> List[List[int]]:
    if w_img == 768 and h_img == 768:
        xs = [0, 224, 448]
        ys = [0, 224, 448]
        tw = th = 320
    else:
        tw = int(round(w_img * tile_frac))
        th = int(round(h_img * tile_frac))
        xs = [0, (w_img - tw) // 2, w_img - tw]
        ys = [0, (h_img - th) // 2, h_img - th]
    return [[x, y, x + tw, y + th] for y in ys for x in xs]


def do_infer_nonet(adapter_key: str) -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    assert adapter_key in proto["stage1_ckpts"], f"Unknown Stage-1 adapter: {adapter_key}"
    np_cfg = proto["nonet_params"]
    cut_margin = float(np_cfg["cut_margin"])
    max_ratio = float(np_cfg["max_tile_box_ratio"])
    tile_frac = float(np_cfg["tile_frac"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    ckpt = proto["stage1_ckpts"][adapter_key]
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(np_cfg["max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
        no_repeat_ngram_size=int(np_cfg["no_repeat_ngram_size"]),
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    t0 = time.perf_counter()
    total_tiles = 0
    total_boxes = 0

    for sname, inp_p, key_name in SUITE_INPUTS:
        cases = [c for c in json.loads(inp_p.read_text(encoding="utf-8"))[key_name] if c["task"] == "six_class"]
        out_p = RAW_DIR / f"stage1_qwen3_r53_{adapter_key}_nonet320_raw_{sname}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for c in cases:
                img_p = pathlib.Path(c["image_path"])
                assert sha256_file(img_p) == c["image_sha256"]
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                w_img, h_img = rgb.width, rgb.height
                windows = _nonet_windows(w_img, h_img, tile_frac)
                assert len(windows) == 9

                tile_recs = []
                total_wall = 0.0
                for win in windows:
                    wx1, wy1, wx2, wy2 = win
                    tw, th = float(wx2 - wx1), float(wy2 - wy1)
                    crop = rgb.crop((wx1, wy1, wx2, wy2)).resize((768, 768), Image.Resampling.BICUBIC)
                    t_boxes, _, t_toks, _, t_trunc, t_vis, t_wall, _, _ = run_vlm_pass_any_res(
                        model, processor, crop, c["prompt"], eos_set, gen_cfg, require_576=True
                    )
                    assert t_vis == 576
                    total_tiles += 1
                    total_wall = round(total_wall + t_wall, 3)

                    sx, sy = tw / 768.0, th / 768.0
                    mapped = []
                    for b in t_boxes:
                        bx1, by1, bx2, by2 = [float(v) for v in b["bbox_xyxy"]]
                        ox1, oy1, ox2, oy2 = wx1 + bx1 * sx, wy1 + by1 * sy, wx1 + bx2 * sx, wy1 + by2 * sy
                        ox1 = max(0.0, min(float(w_img), ox1))
                        oy1 = max(0.0, min(float(h_img), oy1))
                        ox2 = max(0.0, min(float(w_img), ox2))
                        oy2 = max(0.0, min(float(h_img), oy2))
                        bb = [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)]
                        if not _valid_box_wh(bb, float(w_img), float(h_img)):
                            continue
                        if max(ox2 - ox1, oy2 - oy1) > min(tw, th) * max_ratio:
                            continue
                        if (wx1 > 0 and ox1 <= wx1 + cut_margin) or (wx2 < w_img and ox2 >= wx2 - cut_margin):
                            continue
                        if (wy1 > 0 and oy1 <= wy1 + cut_margin) or (wy2 < h_img and oy2 >= wy2 - cut_margin):
                            continue
                        mapped.append({"label": b["label"], "bbox_xyxy": bb})
                        total_boxes += 1

                    tile_recs.append({"win": win, "tokens": t_toks, "trunc": t_trunc, "wall_s": t_wall, "boxes_mapped": mapped})

                row = {
                    "adapter": adapter_key, "suite": sname, "case_id": c["case_id"],
                    "image_wh": [w_img, h_img], "merged_visual_tokens": 576,
                    "tiles": tile_recs, "total_wall_s": total_wall,
                }
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
        print(f"[NONET_{adapter_key}] finished {sname} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    print(f"QWEN3_R53_NONET_{adapter_key.upper()}_OK total_tiles={total_tiles} total_boxes={total_boxes} wall_s={wall_s}", flush=True)


def _cluster_boxes(items: List[Tuple[str, List[float], str]], iou_thresh: float) -> List[Dict[str, Any]]:
    """Class-agnostic greedy clustering where each view_tag votes at most once per cluster."""
    clusters: List[Dict[str, Any]] = []
    for view_tag, bb, lbl in sorted(items, key=lambda x: (x[0], tuple(x[1]))):
        best_idx = -1
        best_iou = 0.0
        for idx, cl in enumerate(clusters):
            if view_tag in cl["views"]:
                continue
            iv = _iou(bb, cl["mean_bbox"])
            if iv >= iou_thresh and iv > best_iou:
                best_iou = iv
                best_idx = idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["boxes"].append(bb)
            cl["labels"].append(lbl)
            cl["views"].add(view_tag)
            n = float(len(cl["boxes"]))
            cl["mean_bbox"] = [sum(x[j] for x in cl["boxes"]) / n for j in range(4)]
        else:
            clusters.append({"boxes": [bb], "labels": [lbl], "views": {view_tag}, "mean_bbox": list(bb)})
    return clusters


def do_build_z_candidates() -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    z_iou = float(proto["nonet_params"]["z_cluster_iou"])
    u8_dedup_iou = float(proto["nonet_params"]["u8_dedup_iou"])

    u8_cands = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u8_by_sc: Dict[Tuple[str, str], List[List[float]]] = {}
    for c in u8_cands:
        u8_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c["bbox_xyxy"])

    z_new: List[Dict[str, Any]] = []
    suite_counts: Dict[str, int] = {}
    z_votes_cnt: Counter = Counter()

    for sname, _, _ in SUITE_INPUTS:
        per_adp: Dict[str, Dict[str, List[Tuple[str, List[float], str]]]] = {"r22": {}, "r27": {}}
        case_order: List[str] = []
        for adp in ("r22", "r27"):
            raw_p = RAW_DIR / f"stage1_qwen3_r53_{adp}_nonet320_raw_{sname}.jsonl"
            for ln in raw_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                cid = row["case_id"]
                if cid not in case_order:
                    case_order.append(cid)
                # Deduplicate across the 9 overlapping tiles for this adapter
                raw_items = [
                    (f"t{ti}", [float(v) for v in b["bbox_xyxy"]], str(b["label"]))
                    for ti, tr in enumerate(row["tiles"])
                    for b in tr["boxes_mapped"]
                ]
                # Allow any tile to merge within same adapter (use unique tile tag)
                adp_clusters = _cluster_boxes(raw_items, z_iou)
                per_adp[adp][cid] = [
                    (adp, [round(float(v), 2) for v in cl["mean_bbox"]], Counter(cl["labels"]).most_common(1)[0][0])
                    for cl in adp_clusters
                ]

        scnt = 0
        for cid in case_order:
            combined_items = per_adp["r22"].get(cid, []) + per_adp["r27"].get(cid, [])
            z_clusters = _cluster_boxes(combined_items, z_iou)
            u8_boxes = u8_by_sc.get((sname, cid), [])

            for cl in z_clusters:
                mb = [round(float(v), 2) for v in cl["mean_bbox"]]
                max_u8 = max((_iou(mb, ub) for ub in u8_boxes), default=0.0)
                if max_u8 >= u8_dedup_iou:
                    continue
                views_sorted = sorted(cl["views"])
                zv = len(views_sorted)
                z_votes_cnt[zv] += 1
                z_new.append({
                    "key": _box_key(sname, cid, mb),
                    "suite": sname,
                    "case_id": cid,
                    "bbox_xyxy": mb,
                    "z_votes": zv,
                    "has_r22": "r22" in views_sorted,
                    "has_r27": "r27" in views_sorted,
                    "majority_label": Counter(cl["labels"]).most_common(1)[0][0],
                })
                scnt += 1
        suite_counts[sname] = scnt

    out_p = CACHE_DIR / "r53_z_new_candidates.json"
    out_p.write_text(json.dumps({
        "schema_version": "r53_z_new_candidates_v1",
        "total_z_new": len(z_new),
        "suite_counts": suite_counts,
        "z_votes_counts": dict(z_votes_cnt),
        "candidates": z_new,
    }, indent=2), encoding="utf-8")
    print(f"QWEN3_R53_Z_CANDS_OK total_z_new={len(z_new)} suite_counts={suite_counts} z_votes={dict(z_votes_cnt)}", flush=True)


def _parse_refiner_json(raw: str) -> Tuple[str, Optional[List[int]]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        lbl = str(obj.get("label", "")).strip().lower()
        if lbl == "none":
            return "none", None
        bb = obj.get("bbox_2d")
        if lbl in VALID_CLASSES and isinstance(bb, list) and len(bb) == 4:
            vals = [int(round(float(v))) for v in bb]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    except Exception:
        pass
    m_lbl = re.search(r'"label"\s*:\s*"([a-z]+)"', txt)
    if m_lbl:
        lbl = m_lbl.group(1)
        if lbl == "none":
            return "none", None
        m_bb = re.search(r'"bbox_2d"\s*:\s*\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]', txt)
        if lbl in VALID_CLASSES and m_bb:
            vals = [int(m_bb.group(i)) for i in range(1, 5)]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    return "malformed", None


def _run_refiner_on_items(
    arm: str,
    ckpt: Dict[str, str],
    items: List[Tuple[str, str, str, List[float]]],
    cp: Dict[str, Any],
    tag: str,
) -> Tuple[Dict[str, Any], int, int, float]:
    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=40, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    def _gen_batch(crops: List[Image.Image]) -> List[str]:
        msgs_list = [
            [{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": REFINER_PROMPT}]}]
            for c in crops
        ]
        txts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        inputs = processor(text=txts, images=crops, padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 64 * len(crops)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        res = [processor.decode(out_ids[j, in_len:].tolist(), skip_special_tokens=True) for j in range(len(crops))]
        del inputs, out_ids
        return res

    prepared: List[Tuple[str, Dict[str, Any], Image.Image]] = []
    for k, sname, cid, bb in items:
        im = _get_img(img_cache, ip_map[(sname, cid)])
        crop, meta, _ = render_refiner_crop(
            im, bb, None, out_size=int(cp["out_size"]),
            context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0
        )
        prepared.append((k, meta, crop))

    t0 = time.perf_counter()
    bs_used = 4
    if len(prepared) >= 4:
        first4 = [cr for _, _, cr in prepared[:4]]
        try:
            r_b4 = _gen_batch(first4)
            r_b1 = [_gen_batch([cr])[0] for cr in first4]
            if r_b4 == r_b1:
                print(f"[{tag}_{arm}] bs=4 parity PASS (4/4 exact)", flush=True)
            else:
                bs_used = 1
                print(f"[{tag}_{arm}] bs=4 parity mismatch, fallback to bs=1", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs_used = 1
    else:
        bs_used = 1

    refined: Dict[str, Any] = {}
    valid_refined = 0
    idx = 0
    while idx < len(prepared):
        batch = prepared[idx: idx + bs_used]
        try:
            raws = _gen_batch([cr for _, _, cr in batch])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs_used = 1
            raws = [_gen_batch([cr])[0] for _, _, cr in batch]
        for (k, meta, _), raw in zip(batch, raws):
            lbl, bb1000 = _parse_refiner_json(raw)
            ref_bb: Optional[List[float]] = None
            if bb1000 is not None:
                ox1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + bb1000[0] * meta["cw"] / 1000.0))
                oy1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + bb1000[1] * meta["ch"] / 1000.0))
                ox2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + bb1000[2] * meta["cw"] / 1000.0))
                oy2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + bb1000[3] * meta["ch"] / 1000.0))
                if (ox2 - ox1) >= 4.0 and (oy2 - oy1) >= 4.0:
                    ref_bb = [round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)]
                    valid_refined += 1
            refined[k] = {"label": lbl if ref_bb is not None else "none", "refined_bbox_xyxy": ref_bb, "raw": raw}
        idx += len(batch)
        if idx % 200 == 0 or idx >= len(prepared):
            print(f"[{tag}_{arm}] {idx}/{len(prepared)} valid={valid_refined} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    del model, base_model
    torch.cuda.empty_cache()
    return refined, valid_refined, bs_used, wall_s


def _fuse_refiner_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_refine_z_p1(arm: str) -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["r50_refiners"]
    check_dual_vram_gate()
    zcands = json.loads((CACHE_DIR / "r53_z_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    items = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"]) for c in zcands]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(arm, proto["r50_refiners"][arm], items, proto["crop_params"], "Z_REF_P1")
    out_p = RAW_DIR / f"stage1_qwen3_r53_{arm}_z_p1_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_boxes": len(refined), "valid_refined": valid_refined, "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R53_Z_P1_{arm.upper()}_OK unique={len(refined)} valid={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_refine_z_p2(arm: str) -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["r50_refiners"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()

    zcands = json.loads((CACHE_DIR / "r53_z_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_A_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_B_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_p2: Dict[str, Tuple[str, str, List[float]]] = {}
    for c in zcands:
        k = c["key"]
        ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            rk = _box_key(c["suite"], c["case_id"], ref1)
            if rk not in unique_p2:
                unique_p2[rk] = (c["suite"], c["case_id"], ref1)

    items = [(rk, sname, cid, bb) for rk, (sname, cid, bb) in unique_p2.items()]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(arm, proto["r50_refiners"][arm], items, proto["crop_params"], "Z_REF_P2")
    out_p = RAW_DIR / f"stage1_qwen3_r53_{arm}_z_p2_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_p2_in": len(refined), "valid_refined": valid_refined, "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R53_Z_P2_{arm.upper()}_OK unique_p2_in={len(refined)} valid={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_rescore_z_tta4() -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()

    zcands = json.loads((CACHE_DIR / "r53_z_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_A_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_B_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p2a = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_A_REF}_z_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    p2b = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_B_REF}_z_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_boxes: Dict[str, Tuple[str, str, List[float]]] = {}
    def _add(sname: str, cid: str, bb: Optional[List[float]]) -> None:
        if bb is None:
            return
        rk = _box_key(sname, cid, bb)
        if rk not in unique_boxes:
            unique_boxes[rk] = (sname, cid, bb)

    for c in zcands:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        _add(sname, cid, ref1)
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            r1k = _box_key(sname, cid, ref1)
            ref2 = _fuse_refiner_pair(p2a[r1k]["refined_bbox_xyxy"], p2b[r1k]["refined_bbox_xyxy"], agree_iou)
            _add(sname, cid, ref2)
        if ref1 is None:
            _add(sname, cid, c["bbox_xyxy"])

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    box_list = list(unique_boxes.items())
    t0 = time.perf_counter()

    all_verifiers = [
        ("r49A", proto["r49_verifiers"]["armA_r49_cropver_llm"]),
        ("r49B", proto["r49_verifiers"]["armB_r49_cropver_vis_llm"]),
        ("r52A", proto["r52_verifiers"]["armA_r52_ver2_vis_s52"]),
        ("r52B", proto["r52_verifiers"]["armB_r52_ver2_vis_s53"]),
    ]
    per_ver_r0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_ver_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for vname, ckpt in all_verifiers:
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        vr0, vt4 = {}, {}
        for i, (rk, (sname, cid, bb)) in enumerate(box_list, start=1):
            im = _get_img(img_cache, ip_map[(sname, cid)])
            probs_list = []
            for rot_k in range(4):
                crop = render_r49_crop(
                    im, bb, out_size=int(cp["out_size"]),
                    context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k
                )
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": R49_CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 64
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            vr0[rk] = probs_list[0]
            vt4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 200 == 0 or i == len(box_list):
                print(f"[Z_VER4_{vname}] {i}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_ver_r0[vname] = vr0
        per_ver_t4[vname] = vt4
        del model, base_model
        torch.cuda.empty_cache()

    scores_out: Dict[str, Any] = {}
    for rk, _ in box_list:
        def _avg2(src: Dict[str, Dict[str, Dict[str, float]]], k1: str, k2: str) -> Dict[str, Any]:
            pm = {cn: round(0.5 * (src[k1][rk][cn] + src[k2][rk][cn]), 5) for cn in CLASS_NAMES}
            bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
            return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}
        scores_out[rk] = {
            "r49_rot0": _avg2(per_ver_r0, "r49A", "r49B"),
            "r49_tta4": _avg2(per_ver_t4, "r49A", "r49B"),
            "r52_rot0": _avg2(per_ver_r0, "r52A", "r52B"),
            "r52_tta4": _avg2(per_ver_t4, "r52A", "r52B"),
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r53_z_ver4_tta4.json"
    out_p.write_text(json.dumps({"unique_z_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R53_RESCORE_Z_TTA4_OK unique_z_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


def _greedy_nms_scored(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in ordered:
        bb = c["bbox_xyxy"]
        if any((_iou(bb, k["bbox_xyxy"]) >= (same_iou if c["label"] == k["label"] else cross_iou)) for k in kept):
            continue
        kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in bb]})
    return kept


def do_apply_stage2() -> None:
    proto = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    u8_cands = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u8_p1a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    u8_p1b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    u8_p2a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    u8_p2b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    z_cands = json.loads((CACHE_DIR / "r53_z_new_candidates.json").read_text(encoding="utf-8"))["candidates"]
    z_p1a = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_A_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    z_p1b = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_B_REF}_z_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    z_p2a = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_A_REF}_z_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    z_p2b = json.loads((RAW_DIR / f"stage1_qwen3_r53_{ARM_B_REF}_z_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    z_ver = json.loads((RAW_DIR / "stage1_qwen3_r53_z_ver4_tta4.json").read_text(encoding="utf-8"))["scores"]

    u8_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in u8_cands:
        u8_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)
    z_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in z_cands:
        z_by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)

    def _score_u8(rk: str, smode: str) -> Dict[str, Any]:
        if smode == "r49_tta4":
            return u8_r49[rk]["tta4"]
        if smode == "r52_tta4":
            return u8_r52[rk]["tta4"]
        if smode == "ens4_5050_rot0":
            p49, p52 = u8_r49[rk]["rot0"]["probs"], u8_r52[rk]["rot0"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_5050_tta4":
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_3565_tta4":
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
            pm = {cn: 0.35 * p49[cn] + 0.65 * p52[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(smode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    def _score_z(rk: str, smode: str) -> Dict[str, Any]:
        rec = z_ver[rk]
        if smode in ("r49_tta4", "r52_tta4"):
            return rec[smode]
        if smode == "ens4_5050_rot0":
            p49, p52 = rec["r49_rot0"]["probs"], rec["r52_rot0"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_5050_tta4":
            p49, p52 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"]
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_3565_tta4":
            p49, p52 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"]
            pm = {cn: 0.35 * p49[cn] + 0.65 * p52[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(smode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    # (tname, z_filter, gmode, smode, fb_mode, min_p)
    configs = [
        ("r53_u10_r52_p2_tta4", "z1", "p2", "r52_tta4", "none", 0.0),
        ("r53_u10_r49_p2_tta4", "z1", "p2", "r49_tta4", "none", 0.0),
        ("r53_u10_ens4_p1_rot0", "z1", "p1", "ens4_5050_rot0", "none", 0.0),
        ("r53_u10_ens4_p2_tta4", "z1", "p2", "ens4_5050_tta4", "none", 0.0),
        ("r53_u10_ens4_p2_tta4_p55", "z1", "p2", "ens4_5050_tta4", "none", 0.55),
        ("r53_u10_ens4w_p2_tta4_p55", "z1", "p2", "ens4_3565_tta4", "none", 0.55),
        ("r53_u10_ens4_p2_tta4_p60", "z1", "p2", "ens4_5050_tta4", "none", 0.60),
        ("r53_u10_ens4_p2_fb60_tta4", "z1", "p2", "ens4_5050_tta4", "fb60", 0.0),
        ("r53_u10_ens4_p2_fb60_p55", "z1", "p2", "ens4_5050_tta4", "fb60", 0.55),
        ("r53_u10z2_ens4_p2_tta4_p55", "z2", "p2", "ens4_5050_tta4", "none", 0.55),
        ("r53_u9r22_ens4_p2_tta4_p55", "zr22", "p2", "ens4_5050_tta4", "none", 0.55),
        ("r53_u10_ens4_p2_zfb55", "z1", "p2", "ens4_5050_tta4", "zfb", 0.55),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, zfilt, gmode, smode, fb_mode, min_p in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r53_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for ln in tmpl_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = copy.deepcopy(json.loads(ln))
                    row["target"] = tname
                    if row["task"] == "six_class":
                        cid = row["case_id"]
                        scored_cands: List[Dict[str, Any]] = []

                        # 1) Cached union8 candidates
                        for c in u8_by_sc.get((sname, cid), []):
                            k = c["key"]
                            ref1 = _fuse_refiner_pair(u8_p1a[k]["refined_bbox_xyxy"], u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
                            if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                                r1k = _box_key(sname, cid, ref1)
                                ref2 = _fuse_refiner_pair(u8_p2a[r1k]["refined_bbox_xyxy"], u8_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                                chosen = ref2 if ref2 is not None else ref1
                            else:
                                chosen = ref1
                            if chosen is not None:
                                sc = _score_u8(_box_key(sname, cid, chosen), smode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= min_p:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                            elif fb_mode != "none" and c["votes"] >= 2 and k in u8_r49:
                                osc = _score_u8(k, smode)
                                if osc["best_cls"] != "none" and osc["best_p"] >= max(0.60, min_p):
                                    scored_cands.append({"label": osc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": osc["best_p"] * 0.90})

                        # 2) Net-new 3x3 nine-tile candidates
                        for c in z_by_sc.get((sname, cid), []):
                            if zfilt == "z2" and c["z_votes"] < 2:
                                continue
                            if zfilt == "zr22" and not c["has_r22"]:
                                continue
                            k = c["key"]
                            ref1 = _fuse_refiner_pair(z_p1a[k]["refined_bbox_xyxy"], z_p1b[k]["refined_bbox_xyxy"], agree_iou)
                            if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                                r1k = _box_key(sname, cid, ref1)
                                ref2 = _fuse_refiner_pair(z_p2a[r1k]["refined_bbox_xyxy"], z_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                                chosen = ref2 if ref2 is not None else ref1
                            else:
                                chosen = ref1
                            if chosen is not None:
                                sc = _score_z(_box_key(sname, cid, chosen), smode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= min_p:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                            elif fb_mode != "none":
                                allow = (fb_mode == "fb60" and c["z_votes"] >= 2) or (fb_mode == "zfb")
                                thresh = 0.65 if (fb_mode == "zfb" and c["z_votes"] == 1) else max(0.60, min_p)
                                if allow:
                                    osc = _score_z(k, smode)
                                    if osc["best_cls"] != "none" and osc["best_p"] >= thresh:
                                        scored_cands.append({"label": osc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": osc["best_p"] * 0.90})

                        fused = _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R53_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer_nonet", "build_z_candidates", "refine_z_p1", "refine_z_p2", "rescore_z_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "infer_nonet":
        do_infer_nonet(args.arg)
    elif args.cmd == "build_z_candidates":
        do_build_z_candidates()
    elif args.cmd == "refine_z_p1":
        do_refine_z_p1(args.arg)
    elif args.cmd == "refine_z_p2":
        do_refine_z_p2(args.arg)
    elif args.cmd == "rescore_z_tta4":
        do_rescore_z_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
