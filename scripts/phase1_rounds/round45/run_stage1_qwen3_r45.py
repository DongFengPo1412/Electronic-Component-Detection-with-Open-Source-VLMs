"""Phase 1 Round 45: Unmerged 2x2 Quad-Tile Zoom (448->768) + Multi-Scale Pure-CE Consensus."""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R40_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou, fuse_distinct_views  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R45_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round45-20261129\phase1_round45_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129")
RAW_DIR = CACHE_DIR / "raw"

SUITE_INPUTS = [
    ("fics_dev6", R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    ("nat6", R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    ("fpic_extra6", R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    ("phone2", R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
]


def _quad_windows(w_img: int, h_img: int, tile_frac: float) -> List[List[int]]:
    if w_img == 768 and h_img == 768:
        return [[0, 0, 448, 448], [320, 0, 768, 448], [0, 320, 448, 768], [320, 320, 768, 768]]
    tw = int(round(w_img * tile_frac))
    th = int(round(h_img * tile_frac))
    return [[0, 0, tw, th], [w_img - tw, 0, w_img, th], [0, h_img - th, tw, h_img], [w_img - tw, h_img - th, w_img, h_img]]


def do_infer_quad(adapter_key: str) -> None:
    proto = json.loads(R45_PROTO.read_text(encoding="utf-8"))
    assert adapter_key in proto["ckpts"], f"Unknown adapter: {adapter_key}"
    qparams = proto["quad_params"]
    cut_margin = float(qparams["cut_margin"])
    max_ratio = float(qparams["max_tile_box_ratio"])
    tile_frac = float(qparams["tile_frac"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    ckpt = proto["ckpts"][adapter_key]
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel), "NEVER call merge_and_unload() in bfloat16!"
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(qparams["max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
        no_repeat_ngram_size=int(qparams["no_repeat_ngram_size"]),
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    for sname, inp_p, key_name in SUITE_INPUTS:
        cases = [c for c in json.loads(inp_p.read_text(encoding="utf-8"))[key_name] if c["task"] == "six_class"]
        out_p = RAW_DIR / f"stage1_qwen3_r45_{adapter_key}_quad448_raw_{sname}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for c in cases:
                img_p = pathlib.Path(c["image_path"])
                assert sha256_file(img_p) == c["image_sha256"]
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                w_img, h_img = rgb.width, rgb.height
                windows = _quad_windows(w_img, h_img, tile_frac)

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
                        # Drop boxes cut by interior tile seams (not outer image border)
                        if (wx1 > 0 and ox1 <= wx1 + cut_margin) or (wx2 < w_img and ox2 >= wx2 - cut_margin):
                            continue
                        if (wy1 > 0 and oy1 <= wy1 + cut_margin) or (wy2 < h_img and oy2 >= wy2 - cut_margin):
                            continue
                        mapped.append({"label": b["label"], "bbox_xyxy": bb})

                    tile_recs.append({"win": win, "tokens": t_toks, "trunc": t_trunc, "wall_s": t_wall, "boxes_mapped": mapped})

                row = {
                    "adapter": adapter_key, "suite": sname, "case_id": c["case_id"],
                    "image_wh": [w_img, h_img], "merged_visual_tokens": 576,
                    "tiles": tile_recs, "total_wall_s": total_wall,
                }
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                n_tot = sum(len(tr["boxes_mapped"]) for tr in tile_recs)
                print(f"QWEN3_R45_QUAD_{adapter_key}_{sname} {c['case_id']} tiles_boxes={n_tot} {total_wall:.1f}s", flush=True)

    print(f"QWEN3_R45_QUAD_{adapter_key}_OK", flush=True)


def _greedy_nms(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for c in cands:
        bb = [float(v) for v in c["bbox_xyxy"]]
        sup = False
        for k in kept:
            v = _iou(bb, k["bbox_xyxy"])
            if (c["label"] == k["label"] and v >= same_iou) or (v >= cross_iou):
                sup = True
                break
        if not sup:
            kept.append({"label": c["label"], "bbox_xyxy": [round(x, 2) for x in bb]})
    return kept


def _load_jsonl_map(p: pathlib.Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows, {r["case_id"]: r for r in rows}


def do_fuse() -> None:
    proto = json.loads(R45_PROTO.read_text(encoding="utf-8"))
    qp = proto["quad_params"]
    per_cl_iou = float(qp["per_adapter_cluster_iou"])
    ens_cl_iou = float(qp["ens_cluster_iou"])
    nms_same = float(qp["nms_same_iou"])
    nms_cross = float(qp["nms_cross_iou"])
    r_gmin = float(qp["router_global_min_px"])
    r_qmax = float(qp["router_quad_max_px"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    adapters = ("r22", "r27", "r43A")

    for sname, _, _ in SUITE_INPUTS:
        # Load global rows & ens3_ce reference rows
        g_rows_by_k = {}
        g_map_by_k = {}
        for k in adapters:
            info = proto["global_files"][f"{k}_{sname}"]
            p = pathlib.Path(info["path"])
            assert sha256_file(p) == info["sha256"]
            g_rows_by_k[k], g_map_by_k[k] = _load_jsonl_map(p)

        ens3_info = proto["ens3_ce_files"][sname]
        ens3_p = pathlib.Path(ens3_info["path"])
        assert sha256_file(ens3_p) == ens3_info["sha256"]
        ens3_rows, ens3_map = _load_jsonl_map(ens3_p)

        # Load quad raw rows & collapse per-adapter 4 tiles
        quad_collapsed: Dict[str, Dict[str, List[Dict[str, Any]]]] = {k: {} for k in adapters}
        for k in adapters:
            qp_raw = RAW_DIR / f"stage1_qwen3_r45_{k}_quad448_raw_{sname}.jsonl"
            _, qmap = _load_jsonl_map(qp_raw)
            for cid, qrow in qmap.items():
                views = []
                for vid, tr in enumerate(qrow["tiles"]):
                    for b in tr["boxes_mapped"]:
                        views.append({"view_id": vid, "is_tile": 1, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
                quad_collapsed[k][cid] = fuse_distinct_views(
                    views, per_cl_iou, min_votes=1, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross
                )

        # Prepare writers for all 8 fusion targets
        out_rows_by_target: Dict[str, List[Dict[str, Any]]] = {t: [] for t in proto["fusion_targets"]}

        for base_r in ens3_rows:
            cid = base_r["case_id"]
            is_six = (base_r["task"] == "six_class")

            # 1-3: Single-adapter quad448
            for k in adapters:
                tname = f"{k}_unm_quad448"
                r = copy.deepcopy(g_map_by_k[k][cid])
                r["target"] = tname
                if is_six:
                    fused = quad_collapsed[k][cid]
                    r["predictions_in_scope"] = fused
                    r["duplicate_count"] = count_duplicates(fused)
                    r["explicit_empty"] = bool(len(fused) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows_by_target[tname].append(r)

            # 4-8: Ensemble targets
            if not is_six:
                for tname in ("ens3_quad448_cons2", "ms6_ce_cons2", "ms6_ce_cons3", "ms6_ce_cons4", "ms_scale_router"):
                    r = copy.deepcopy(base_r)
                    r["target"] = tname
                    out_rows_by_target[tname].append(r)
            else:
                q_views = []
                g_views = []
                for idx, k in enumerate(adapters):
                    for b in quad_collapsed[k][cid]:
                        q_views.append({"view_id": idx, "is_tile": 1, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
                    for b in g_map_by_k[k][cid]["predictions_in_scope"]:
                        g_views.append({"view_id": idx + 3, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})

                ens3_q = fuse_distinct_views(q_views, ens_cl_iou, min_votes=2, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                ms6_all = g_views + q_views
                ms6_c2 = fuse_distinct_views(ms6_all, ens_cl_iou, min_votes=2, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                ms6_c3 = fuse_distinct_views(ms6_all, ens_cl_iou, min_votes=3, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                ms6_c4 = fuse_distinct_views(ms6_all, ens_cl_iou, min_votes=4, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)

                # ms_scale_router: Global >=48px prioritized first, Quad <=96px second
                g_large = [b for b in base_r["predictions_in_scope"] if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) >= r_gmin]
                q_small = [b for b in ens3_q if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) <= r_qmax]
                ms_router = _greedy_nms(g_large + q_small, nms_same, nms_cross)

                for tname, fused in (
                    ("ens3_quad448_cons2", ens3_q),
                    ("ms6_ce_cons2", ms6_c2),
                    ("ms6_ce_cons3", ms6_c3),
                    ("ms6_ce_cons4", ms6_c4),
                    ("ms_scale_router", ms_router),
                ):
                    r = copy.deepcopy(base_r)
                    r["target"] = tname
                    r["predictions_in_scope"] = fused
                    r["duplicate_count"] = count_duplicates(fused)
                    r["explicit_empty"] = bool(len(fused) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                    out_rows_by_target[tname].append(r)

        for tname, rows in out_rows_by_target.items():
            out_p = RAW_DIR / f"stage1_qwen3_r45_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    print("R45_FUSE_ALL_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer_quad", "fuse"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "infer_quad":
        do_infer_quad(args.arg)
    else:
        do_fuse()


if __name__ == "__main__":
    main()
