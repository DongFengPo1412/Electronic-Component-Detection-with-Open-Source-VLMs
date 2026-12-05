"""Phase 1 Round 47: Unmerged Liberation of Pre-R39 Schedule-Diverse Adapters + In-Distribution 0+180 Dual-Scan."""
from __future__ import annotations

import argparse
import copy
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
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R39_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R39_SCRIPTS, R40_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _make_row, fuse_distinct_views  # noqa: E402
from run_stage1_qwen3_r39 import dedup_same_label  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R47_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round47-20261129\phase1_round47_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round47-20261129")
RAW_DIR = CACHE_DIR / "raw"


def _unrotate_180_boxes(boxes: List[Dict[str, Any]], w_img: float, h_img: float) -> List[Dict[str, Any]]:
    out = []
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
        bb = [
            round(max(0.0, min(w_img, w_img - x2)), 2),
            round(max(0.0, min(h_img, h_img - y2)), 2),
            round(max(0.0, min(w_img, w_img - x1)), 2),
            round(max(0.0, min(h_img, h_img - y1)), 2),
        ]
        if _valid_box_wh(bb, w_img, h_img):
            out.append({"label": b["label"], "bbox_xyxy": bb})
    return out


def _run_suite(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    k: str,
    sname: str,
    eos_set: set,
    gen_six: GenerationConfig,
    gen_single: GenerationConfig,
    fparams: Dict[str, Any],
    do_rot180: bool,
) -> None:
    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])

    fc_f = (RAW_DIR / f"stage1_qwen3_r47_{k}_tok768_fc85_{sname}.jsonl").open("w", encoding="utf-8")
    r180_f = (RAW_DIR / f"stage1_qwen3_r47_{k}_tok768_rot180view_{sname}.jsonl").open("w", encoding="utf-8") if do_rot180 else None
    rc2_f = (RAW_DIR / f"stage1_qwen3_r47_{k}_tok768_rotcons2_{sname}.jsonl").open("w", encoding="utf-8") if do_rot180 else None

    try:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            w_img, h_img = float(rgb.width), float(rgb.height)

            is_six = (c["task"] == "six_class")
            gcfg = gen_six if is_six else gen_single
            max_tok = int(gcfg.max_new_tokens)

            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_vlm_pass_any_res(
                model, processor, rgb, c["prompt"], eos_set, gcfg, require_576=True
            )
            g0_in = [b for b in g0_boxes if is_six or b["label"] == c["task"]]
            unauth0 = [] if is_six else [b for b in g0_boxes if b["label"] != c["task"]]

            if is_six:
                fast_final = dedup_same_label(g0_in, dedup_iou)
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            elif len(g0_in) == 0:
                fast_final = []
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            else:
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_vlm_pass_any_res(
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gcfg, require_576=True
                )
                g1_in = [b for b in g1_boxes if b["label"] == c["task"]]
                unauth_fast = unauth0 + [b for b in g1_boxes if b["label"] != c["task"]]
                views = [
                    {"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]}
                    for b in g0_in if _valid_box_wh([float(v) for v in b["bbox_xyxy"]], w_img, h_img)
                ]
                for b in _unrotate_180_boxes(g1_in, w_img, h_img):
                    views.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": b["bbox_xyxy"]})
                fast_final = fuse_distinct_views(views, cons_iou, min_votes=min_votes, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                fast_toks, fast_trunc, fast_wall = g0_toks + g1_toks, g0_trunc or g1_trunc, g0_wall + g1_wall

            fc_row = _make_row(f"{k}_tok768_fc85", sname, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            fc_f.write(json.dumps(fc_row, ensure_ascii=False, allow_nan=False) + "\n")
            fc_f.flush()

            if do_rot180 and r180_f is not None and rc2_f is not None:
                if is_six:
                    s1_boxes, s1_raw, s1_toks, s1_eos, s1_trunc, s1_vis, s1_wall, s1_pstat, s1_degen = run_vlm_pass_any_res(
                        model, processor, rgb.rotate(180), c["prompt"], eos_set, gen_six, require_576=True
                    )
                    s1_mapped = dedup_same_label(_unrotate_180_boxes(s1_boxes, w_img, h_img), dedup_iou)
                    r180_row = _make_row(f"{k}_tok768_rot180view", sname, c, max_tok, s1_vis, s1_raw, s1_eos, s1_pstat, s1_degen, s1_mapped, [], s1_toks, s1_trunc, s1_wall)

                    v2 = [{"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]} for b in fast_final]
                    for b in s1_mapped:
                        v2.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
                    rc2_boxes = fuse_distinct_views(v2, 0.45, min_votes=2, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                    rc2_row = _make_row(f"{k}_tok768_rotcons2", sname, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, rc2_boxes, [], fast_toks + s1_toks, fast_trunc or s1_trunc, fast_wall + s1_wall)
                else:
                    r180_row = copy.deepcopy(fc_row)
                    r180_row["target"] = f"{k}_tok768_rot180view"
                    rc2_row = copy.deepcopy(fc_row)
                    rc2_row["target"] = f"{k}_tok768_rotcons2"

                r180_f.write(json.dumps(r180_row, ensure_ascii=False, allow_nan=False) + "\n")
                r180_f.flush()
                rc2_f.write(json.dumps(rc2_row, ensure_ascii=False, allow_nan=False) + "\n")
                rc2_f.flush()

            print(f"QWEN3_R47_{k}_{sname} {c['case_id']} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)
    finally:
        fc_f.close()
        if r180_f is not None:
            r180_f.close()
        if rc2_f is not None:
            rc2_f.close()


def do_infer(targets_csv: str, do_rot180: bool) -> None:
    proto = json.loads(R47_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_tok768_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    keys = [t.strip() for t in targets_csv.split(",") if t.strip()]
    allowed = {"r38A", "r38B"} if do_rot180 else {"r28A", "r23"}
    for k in keys:
        assert k in allowed, f"Key {k} not allowed for do_rot180={do_rot180}"

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]

    for k in keys:
        ckpt = proto["ckpts"][k]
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
        gen_six = GenerationConfig(
            max_new_tokens=int(fparams["six_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        gen_single = GenerationConfig(
            max_new_tokens=int(fparams["single_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )

        _run_suite(model, processor, fics_cases, k, "fics_dev6", eos_set, gen_six, gen_single, fparams, do_rot180)
        _run_suite(model, processor, nat6_cases, k, "nat6", eos_set, gen_six, gen_single, fparams, do_rot180)

        del model, base_model
        torch.cuda.empty_cache()
        print(f"QWEN3_R47_INFER_{k}_OK", flush=True)


def _load_rows(p: pathlib.Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def do_ensemble() -> None:
    proto = json.loads(R47_PROTO.read_text(encoding="utf-8"))
    ep = proto["ensemble_params"]
    cl_iou = float(ep["cluster_iou"])
    nms_same = float(ep["nms_same_iou"])
    nms_cross = float(ep["nms_cross_iou"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for sname in ("fics_dev6", "nat6"):
        sources: Dict[str, List[Dict[str, Any]]] = {}
        for k in ("r22", "r27", "r43A"):
            info = proto["r43_inputs"][f"{k}_{sname}"]
            p = pathlib.Path(info["path"])
            assert sha256_file(p) == info["sha256"]
            sources[k] = _load_rows(p)
        for k in ("r23", "r28A", "r38A", "r38B"):
            sources[f"{k}_0"] = _load_rows(RAW_DIR / f"stage1_qwen3_r47_{k}_tok768_fc85_{sname}.jsonl")
        for k in ("r38A", "r38B"):
            sources[f"{k}_180"] = _load_rows(RAW_DIR / f"stage1_qwen3_r47_{k}_tok768_rot180view_{sname}.jsonl")

        for ename, ecfg in proto["ensembles"].items():
            out_p = RAW_DIR / f"stage1_qwen3_r47_{ename}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for idx in range(len(sources["r22"])):
                    base_r = copy.deepcopy(sources["r22"][idx])
                    is_six = (base_r["task"] == "six_class")
                    m_keys = ecfg["six_members"] if is_six else ecfg["single_members"]
                    mv = int(ecfg["min_votes"]) if is_six else int(ecfg["single_min_votes"])

                    views = []
                    for vid, mk in enumerate(m_keys):
                        r = sources[mk][idx]
                        assert r["case_id"] == base_r["case_id"]
                        for b in r["predictions_in_scope"]:
                            views.append({"view_id": vid, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})

                    fused = fuse_distinct_views(views, cl_iou, min_votes=mv, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                    base_r["target"] = ename
                    base_r["predictions_in_scope"] = fused
                    base_r["duplicate_count"] = count_duplicates(fused)
                    base_r["explicit_empty"] = bool(len(fused) == 0)
                    f.write(json.dumps(base_r, ensure_ascii=False, allow_nan=False) + "\n")

    print("R47_ENSEMBLE_ALL_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer_rot180", "infer_upright", "ensemble"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "infer_rot180":
        do_infer(args.arg, do_rot180=True)
    elif args.cmd == "infer_upright":
        do_infer(args.arg, do_rot180=False)
    else:
        do_ensemble()


if __name__ == "__main__":
    main()
