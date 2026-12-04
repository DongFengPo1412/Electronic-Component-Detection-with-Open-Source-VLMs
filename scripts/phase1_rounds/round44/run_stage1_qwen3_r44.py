"""Phase 1 Round 44: Multi-Objective 6-Adapter @768 Consensus + 4-Suite Benchmark."""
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
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R44_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round44-20261129\phase1_round44_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129")
RAW_DIR = CACHE_DIR / "raw"

TARGET_TO_CKPT = {
    "r22_tok768_fc85": "r22",
    "r27_tok768_fc85": "r27",
    "r43A_tok768_fc85": "r43A",
    "r35B128_tok768_fc85": "r35B128",
    "r41B_tok768_fc85": "r41B",
    "r42A_tok768_fc85": "r42A",
}


def _run_suite_tok768(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    target_name: str,
    suite_name: str,
    eos_set: set,
    gen_six: GenerationConfig,
    gen_single: GenerationConfig,
    fparams: Dict[str, Any],
    require_576: bool = True,
) -> None:
    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])

    out_p = RAW_DIR / f"stage1_qwen3_r44_{target_name}_{suite_name}.jsonl"
    torch.cuda.reset_peak_memory_stats(0)
    with out_p.open("w", encoding="utf-8") as f:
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
                model, processor, rgb, c["prompt"], eos_set, gcfg, require_576=require_576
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
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gcfg, require_576=require_576
                )
                g1_in = [b for b in g1_boxes if b["label"] == c["task"]]
                unauth_fast = unauth0 + [b for b in g1_boxes if b["label"] != c["task"]]
                views = [
                    {"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]}
                    for b in g0_in if _valid_box_wh([float(v) for v in b["bbox_xyxy"]], w_img, h_img)
                ]
                for b in g1_in:
                    x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
                    bb = [max(0.0, min(w_img, w_img - x2)), max(0.0, min(h_img, h_img - y2)),
                          max(0.0, min(w_img, w_img - x1)), max(0.0, min(h_img, h_img - y1))]
                    if _valid_box_wh(bb, w_img, h_img):
                        views.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})
                fast_final = fuse_distinct_views(views, cons_iou, min_votes=min_votes, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                fast_toks, fast_trunc, fast_wall = g0_toks + g1_toks, g0_trunc or g1_trunc, g0_wall + g1_wall

            row = _make_row(target_name, suite_name, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(f"QWEN3_R44_{target_name}_{suite_name} {c['case_id']} tok={fast_toks} trunc={fast_trunc} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)


def _infer_targets(targets_csv: str, mode: str) -> None:
    proto = json.loads(R44_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_tok768_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    targets = [t.strip() for t in targets_csv.split(",") if t.strip()]
    if mode == "track1":
        allowed = {"r35B128_tok768_fc85", "r41B_tok768_fc85", "r42A_tok768_fc85"}
        suites = [
            ("fics_dev6", json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"], True),
            ("nat6", json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"], True),
        ]
    else:
        allowed = {"r22_tok768_fc85", "r27_tok768_fc85", "r43A_tok768_fc85", "r35B128_tok768_fc85", "r41B_tok768_fc85"}
        suites = [
            ("fpic_extra6", json.loads((R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"], True),
            ("phone2", json.loads((R18_CACHE / "qwen3_r18_phone2_inputs_only.json").read_text(encoding="utf-8"))["cases"], False),
        ]
    for t in targets:
        assert t in allowed, f"Target {t} not allowed for mode={mode}"

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    for t in targets:
        ckpt = proto["ckpts"][TARGET_TO_CKPT[t]]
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

        for sname, cases, req576 in suites:
            _run_suite_tok768(model, processor, cases, t, sname, eos_set, gen_six, gen_single, fparams, require_576=req576)

        del model, base_model
        torch.cuda.empty_cache()
        print(f"QWEN3_R44_INFER_{mode.upper()}_{t}_OK", flush=True)


def _build_ensemble(ename: str, ecfg: Dict[str, Any], suite: str, proto: Dict[str, Any], use_r43_for_track1: bool) -> None:
    paths = []
    for m in ecfg["members"]:
        key = f"{m}_{suite}"
        if use_r43_for_track1 and key in proto["r43_track1_inputs"]:
            info = proto["r43_track1_inputs"][key]
            p = pathlib.Path(info["path"])
            assert sha256_file(p) == info["sha256"], f"R43 SHA mismatch: {key}"
            paths.append(p)
        else:
            p = RAW_DIR / f"stage1_qwen3_r44_{m}_{suite}.jsonl"
            assert p.exists(), f"Missing R44 member file: {p}"
            paths.append(p)

    member_rows = [[json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] for p in paths]
    out_p = RAW_DIR / f"stage1_qwen3_r44_{ename}_{suite}.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for row_idx in range(len(member_rows[0])):
            base_r = copy.deepcopy(member_rows[0][row_idx])
            views = []
            for vid, m_list in enumerate(member_rows):
                r = m_list[row_idx]
                assert r["case_id"] == base_r["case_id"]
                for b in r["predictions_in_scope"]:
                    views.append({"view_id": vid, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
            fused = fuse_distinct_views(
                views, float(ecfg["cluster_iou"]), min_votes=int(ecfg["min_votes"]),
                prefer_tiles=False, nms_same_iou=float(ecfg["nms_same_iou"]), nms_cross_iou=float(ecfg["nms_cross_iou"])
            )
            base_r["target"] = ename
            base_r["predictions_in_scope"] = fused
            base_r["duplicate_count"] = count_duplicates(fused)
            base_r["explicit_empty"] = bool(len(fused) == 0)
            f.write(json.dumps(base_r, ensure_ascii=False, allow_nan=False) + "\n")


def do_ensemble() -> None:
    proto = json.loads(R44_PROTO.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ename, ecfg in proto["track1_ensembles"].items():
        for suite in ("fics_dev6", "nat6"):
            _build_ensemble(ename, ecfg, suite, proto, use_r43_for_track1=True)
    for ename, ecfg in proto["ext_ensembles"].items():
        for suite in ("fpic_extra6", "phone2"):
            _build_ensemble(ename, ecfg, suite, proto, use_r43_for_track1=False)
    print("R44_ENSEMBLE_ALL_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer_track1", "infer_ext", "ensemble"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "infer_track1":
        _infer_targets(args.arg, "track1")
    elif args.cmd == "infer_ext":
        _infer_targets(args.arg, "ext")
    else:
        do_ensemble()


if __name__ == "__main__":
    main()
