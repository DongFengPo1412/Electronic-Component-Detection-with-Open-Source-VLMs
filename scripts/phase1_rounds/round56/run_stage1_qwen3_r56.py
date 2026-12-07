"""Phase 1 Round 56: Dual-Scale Macro Visual Prompting (1.8x/56px) + 6-Verifier Fusion."""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R56_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round56-20261129\phase1_round56_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round56-20261129")
RAW_DIR = CACHE_DIR / "raw"

CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def do_score_macro_tta4() -> None:
    proto = json.loads(R56_PROTO.read_text(encoding="utf-8"))
    mp = proto["macro_crop_params"]
    tiny_boxes = json.loads(pathlib.Path(proto["tiny_boxes_file"]).read_text(encoding="utf-8"))["boxes"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    t0 = time.perf_counter()

    ver_names = [
        "armA_r49_cropver_llm", "armB_r49_cropver_vis_llm",
        "armA_r52_ver2_vis_s52", "armB_r52_ver2_vis_s53",
        "armA_r55_ver3_vis_s56", "armB_r55_ver3_vis_s57",
    ]
    per_ver_r0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_ver_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for vname in ver_names:
        ckpt = proto["verifiers"][vname]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        vr0, vt4 = {}, {}
        for i, item in enumerate(tiny_boxes, start=1):
            rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                crop = render_r49_crop(
                    im, bb, out_size=int(mp["out_size"]),
                    context_scale=float(mp["context_scale"]), min_crop_side=float(mp["min_crop_side"]), rot_k=rot_k
                )
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 64
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            vr0[rk] = probs_list[0]
            vt4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 250 == 0 or i == len(tiny_boxes):
                print(f"[R56_MACRO_{vname}] {i}/{len(tiny_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        per_ver_r0[vname] = vr0
        per_ver_t4[vname] = vt4
        del model, base_model
        torch.cuda.empty_cache()

    scores_out: Dict[str, Any] = {}
    for item in tiny_boxes:
        rk = item["key"]
        def _avg2(src: Dict[str, Dict[str, Dict[str, float]]], k1: str, k2: str) -> Dict[str, float]:
            return {cn: round(0.5 * (src[k1][rk][cn] + src[k2][rk][cn]), 5) for cn in CLASS_NAMES}
        scores_out[rk] = {
            "r49_rot0": _avg2(per_ver_r0, "armA_r49_cropver_llm", "armB_r49_cropver_vis_llm"),
            "r49_tta4": _avg2(per_ver_t4, "armA_r49_cropver_llm", "armB_r49_cropver_vis_llm"),
            "r52_rot0": _avg2(per_ver_r0, "armA_r52_ver2_vis_s52", "armB_r52_ver2_vis_s53"),
            "r52_tta4": _avg2(per_ver_t4, "armA_r52_ver2_vis_s52", "armB_r52_ver2_vis_s53"),
            "r55_rot0": _avg2(per_ver_r0, "armA_r55_ver3_vis_s56", "armB_r55_ver3_vis_s57"),
            "r55_tta4": _avg2(per_ver_t4, "armA_r55_ver3_vis_s56", "armB_r55_ver3_vis_s57"),
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r56_macro_ver6_tta4.json"
    out_p.write_text(json.dumps({"unique_tiny": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R56_MACRO_TTA4_OK unique_tiny={len(scores_out)} wall_s={wall_s}", flush=True)


def _greedy_nms_scored(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in ordered:
        bb = c["bbox_xyxy"]
        if any((_iou(bb, k["bbox_xyxy"]) >= (same_iou if c["label"] == k["label"] else cross_iou)) for k in kept):
            continue
        kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in bb]})
    return kept


def _wbf_scored(cands: List[Dict[str, Any]], wbf_iou: float, same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    clusters: List[Dict[str, Any]] = []
    for c in ordered:
        bb, lbl, sc = c["bbox_xyxy"], c["label"], float(c["score"])
        best_i, best_idx = 0.0, -1
        for idx, cl in enumerate(clusters):
            if cl["label"] != lbl:
                continue
            iv = _iou(bb, cl["mean_bb"])
            if iv >= wbf_iou and iv > best_i:
                best_i, best_idx = iv, idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["boxes"].append((bb, sc))
            tot_w = sum(w for _, w in cl["boxes"])
            cl["mean_bb"] = [sum(b[j] * w for b, w in cl["boxes"]) / tot_w for j in range(4)]
            cl["max_s"] = max(cl["max_s"], sc)
        else:
            clusters.append({"label": lbl, "boxes": [(bb, sc)], "mean_bb": list(bb), "max_s": sc})

    fused_cands = [
        {"label": cl["label"], "bbox_xyxy": cl["mean_bb"], "score": cl["max_s"] + 0.02 * min(3, len(cl["boxes"]) - 1)}
        for cl in clusters
    ]
    return _greedy_nms_scored(fused_cands, same_iou, cross_iou)


def _fuse_refiner_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_apply_stage2() -> None:
    proto = json.loads(R56_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    wbf_iou = float(proto["nms_params"]["wbf_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    u8 = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(proto["cached_files"]["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seen = set()
    for src, lst in (("u8", u8), ("z", zn)):
        for c in lst:
            if c["key"] in seen:
                continue
            seen.add(c["key"])
            cc = dict(c)
            cc["src"] = src
            by_sc.setdefault((c["suite"], c["case_id"]), []).append(cc)

    r50_u8_p1a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p1b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    r54_p1a = json.loads(pathlib.Path(proto["cached_files"]["r54_armA_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p1b = json.loads(pathlib.Path(proto["cached_files"]["r54_armB_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2a = json.loads(pathlib.Path(proto["cached_files"]["r54_armA_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2b = json.loads(pathlib.Path(proto["cached_files"]["r54_armB_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    macro_ver = json.loads((RAW_DIR / "stage1_qwen3_r56_macro_ver6_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _std_triplet(rk: str) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        p55 = r55_ver[rk]["tta4"]["probs"]
        if rk in r54_ver:
            p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
        elif rk in z_ver:
            p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
        else:
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
        return p49, p52, p55

    def _score_box(rk: str, scale_mode: str, ver_mode: str) -> Dict[str, Any]:
        s49, s52, s55 = _std_triplet(rk)
        if scale_mode != "std" and rk in macro_ver:
            mrec = macro_ver[rk]
            m49, m52, m55 = mrec["r49_tta4"], mrec["r52_tta4"], mrec["r55_tta4"]
            if scale_mode == "macro":
                p49, p52, p55 = m49, m52, m55
            else:  # dual50
                p49 = {cn: 0.5 * (s49[cn] + m49[cn]) for cn in CLASS_NAMES}
                p52 = {cn: 0.5 * (s52[cn] + m52[cn]) for cn in CLASS_NAMES}
                p55 = {cn: 0.5 * (s55[cn] + m55[cn]) for cn in CLASS_NAMES}
        else:
            p49, p52, p55 = s49, s52, s55

        if ver_mode == "ens6":
            pm = {cn: (p49[cn] + p52[cn] + p55[cn]) / 3.0 for cn in CLASS_NAMES}
        elif ver_mode == "ens6bal":
            pm = {cn: 0.375 * p49[cn] + 0.375 * p52[cn] + 0.250 * p55[cn] for cn in CLASS_NAMES}
        elif ver_mode == "ens4":
            pm = {cn: 0.50 * p49[cn] + 0.50 * p52[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    def _get_p2_boxes(c: Dict[str, Any]) -> List[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        out: List[List[float]] = []
        if c["src"] == "u8":
            r50_1 = _fuse_refiner_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = None
            if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou:
                r1k = _box_key(sname, cid, r50_1)
                r50_2 = _fuse_refiner_pair(r50_u8_p2a[r1k]["refined_bbox_xyxy"], r50_u8_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
        else:
            r50_1 = _fuse_refiner_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = None
            if r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou:
                r1k = _box_key(sname, cid, r50_1)
                r50_2 = _fuse_refiner_pair(r50_z_p2a[r1k]["refined_bbox_xyxy"], r50_z_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
        r54_1 = _fuse_refiner_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r54_2 = None
        if r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < p2_shift_iou:
            r1k = _box_key(sname, cid, r54_1)
            r54_2 = _fuse_refiner_pair(r54_p2a[r1k]["refined_bbox_xyxy"], r54_p2b[r1k]["refined_bbox_xyxy"], agree_iou)

        for b in (r50_2 if r50_2 is not None else r50_1, r54_2 if r54_2 is not None else r54_1):
            if b is not None and b not in out:
                out.append(b)
        return out

    # (tname, scale_mode, ver_mode, scope, fusion, u8_th, z_th)
    configs = [
        ("r56_std_ens6_u8_p48", "std", "ens6", "u8", "nms", 0.48, 0.48),
        ("r56_std_ens6_u10_p48_a65", "std", "ens6", "u10", "nms", 0.48, 0.65),
        ("r56_std_ens6bal_u10_a65", "std", "ens6bal", "u10", "nms", 0.50, 0.65),
        ("r56_macro_only_ens6_u10_p50", "macro", "ens6", "u10", "nms", 0.50, 0.65),
        ("r56_dual50_ens6_u8_p55", "dual50", "ens6", "u8", "nms", 0.55, 0.55),
        ("r56_dual50_ens6_u8_p48", "dual50", "ens6", "u8", "nms", 0.48, 0.48),
        ("r56_dual50_ens6_u10_a70", "dual50", "ens6", "u10", "nms", 0.55, 0.70),
        ("r56_dual50_ens6_u10_p48_a65", "dual50", "ens6", "u10", "nms", 0.48, 0.65),
        ("r56_dual50_ens6bal_u8_p50", "dual50", "ens6bal", "u8", "nms", 0.50, 0.50),
        ("r56_dual50_ens6bal_u10_p50", "dual50", "ens6bal", "u10", "nms", 0.50, 0.65),
        ("r56_dual50_ens4_u10_p50", "dual50", "ens4", "u10", "nms", 0.50, 0.65),
        ("r56_dual50_ens6bal_wbf_p50", "dual50", "ens6bal", "u10", "wbf", 0.50, 0.65),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, scale_m, ver_m, scope, fusion, u8_th, z_th in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r56_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for ln in tmpl_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = copy.deepcopy(json.loads(ln))
                    row["target"] = tname
                    if row["task"] == "six_class":
                        cid = row["case_id"]
                        scored_cands: List[Dict[str, Any]] = []
                        for c in by_sc.get((sname, cid), []):
                            if scope == "u8" and c["src"] != "u8":
                                continue
                            th = u8_th if c["src"] == "u8" else z_th
                            for bb in _get_p2_boxes(c):
                                sc = _score_box(_box_key(sname, cid, bb), scale_m, ver_m)
                                if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})

                        fused = _wbf_scored(scored_cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R56_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score_macro_tta4", "apply_stage2"))
    args = ap.parse_args()
    if args.cmd == "score_macro_tta4":
        do_score_macro_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
