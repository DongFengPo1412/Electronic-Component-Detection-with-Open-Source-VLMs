"""Phase 1 Round 59: 8-View 4-Rot 384px Refiner TTA + R54->R58 Cascade + Vote-Aware Hierarchical Fusion."""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import re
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
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS, R57_SCRIPTS, R58_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import _rot_box_ccw90_1000  # noqa: E402
from build_phase1_round57_protocol import render_redbox_crop_384 as render_r57_crop  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, count_duplicates  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R59_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129\phase1_round59_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129")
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

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}

ARM_A_R58 = "armA_r58_ref384_vis_s60"
ARM_B_R58 = "armB_r58_ref384_vis_s61"


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, (p, key) in SUITE_INPUTS.items():
        obj = json.loads(p.read_text(encoding="utf-8"))
        for c in obj[key]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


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


def do_refine_tta(arm: str) -> None:
    proto = json.loads(R59_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["refiners_r58"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = proto["refiners_r58"][arm]
    cp = proto["crop_params"]

    anchors = json.loads(pathlib.Path(proto["active_anchors_file"]).read_text(encoding="utf-8"))["anchors"]
    tasks: List[Tuple[str, str, str, List[float], int]] = []
    for a in anchors:
        for rk in a["rots_to_run"]:
            tasks.append((a["key"], a["suite"], a["case_id"], a["anchor_bb"], int(rk)))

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
        assert int(inputs["pixel_values"].shape[0] // 4) == 144 * len(crops)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        res = [processor.decode(out_ids[j, in_len:].tolist(), skip_special_tokens=True) for j in range(len(crops))]
        del inputs, out_ids
        return res

    # Parity check: bs=4 -> bs=2 -> bs=1
    bs = 1
    if len(tasks) >= 4:
        pcrops = []
        for _, sname, cid, bb, rk in tasks[:4]:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, _, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rk, apply_photo_aug=False
            )
            pcrops.append(crop)
        b1 = [_gen_batch([c])[0] for c in pcrops]
        try:
            b4 = _gen_batch(pcrops)
            if b4 == b1:
                bs = 4
                print(f"[R59_TTA_{arm}] bs=4 parity=4/4 exact", flush=True)
            else:
                b2 = _gen_batch(pcrops[:2]) + _gen_batch(pcrops[2:4])
                if b2 == b1:
                    bs = 2
                    print(f"[R59_TTA_{arm}] bs=4 mismatch; bs=2 parity=4/4 exact", flush=True)
                else:
                    bs = 1
                    print(f"[R59_TTA_{arm}] bs=4/bs=2 parity mismatch -> fallback bs=1", flush=True)
        except Exception as exc:
            bs = 1
            print(f"[R59_TTA_{arm}] batch error ({exc}) -> fallback bs=1", flush=True)
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    by_cand: Dict[str, Dict[str, Any]] = {}
    valid_cnt, none_cnt = 0, 0

    for start in range(0, len(tasks), bs):
        chunk = tasks[start : start + bs]
        crops, metas = [], []
        for _, sname, cid, bb, rk in chunk:
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, meta, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rk, apply_photo_aug=False
            )
            crops.append(crop)
            metas.append(meta)

        try:
            raws = _gen_batch(crops)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs = 1
            raws = [_gen_batch([c])[0] for c in crops]

        for (k, sname, cid, _, rk), meta, raw in zip(chunk, metas, raws):
            lbl, box_1000 = _parse_refiner_json(raw)
            rbox: Optional[List[float]] = None
            if lbl in VALID_CLASSES and box_1000 is not None:
                unrot = _rot_box_ccw90_1000(box_1000, (4 - rk) % 4)
                rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[0] * meta["cw"] / 1000.0))
                ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[1] * meta["ch"] / 1000.0))
                rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[2] * meta["cw"] / 1000.0))
                ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[3] * meta["ch"] / 1000.0))
                if rx2 - rx1 >= 3.0 and ry2 - ry1 >= 3.0:
                    rbox = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]
                    valid_cnt += 1
            if rbox is None and lbl == "none":
                none_cnt += 1
            by_cand.setdefault(k, {})[str(rk)] = {"label": lbl, "bbox_xyxy": rbox, "raw": raw}

        done = min(len(tasks), start + bs)
        if done % 400 < bs or done == len(tasks):
            print(f"[R59_TTA_{arm}] {done}/{len(tasks)} valid={valid_cnt} none={none_cnt} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    del model, base_model
    torch.cuda.empty_cache()

    out_p = RAW_DIR / f"stage1_qwen3_r59_{arm}_tta_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "total_tasks": len(tasks), "valid": valid_cnt, "none": none_cnt, "wall_seconds": wall_s, "by_cand": by_cand}), encoding="utf-8")
    print(f"QWEN3_R59_REFINE_TTA_{arm.upper()}_OK tasks={len(tasks)} valid={valid_cnt} none={none_cnt} wall_s={wall_s}", flush=True)


def _fuse_multiview_boxes(boxes: List[List[float]], cluster_iou: float = 0.45) -> Tuple[Optional[List[float]], int, int]:
    if not boxes:
        return None, 0, 0
    best_cluster: List[int] = []
    best_score = (-1, -1.0)
    n = len(boxes)
    for i in range(n):
        c_idx = [j for j in range(n) if _iou(boxes[i], boxes[j]) >= cluster_iou]
        if len(c_idx) == 1:
            mean_iou = 1.0
        else:
            pair_ious = [_iou(boxes[a], boxes[b]) for p, a in enumerate(c_idx) for b in c_idx[p + 1:]]
            mean_iou = sum(pair_ious) / max(1, len(pair_ious))
        sc = (len(c_idx), mean_iou)
        if sc > best_score:
            best_score = sc
            best_cluster = c_idx
    cons_bb = [round(sum(boxes[j][d] for j in best_cluster) / len(best_cluster), 2) for d in range(4)]
    return cons_bb, len(best_cluster), n


def do_fuse_and_rescore() -> None:
    proto = json.loads(R59_PROTO.read_text(encoding="utf-8"))
    anchors = json.loads(pathlib.Path(proto["active_anchors_file"]).read_text(encoding="utf-8"))["anchors"]
    tta_a = json.loads((RAW_DIR / f"stage1_qwen3_r59_{ARM_A_R58}_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]
    tta_b = json.loads((RAW_DIR / f"stage1_qwen3_r59_{ARM_B_R58}_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]

    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]

    consensus_map: Dict[str, Any] = {}
    new_boxes: Dict[str, Tuple[str, str, List[float]]] = {}
    n_cons_valid = 0
    n_cascade_recovered = 0

    for a in anchors:
        k, sname, cid = a["key"], a["suite"], a["case_id"]
        boxes: List[List[float]] = list(a["rot0_boxes"])
        for tmap in (tta_a, tta_b):
            for rk_s, entry in tmap.get(k, {}).items():
                if entry["bbox_xyxy"] is not None:
                    boxes.append(entry["bbox_xyxy"])
        cons_bb, ref_votes, tot_valid = _fuse_multiview_boxes(boxes, cluster_iou=0.45)
        consensus_map[k] = {
            "cons_bb": cons_bb, "ref_votes": ref_votes, "total_valid": tot_valid,
            "kind": a["kind"], "suite": sname, "case_id": cid, "src": a["src"],
        }
        if cons_bb is not None:
            n_cons_valid += 1
            if a["kind"] == "cascade_256":
                n_cascade_recovered += 1
            rk = _box_key(sname, cid, cons_bb)
            if rk not in r57_ver and rk not in r58_ver and rk not in new_boxes:
                new_boxes[rk] = (sname, cid, cons_bb)

    cons_p = RAW_DIR / "stage1_qwen3_r59_tta8_consensus.json"
    cons_p.write_text(json.dumps({"active_total": len(anchors), "cons_valid": n_cons_valid, "cascade_recovered": n_cascade_recovered, "consensus": consensus_map}), encoding="utf-8")

    box_list = [(rk, *new_boxes[rk]) for rk in sorted(new_boxes.keys())]
    print(f"[R59_FUSE] cons_valid={n_cons_valid}/718 cascade_recovered={n_cascade_recovered}/163 unique_new_boxes={len(box_list)}", flush=True)

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    ver_specs = [
        ("r49A", proto["verifiers"]["armA_r49_cropver_llm"], 256),
        ("r49B", proto["verifiers"]["armB_r49_cropver_vis_llm"], 256),
        ("r52A", proto["verifiers"]["armA_r52_ver2_vis_s52"], 256),
        ("r52B", proto["verifiers"]["armB_r52_ver2_vis_s53"], 256),
        ("r55A", proto["verifiers"]["armA_r55_ver3_vis_s56"], 256),
        ("r55B", proto["verifiers"]["armB_r55_ver3_vis_s57"], 256),
        ("r57A", proto["verifiers"]["armA_r57_ver384_vis_s58"], 384),
        ("r57B", proto["verifiers"]["armB_r57_ver384_vis_s59"], 384),
    ]

    t0 = time.perf_counter()
    per_ver_t4: Dict[str, Dict[str, Dict[str, float]]] = {}
    for vname, ckpt, res in ver_specs:
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        exp_tok = 64 if res == 256 else 144
        vt4: Dict[str, Dict[str, float]] = {}
        for i, (rk, sname, cid, bb) in enumerate(box_list, start=1):
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                if res == 256:
                    crop = render_r49_crop(im, bb, out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=rot_k)
                else:
                    crop = render_r57_crop(im, bb, out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=rot_k, apply_aug=False)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": R49_CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == exp_tok
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            vt4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 250 == 0 or i == len(box_list):
                print(f"[R59_VER8_{vname}] {i}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_ver_t4[vname] = vt4
        del model, base_model
        torch.cuda.empty_cache()

    scores_out: Dict[str, Any] = {}
    for rk, _, _, _ in box_list:
        def _avg2(k1: str, k2: str) -> Dict[str, Any]:
            pm = {cn: round(0.5 * (per_ver_t4[k1][rk][cn] + per_ver_t4[k2][rk][cn]), 5) for cn in CLASS_NAMES}
            bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
            return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}
        scores_out[rk] = {
            "r49_tta4": _avg2("r49A", "r49B"),
            "r52_tta4": _avg2("r52A", "r52B"),
            "r55_tta4": _avg2("r55A", "r55B"),
            "r57_tta4": _avg2("r57A", "r57B"),
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r59_ver8_tta4.json"
    out_p.write_text(json.dumps({"unique_new_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R59_RESCORE_VER8_OK unique_new_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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


def do_apply_stage2() -> None:
    proto = json.loads(R59_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    wbf_iou = float(proto["nms_params"]["wbf_iou"])

    anchors = json.loads(pathlib.Path(proto["active_anchors_file"]).read_text(encoding="utf-8"))["anchors"]
    consensus = json.loads((RAW_DIR / "stage1_qwen3_r59_tta8_consensus.json").read_text(encoding="utf-8"))["consensus"]

    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for a in anchors:
        by_sc.setdefault((a["suite"], a["case_id"]), []).append(a)

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads((RAW_DIR / "stage1_qwen3_r59_ver8_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, ver_mode: str) -> Dict[str, Any]:
        if rk in r59_ver:
            rec = r59_ver[rk]
            p49, p52, p55, p57 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"]
        elif rk in r58_ver:
            rec = r58_ver[rk]
            p49, p52, p55, p57 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"]
        else:
            p57 = r57_ver[rk]["tta4"]["probs"]
            p55 = r55_ver[rk]["tta4"]["probs"]
            if rk in r54_ver:
                p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
            elif rk in z_ver:
                p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
            else:
                p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]

        if ver_mode == "ens8":
            pm = {cn: 0.25 * (p49[cn] + p52[cn] + p55[cn] + p57[cn]) for cn in CLASS_NAMES}
        elif ver_mode == "ens8hr":
            pm = {cn: 0.20 * p49[cn] + 0.25 * p52[cn] + 0.20 * p55[cn] + 0.35 * p57[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    # (tname, mode, ver_mode, scope, fusion, min_votes, u8_th, z_th)
    configs = [
        ("r59_tta8_v1_u8_ens8_p55", "tta8", "ens8", "u8", "nms", 1, 0.55, 0.55),
        ("r59_tta8_v1_u10_ens8_a70", "tta8", "ens8", "u10", "nms", 1, 0.55, 0.70),
        ("r59_tta8_v1_u10_ens8_p50_a65", "tta8", "ens8", "u10", "nms", 1, 0.50, 0.65),
        ("r59_tta8_v2_u8_ens8_p52", "tta8", "ens8", "u8", "nms", 2, 0.52, 0.52),
        ("r59_tta8_v2_u10_ens8_p52_a68", "tta8", "ens8", "u10", "nms", 2, 0.52, 0.68),
        ("r59_tta8_v3_u10_ens8_p48_a65", "tta8", "ens8", "u10", "nms", 3, 0.48, 0.65),
        ("r59_tta8_v2_u10_ens8hr_p52_a68", "tta8", "ens8hr", "u10", "nms", 2, 0.52, 0.68),
        ("r59_tta8_vgate_u8_ens8", "vgate", "ens8", "u8", "nms", 1, 0.0, 0.0),
        ("r59_tta8_vgate_u10_ens8", "vgate", "ens8", "u10", "nms", 1, 0.0, 0.12),
        ("r59_tta8_v2_u10_wbf_p52_a68", "tta8", "ens8", "u10", "wbf", 2, 0.52, 0.68),
        ("r59_hier_tta8_fb54_u8_p52", "hier", "ens8", "u8", "nms", 2, 0.52, 0.52),
        ("r59_hier_tta8_fb54_u10_p52_a68", "hier", "ens8", "u10", "nms", 2, 0.52, 0.68),
    ]

    def _vgate_th(votes: int, z_bump: float) -> float:
        if votes >= 5:
            base = 0.46
        elif votes >= 3:
            base = 0.52
        elif votes == 2:
            base = 0.60
        else:
            base = 0.72
        return base + z_bump

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, mode, ver_mode, scope, fusion, min_votes, u8_th, z_th in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for a in by_sc.get((sname, cid), []):
                        if scope == "u8" and a["src"] != "u8":
                            continue
                        cs = consensus[a["key"]]
                        cons_bb, votes = cs["cons_bb"], int(cs["ref_votes"])
                        if mode == "tta8":
                            if cons_bb is not None and votes >= min_votes:
                                th = u8_th if a["src"] == "u8" else z_th
                                sc = _score_box(_box_key(sname, cid, cons_bb), ver_mode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                    cands.append({"label": sc["best_cls"], "bbox_xyxy": cons_bb, "score": sc["best_p"]})
                        elif mode == "vgate":
                            if cons_bb is not None and votes >= 1:
                                th = _vgate_th(votes, 0.0 if a["src"] == "u8" else z_th)
                                sc = _score_box(_box_key(sname, cid, cons_bb), ver_mode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                    cands.append({"label": sc["best_cls"], "bbox_xyxy": cons_bb, "score": sc["best_p"]})
                        elif mode == "hier":
                            used_tta8 = False
                            if cons_bb is not None and votes >= min_votes:
                                th = u8_th if a["src"] == "u8" else z_th
                                sc = _score_box(_box_key(sname, cid, cons_bb), ver_mode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= th:
                                    cands.append({"label": sc["best_cls"], "bbox_xyxy": cons_bb, "score": sc["best_p"]})
                                    used_tta8 = True
                            if not used_tta8 and a["b54"] is not None:
                                fb_th = 0.62 if a["src"] == "u8" else 0.74
                                sc54 = _score_box(_box_key(sname, cid, a["b54"]), ver_mode)
                                if sc54["best_cls"] != "none" and sc54["best_p"] >= fb_th:
                                    cands.append({"label": sc54["best_cls"], "bbox_xyxy": a["b54"], "score": sc54["best_p"]})

                    kept = _wbf_scored(cands, wbf_iou, same_iou, cross_iou) if fusion == "wbf" else _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r59_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R59_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r59_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R59_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("refine_tta")
    sp.add_argument("--arm", required=True)
    sub.add_parser("fuse_and_rescore_ver8_tta4")
    sub.add_parser("apply_stage2")
    args = ap.parse_args()
    if args.cmd == "refine_tta":
        do_refine_tta(args.arm)
    elif args.cmd == "fuse_and_rescore_ver8_tta4":
        do_fuse_and_rescore()
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
