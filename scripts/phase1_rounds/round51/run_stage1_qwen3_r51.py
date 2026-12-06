"""Phase 1 Round 51: High-Recall union8 + Refiner-Drop Fallback + 2-Pass Refiner + 4-Rotation Verifier TTA."""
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
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import render_refiner_crop  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    check_dual_vram_gate,
    count_duplicates,
)
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R51_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round51-20261129\phase1_round51_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129")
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
R49_CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
R49_CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}

ARM_A_REF = "armA_r50_refiner_vis_s50"
ARM_B_REF = "armB_r50_refiner_vis_s51"


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def _get_img(img_cache: Dict[str, Image.Image], ip: str) -> Image.Image:
    if ip not in img_cache:
        with Image.open(ip) as im:
            img_cache[ip] = im.convert("RGB")
    return img_cache[ip]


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


def _load_verifier(ckpt: Dict[str, str]):
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()
    return base_model, model


def _verifier_batch_probs(
    model: PeftModel,
    processor: AutoProcessor,
    crops: List[Image.Image],
    tok_ids: torch.Tensor,
) -> List[Dict[str, float]]:
    msgs_list = [
        [{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": R49_CROP_PROMPT}]}]
        for c in crops
    ]
    txts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
    inputs = processor(text=txts, images=crops, padding=True, return_tensors="pt").to("cuda:0")
    assert int(inputs["pixel_values"].shape[0] // 4) == 64 * len(crops)
    with torch.inference_mode():
        logits = model(**inputs).logits[:, -1, tok_ids].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
    del inputs, logits
    return [{c: float(pv) for c, pv in zip(R49_CLASS_NAMES, row)} for row in probs]


def do_score_orig() -> None:
    proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    cands = json.loads(pathlib.Path(proto["candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

    items: List[Tuple[str, Image.Image]] = []
    for c in cands:
        im = _get_img(img_cache, ip_map[(c["suite"], c["case_id"])])
        crop = render_r49_crop(
            im, c["bbox_xyxy"], out_size=int(cp["out_size"]),
            context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0
        )
        items.append((c["key"], crop))

    t0 = time.perf_counter()
    scores_by_arm: Dict[str, Dict[str, Dict[str, float]]] = {}
    bs_used = 4

    for arm_name, ckpt in proto["r49_verifiers"].items():
        base_model, model = _load_verifier(ckpt)
        tok_ids = torch.tensor(R49_CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

        # Parity check on first 4 crops
        first4 = [cr for _, cr in items[:4]]
        try:
            p_b4 = _verifier_batch_probs(model, processor, first4, tok_ids)
            p_b1 = [_verifier_batch_probs(model, processor, [cr], tok_ids)[0] for cr in first4]
            max_diff = max(abs(p_b4[i][cn] - p_b1[i][cn]) for i in range(len(first4)) for cn in R49_CLASS_NAMES)
            if max_diff >= 1e-2:
                print(f"[SCORE_ORIG_{arm_name}] parity diff={max_diff:.5f} >= 1e-2, fallback to bs=1", flush=True)
                bs_used = 1
            else:
                print(f"[SCORE_ORIG_{arm_name}] bs=4 parity PASS max_diff={max_diff:.6f}", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs_used = 1
            print(f"[SCORE_ORIG_{arm_name}] bs=4 OOM on parity check, fallback to bs=1", flush=True)

        arm_sc: Dict[str, Dict[str, float]] = {}
        idx = 0
        while idx < len(items):
            batch = items[idx: idx + bs_used]
            try:
                res = _verifier_batch_probs(model, processor, [cr for _, cr in batch], tok_ids)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs_used = 1
                res = [_verifier_batch_probs(model, processor, [cr], tok_ids)[0] for _, cr in batch]
            for (k, _), pm in zip(batch, res):
                arm_sc[k] = {cn: round(pm[cn], 5) for cn in R49_CLASS_NAMES}
            idx += len(batch)
            if idx % 400 == 0 or idx == len(items):
                print(f"[SCORE_ORIG_{arm_name}] {idx}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        scores_by_arm[arm_name] = arm_sc
        del model, base_model
        torch.cuda.empty_cache()

    ens2: Dict[str, Any] = {}
    a_sc = scores_by_arm["armA_r49_cropver_llm"]
    b_sc = scores_by_arm["armB_r49_cropver_vis_llm"]
    for k, _ in items:
        pm = {cn: round(0.5 * (a_sc[k][cn] + b_sc[k][cn]), 5) for cn in R49_CLASS_NAMES}
        best_c = max(R49_CLASS_NAMES, key=lambda cn: pm[cn])
        ens2[k] = {"probs": pm, "best_cls": best_c, "best_p": pm[best_c]}

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r51_r49ver_on_orig.json"
    out_p.write_text(json.dumps({"unique_boxes": len(ens2), "bs_used": bs_used, "wall_seconds": wall_s, "scores": ens2}), encoding="utf-8")
    print(f"QWEN3_R51_SCORE_ORIG_OK unique_boxes={len(ens2)} bs_used={bs_used} wall_s={wall_s}", flush=True)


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

    # Prepare crops + metas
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
            print(f"[{tag}_{arm}] bs=4 OOM on parity check, fallback to bs=1", flush=True)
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
        if idx % 250 == 0 or idx >= len(prepared):
            print(f"[{tag}_{arm}] {idx}/{len(prepared)} valid={valid_refined} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    del model, base_model
    torch.cuda.empty_cache()
    return refined, valid_refined, bs_used, wall_s


def _fuse_refiner_pair(
    ba: Optional[List[float]],
    bb: Optional[List[float]],
    agree_iou: float,
) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def do_refine_p1(arm: str) -> None:
    proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["r50_refiners"], f"Unknown refiner arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    cands = json.loads(pathlib.Path(proto["candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    items = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"]) for c in cands]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(
        arm, proto["r50_refiners"][arm], items, proto["crop_params"], "REFINE_P1"
    )
    out_p = RAW_DIR / f"stage1_qwen3_r51_{arm}_p1_refined.json"
    out_p.write_text(json.dumps({
        "arm": arm, "unique_boxes": len(refined), "valid_refined": valid_refined,
        "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined,
    }), encoding="utf-8")
    print(f"QWEN3_R51_REFINE_P1_{arm.upper()}_OK unique_boxes={len(refined)} valid_refined={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_refine_p2(arm: str) -> None:
    proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["r50_refiners"], f"Unknown refiner arm: {arm}"
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()

    cands = json.loads(pathlib.Path(proto["candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_A_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_B_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_p2: Dict[str, Tuple[str, str, List[float]]] = {}
    for c in cands:
        k = c["key"]
        ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            rk = _box_key(c["suite"], c["case_id"], ref1)
            if rk not in unique_p2:
                unique_p2[rk] = (c["suite"], c["case_id"], ref1)

    items = [(rk, sname, cid, bb) for rk, (sname, cid, bb) in unique_p2.items()]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(
        arm, proto["r50_refiners"][arm], items, proto["crop_params"], "REFINE_P2"
    )
    out_p = RAW_DIR / f"stage1_qwen3_r51_{arm}_p2_refined.json"
    out_p.write_text(json.dumps({
        "arm": arm, "unique_p2_in": len(refined), "valid_refined": valid_refined,
        "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined,
    }), encoding="utf-8")
    print(f"QWEN3_R51_REFINE_P2_{arm.upper()}_OK unique_p2_in={len(refined)} valid_refined={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_rescore_tta4() -> None:
    proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()

    cands = json.loads(pathlib.Path(proto["candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    orig_sc = json.loads((RAW_DIR / "stage1_qwen3_r51_r49ver_on_orig.json").read_text(encoding="utf-8"))["scores"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_A_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_B_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p2a = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_A_REF}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    p2b = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_B_REF}_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_boxes: Dict[str, Tuple[str, str, List[float]]] = {}
    def _add(sname: str, cid: str, bb: Optional[List[float]]) -> None:
        if bb is None:
            return
        rk = _box_key(sname, cid, bb)
        if rk not in unique_boxes:
            unique_boxes[rk] = (sname, cid, bb)

    for c in cands:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        ba, bb = p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"]
        ref1 = _fuse_refiner_pair(ba, bb, agree_iou)
        _add(sname, cid, ref1)
        if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
            _add(sname, cid, [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)])
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            r1k = _box_key(sname, cid, ref1)
            ref2 = _fuse_refiner_pair(p2a[r1k]["refined_bbox_xyxy"], p2b[r1k]["refined_bbox_xyxy"], agree_iou)
            _add(sname, cid, ref2)
        if ref1 is None and orig_sc[k]["best_cls"] != "none":
            _add(sname, cid, c["bbox_xyxy"])

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

    box_list = list(unique_boxes.items())
    t0 = time.perf_counter()
    arm_rot0: Dict[str, Dict[str, float]] = {}
    arm_tta4: Dict[str, Dict[str, float]] = {}
    # Store per arm
    per_arm_rot0: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_arm_tta4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm_name, ckpt in proto["r49_verifiers"].items():
        base_model, model = _load_verifier(ckpt)
        tok_ids = torch.tensor(R49_CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")
        use_bs4 = True
        a_r0: Dict[str, Dict[str, float]] = {}
        a_t4: Dict[str, Dict[str, float]] = {}

        for i, (rk, (sname, cid, bb)) in enumerate(box_list):
            im = _get_img(img_cache, ip_map[(sname, cid)])
            crops4 = [
                render_r49_crop(
                    im, bb, out_size=int(cp["out_size"]),
                    context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k
                )
                for rot_k in range(4)
            ]
            if i == 0:
                try:
                    p_b4 = _verifier_batch_probs(model, processor, crops4, tok_ids)
                    p_b1 = [_verifier_batch_probs(model, processor, [cr], tok_ids)[0] for cr in crops4]
                    max_diff = max(abs(p_b4[j][cn] - p_b1[j][cn]) for j in range(4) for cn in R49_CLASS_NAMES)
                    if max_diff >= 1e-2:
                        use_bs4 = False
                        print(f"[TTA4_{arm_name}] parity diff={max_diff:.5f} >= 1e-2, fallback to bs=1", flush=True)
                    else:
                        print(f"[TTA4_{arm_name}] bs=4 parity PASS max_diff={max_diff:.6f}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    use_bs4 = False
                    print(f"[TTA4_{arm_name}] bs=4 OOM on parity check, fallback to bs=1", flush=True)

            if use_bs4:
                try:
                    probs4 = _verifier_batch_probs(model, processor, crops4, tok_ids)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    use_bs4 = False
                    probs4 = [_verifier_batch_probs(model, processor, [cr], tok_ids)[0] for cr in crops4]
            else:
                probs4 = [_verifier_batch_probs(model, processor, [cr], tok_ids)[0] for cr in crops4]

            a_r0[rk] = {cn: probs4[0][cn] for cn in R49_CLASS_NAMES}
            a_t4[rk] = {cn: 0.25 * sum(probs4[j][cn] for j in range(4)) for cn in R49_CLASS_NAMES}
            if (i + 1) % 300 == 0 or (i + 1) == len(box_list):
                print(f"[TTA4_{arm_name}] {i+1}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        per_arm_rot0[arm_name] = a_r0
        per_arm_tta4[arm_name] = a_t4
        del model, base_model
        torch.cuda.empty_cache()

    a_name, b_name = "armA_r49_cropver_llm", "armB_r49_cropver_vis_llm"
    scores_out: Dict[str, Any] = {}
    for rk, _ in box_list:
        pm_r0 = {cn: round(0.5 * (per_arm_rot0[a_name][rk][cn] + per_arm_rot0[b_name][rk][cn]), 5) for cn in R49_CLASS_NAMES}
        pm_t4 = {cn: round(0.5 * (per_arm_tta4[a_name][rk][cn] + per_arm_tta4[b_name][rk][cn]), 5) for cn in R49_CLASS_NAMES}
        bc_r0 = max(R49_CLASS_NAMES, key=lambda cn: pm_r0[cn])
        bc_t4 = max(R49_CLASS_NAMES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {
            "rot0": {"probs": pm_r0, "best_cls": bc_r0, "best_p": pm_r0[bc_r0]},
            "tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]},
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / "stage1_qwen3_r51_r49ver_tta4.json"
    out_p.write_text(json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R51_RESCORE_TTA4_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    cands = json.loads(pathlib.Path(proto["candidates_file"]).read_text(encoding="utf-8"))["candidates"]
    orig_sc = json.loads((RAW_DIR / "stage1_qwen3_r51_r49ver_on_orig.json").read_text(encoding="utf-8"))["scores"]
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_A_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_B_REF}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p2a = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_A_REF}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    p2b = json.loads((RAW_DIR / f"stage1_qwen3_r51_{ARM_B_REF}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    tta_sc = json.loads((RAW_DIR / "stage1_qwen3_r51_r49ver_tta4.json").read_text(encoding="utf-8"))["scores"]

    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in cands:
        by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)

    # (target_name, filter_mode, geom_mode, score_mode, fb_min_votes, fb_thresh, min_prob)
    configs = [
        ("r51_u8_r49orig_only", "all", "orig", "orig_rot0", 0, 1.1, 0.0),
        ("r51_u8_p1_r49ver", "all", "p1_ens", "rot0", 0, 1.1, 0.0),
        ("r51_u8_p1_tta4", "all", "p1_ens", "tta4", 0, 1.1, 0.0),
        ("r51_u8_p1_agree_tta4", "all", "p1_agree", "tta4", 0, 1.1, 0.0),
        ("r51_u8_p1_fb60_tta4", "all", "p1_ens", "tta4", 2, 0.60, 0.0),
        ("r51_u8_p1_fb75_tta4", "all", "p1_ens", "tta4", 1, 0.75, 0.0),
        ("r51_u8_p2_tta4", "all", "p2_ens", "tta4", 0, 1.1, 0.0),
        ("r51_u8_p2_fb60_tta4", "all", "p2_ens", "tta4", 2, 0.60, 0.0),
        ("r51_u8v2_p1_tta4", "v2", "p1_ens", "tta4", 0, 1.1, 0.0),
        ("r51_u8v2_p2_fb60_tta4", "v2", "p2_ens", "tta4", 2, 0.60, 0.0),
        ("r51_u8q1v2_p2_fb60_tta4", "q1v2", "p2_ens", "tta4", 2, 0.60, 0.0),
        ("r51_u8_p1_tta4_p55", "all", "p1_ens", "tta4", 0, 1.1, 0.55),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, fmode, gmode, smode, fb_votes, fb_thresh, min_p in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r51_{tname}_{sname}.jsonl"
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
                            if fmode == "v2" and c["votes"] < 2:
                                continue
                            if fmode == "q1v2" and (c["quad_votes"] < 1 and c["votes"] < 2):
                                continue
                            k = c["key"]
                            if gmode == "orig":
                                sc = orig_sc[k]
                                if sc["best_cls"] != "none" and sc["best_p"] >= min_p:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": sc["best_p"]})
                                continue

                            ba, bb = p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"]
                            if gmode == "p1_agree":
                                chosen = [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)] if (ba is not None and bb is not None and _iou(ba, bb) >= agree_iou) else None
                            else:
                                ref1 = _fuse_refiner_pair(ba, bb, agree_iou)
                                if gmode == "p2_ens" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                                    r1k = _box_key(sname, cid, ref1)
                                    ref2 = _fuse_refiner_pair(p2a[r1k]["refined_bbox_xyxy"], p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                                    chosen = ref2 if ref2 is not None else ref1
                                else:
                                    chosen = ref1

                            if chosen is not None:
                                sc = tta_sc[_box_key(sname, cid, chosen)][smode]
                                if sc["best_cls"] != "none" and sc["best_p"] >= min_p:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": chosen, "score": sc["best_p"]})
                            elif fb_thresh <= 1.0 and c["votes"] >= fb_votes:
                                if k in tta_sc:
                                    osc = tta_sc[k]["tta4"]
                                    if osc["best_cls"] != "none" and osc["best_p"] >= fb_thresh:
                                        scored_cands.append({"label": osc["best_cls"], "bbox_xyxy": c["bbox_xyxy"], "score": osc["best_p"] * 0.90})

                        fused = _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R51_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score_orig", "refine_p1", "refine_p2", "rescore_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "score_orig":
        do_score_orig()
    elif args.cmd == "refine_p1":
        do_refine_p1(args.arg)
    elif args.cmd == "refine_p2":
        do_refine_p2(args.arg)
    elif args.cmd == "rescore_tta4":
        do_rescore_tta4()
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
