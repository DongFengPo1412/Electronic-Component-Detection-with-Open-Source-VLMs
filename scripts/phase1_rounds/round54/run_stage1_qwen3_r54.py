"""Phase 1 Round 54: Recall-First Refiner v2 + 4-Refiner x 4-Verifier Grand Pipeline."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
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

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from build_phase1_round49_protocol import render_redbox_crop as render_r49_crop  # noqa: E402
from build_phase1_round50_protocol import render_refiner_crop  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    count_duplicates,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r20 import compute_adapter_fro, load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R54_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round54-20261129\phase1_round54_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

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

ARM_A_R54 = "armA_r54_ref2_vis_s54"
ARM_B_R54 = "armB_r54_ref2_vis_s55"


def _split_vis_fro(w_p: pathlib.Path, scale: float = 2.0) -> float:
    sd = safetensors_load_file(str(w_p))
    vis_sq = 0.0
    for k, t_a in sd.items():
        if k.endswith(".lora_A.weight") and "visual" in k:
            k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[k_b].float() @ t_a.float()) * scale
            vis_sq += float((dw * dw).sum().item())
    return round(math.sqrt(vis_sq), 5)


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _parse_key(k: str) -> Tuple[str, str, List[float]]:
    sname, cid, coords = k.split("|", 2)
    return sname, cid, [float(v) for v in coords.split(",")]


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


def _load_union10(proto: Dict[str, Any]) -> List[Dict[str, Any]]:
    u8 = json.loads(pathlib.Path(proto["cached_files"]["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(proto["cached_files"]["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    out: List[Dict[str, Any]] = []
    seen = set()
    for c in u8:
        cc = dict(c)
        cc["src"] = "u8"
        if cc["key"] not in seen:
            seen.add(cc["key"])
            out.append(cc)
    for c in zn:
        cc = dict(c)
        cc["src"] = "z"
        if cc["key"] not in seen:
            seen.add(cc["key"])
            out.append(cc)
    return out


def do_train(arm: str) -> None:
    proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    arm_cfg = proto["arms"][arm]
    seed = int(arm_cfg["seed"])
    exp_vis = int(arm_cfg["expected_vis_modules"])
    ga = int(arm_cfg["grad_accum"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])

    records = json.loads(pathlib.Path(arm_cfg["manifest"]).read_text(encoding="utf-8"))["records"]
    assert len(records) == 1600 and len(records) % ga == 0
    total_updates = len(records) // ga  # 400

    check_dual_vram_gate()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=arm_cfg["target_modules"],
    ))
    model.enable_input_require_grads()

    def _vis_req_grad(m, inp, out):
        if m.training and isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out
    model.base_model.model.model.visual.patch_embed.register_forward_hook(_vis_req_grad)

    model.train()
    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=0.0)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    vis_nonzero_grads_step1 = 0
    saved_ckpts: Dict[str, Any] = {}

    for u in range(1, total_updates + 1):
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        for rec in records[(u - 1) * ga: u * ga]:
            enc = encode_qwen3_sft_sample(processor, rec["crop_path"], REFINER_PROMPT, rec["target_text"])
            assert enc["merged_visual_tokens"] == 64 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            labels = enc["labels"].to("cuda:0")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev)
                shift_logits = out.logits[:, :-1, :]
                del out
                shift_labels = labels[:, 1:]
                valid = shift_labels.ne(-100)
                sel_logits = shift_logits[valid].float()
                del shift_logits
                sel_labels = shift_labels[valid]
                raw_loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
                del sel_logits, sel_labels, shift_labels, valid

            lv = float(raw_loss.detach().item())
            assert math.isfinite(lv)
            loss = raw_loss / float(ga)
            del raw_loss
            loss.backward()
            mlosses.append(lv)
            del loss, dev, labels, enc
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(
                1 for _, p in vis_lora_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
            )
            assert vis_nonzero_grads_step1 >= exp_vis

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        if u in (80, 160, 240, 320, 400):
            print(f"[QWEN3_R54_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r54_{arm}_step400"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts["step_400"] = {
        "step": 400, "dir": str(ckpt_dir), "weights_file": str(w_p),
        "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
        "deltaW_fro": fro, "visual_deltaW_fro": vis_fro,
    }

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "seed": seed, "merged_visual_tokens": 64, "train_crops": len(records),
        "expected_vis_modules": exp_vis, "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts,
    }
    (RAW_DIR / f"stage1_qwen3_r54_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R54_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro400={fro} vis_fro={vis_fro}", flush=True)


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
        if idx % 300 == 0 or idx >= len(prepared):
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


def do_refine_p1(arm: str) -> None:
    proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"]
    check_dual_vram_gate()
    rec = json.loads((RAW_DIR / f"stage1_qwen3_r54_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_400"]

    u10 = _load_union10(proto)
    items = [(c["key"], c["suite"], c["case_id"], c["bbox_xyxy"]) for c in u10]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(arm, ckpt, items, proto["crop_params"], "R54_P1")
    out_p = RAW_DIR / f"stage1_qwen3_r54_{arm}_p1_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_boxes": len(refined), "valid_refined": valid_refined, "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R54_P1_{arm.upper()}_OK unique={len(refined)} valid={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_refine_p2(arm: str) -> None:
    proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()
    rec = json.loads((RAW_DIR / f"stage1_qwen3_r54_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_400"]

    u10 = _load_union10(proto)
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_A_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_B_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]

    unique_p2: Dict[str, Tuple[str, str, List[float]]] = {}
    for c in u10:
        k = c["key"]
        ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            rk = _box_key(c["suite"], c["case_id"], ref1)
            if rk not in unique_p2:
                unique_p2[rk] = (c["suite"], c["case_id"], ref1)

    items = [(rk, sname, cid, bb) for rk, (sname, cid, bb) in unique_p2.items()]
    refined, valid_refined, bs_used, wall_s = _run_refiner_on_items(arm, ckpt, items, proto["crop_params"], "R54_P2")
    out_p = RAW_DIR / f"stage1_qwen3_r54_{arm}_p2_refined.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_p2_in": len(refined), "valid_refined": valid_refined, "bs_used": bs_used, "wall_seconds": wall_s, "refined": refined}), encoding="utf-8")
    print(f"QWEN3_R54_P2_{arm.upper()}_OK unique_p2_in={len(refined)} valid={valid_refined} bs_used={bs_used} wall_s={wall_s}", flush=True)


def do_rescore_tta4() -> None:
    proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])
    check_dual_vram_gate()

    u10 = _load_union10(proto)
    p1a = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_A_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p1b = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_B_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    p2a = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_A_R54}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    p2b = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_B_R54}_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    already_cached = (set(u8_r49.keys()) & set(u8_r52.keys())) | set(z_ver.keys())

    unique_new: Dict[str, Tuple[str, str, List[float]]] = {}
    def _add_if_new(sname: str, cid: str, bb: Optional[List[float]]) -> None:
        if bb is None:
            return
        rk = _box_key(sname, cid, bb)
        if rk not in already_cached and rk not in unique_new:
            unique_new[rk] = (sname, cid, bb)

    for c in u10:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        ref1 = _fuse_refiner_pair(p1a[k]["refined_bbox_xyxy"], p1b[k]["refined_bbox_xyxy"], agree_iou)
        _add_if_new(sname, cid, ref1)
        if ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            r1k = _box_key(sname, cid, ref1)
            ref2 = _fuse_refiner_pair(p2a[r1k]["refined_bbox_xyxy"], p2b[r1k]["refined_bbox_xyxy"], agree_iou)
            _add_if_new(sname, cid, ref2)

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    box_list = list(unique_new.items())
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
            if i % 250 == 0 or i == len(box_list):
                print(f"[R54_VER4_{vname}] {i}/{len(box_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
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
    out_p = RAW_DIR / "stage1_qwen3_r54_ver4_tta4.json"
    out_p.write_text(json.dumps({"unique_new_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8")
    print(f"QWEN3_R54_RESCORE_TTA4_OK unique_new_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])
    agree_iou = float(proto["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(proto["nms_params"]["p2_shift_iou"])

    u10 = _load_union10(proto)
    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in u10:
        by_sc.setdefault((c["suite"], c["case_id"]), []).append(c)

    # R50 refinements
    r50_u8_p1a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p1b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2a = json.loads(pathlib.Path(proto["cached_files"]["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2b = json.loads(pathlib.Path(proto["cached_files"]["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2a = json.loads(pathlib.Path(proto["cached_files"]["r53_armA_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2b = json.loads(pathlib.Path(proto["cached_files"]["r53_armB_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    # R54 refinements
    r54_p1a = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_A_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r54_p1b = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_B_R54}_p1_refined.json").read_text(encoding="utf-8"))["refined"]
    r54_p2a = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_A_R54}_p2_refined.json").read_text(encoding="utf-8"))["refined"]
    r54_p2b = json.loads((RAW_DIR / f"stage1_qwen3_r54_{ARM_B_R54}_p2_refined.json").read_text(encoding="utf-8"))["refined"]

    # Score caches
    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads((RAW_DIR / "stage1_qwen3_r54_ver4_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_any(rk: str, smode: str) -> Dict[str, Any]:
        if rk in r54_ver:
            rec = r54_ver[rk]
            p49_r0, p52_r0 = rec["r49_rot0"]["probs"], rec["r52_rot0"]["probs"]
            p49_t4, p52_t4 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"]
        elif rk in z_ver:
            rec = z_ver[rk]
            p49_r0, p52_r0 = rec["r49_rot0"]["probs"], rec["r52_rot0"]["probs"]
            p49_t4, p52_t4 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"]
        else:
            p49_r0, p52_r0 = u8_r49[rk]["rot0"]["probs"], u8_r52[rk]["rot0"]["probs"]
            p49_t4, p52_t4 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]

        if smode == "ens4_5050_rot0":
            pm = {cn: 0.50 * p49_r0[cn] + 0.50 * p52_r0[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_5050_tta4":
            pm = {cn: 0.50 * p49_t4[cn] + 0.50 * p52_t4[cn] for cn in CLASS_NAMES}
        elif smode == "ens4_3565_tta4":
            pm = {cn: 0.35 * p49_t4[cn] + 0.65 * p52_t4[cn] for cn in CLASS_NAMES}
        else:
            raise ValueError(smode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    def _get_r50_box(c: Dict[str, Any], gmode: str) -> Optional[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        if c["src"] == "u8":
            ref1 = _fuse_refiner_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                r1k = _box_key(sname, cid, ref1)
                ref2 = _fuse_refiner_pair(r50_u8_p2a[r1k]["refined_bbox_xyxy"], r50_u8_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                return ref2 if ref2 is not None else ref1
            return ref1
        else:
            ref1 = _fuse_refiner_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
                r1k = _box_key(sname, cid, ref1)
                ref2 = _fuse_refiner_pair(r50_z_p2a[r1k]["refined_bbox_xyxy"], r50_z_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
                return ref2 if ref2 is not None else ref1
            return ref1

    def _get_r54_box(c: Dict[str, Any], gmode: str) -> Optional[List[float]]:
        k, sname, cid = c["key"], c["suite"], c["case_id"]
        ref1 = _fuse_refiner_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        if gmode == "p2" and ref1 is not None and _iou(c["bbox_xyxy"], ref1) < p2_shift_iou:
            r1k = _box_key(sname, cid, ref1)
            ref2 = _fuse_refiner_pair(r54_p2a[r1k]["refined_bbox_xyxy"], r54_p2b[r1k]["refined_bbox_xyxy"], agree_iou)
            return ref2 if ref2 is not None else ref1
        return ref1

    # (tname, pool_scope, ref_mode, gmode, smode, min_u8_p, min_z_p)
    configs = [
        ("r54_r50_u10_asym70", "u10", "r50", "p2", "ens4_5050_tta4", 0.55, 0.70),
        ("r54_ref2_u8_p1_rot0", "u8", "r54", "p1", "ens4_5050_rot0", 0.0, 0.0),
        ("r54_ref2_u8_p2_tta4_p55", "u8", "r54", "p2", "ens4_5050_tta4", 0.55, 0.55),
        ("r54_ref2_u10_p2_tta4", "u10", "r54", "p2", "ens4_5050_tta4", 0.0, 0.0),
        ("r54_ref2_u10_p2_tta4_p55", "u10", "r54", "p2", "ens4_5050_tta4", 0.55, 0.55),
        ("r54_ref2_u10_p2_tta4_p60", "u10", "r54", "p2", "ens4_5050_tta4", 0.60, 0.60),
        ("r54_ref2_u10_p2_asym70", "u10", "r54", "p2", "ens4_5050_tta4", 0.55, 0.70),
        ("r54_ref2_u10_p2_ens4w_p55", "u10", "r54", "p2", "ens4_3565_tta4", 0.55, 0.55),
        ("r54_grand4x4_u8_p2_p55", "u8", "both", "p2", "ens4_5050_tta4", 0.55, 0.55),
        ("r54_grand4x4_u10_p2_p55", "u10", "both", "p2", "ens4_5050_tta4", 0.55, 0.55),
        ("r54_grand4x4_u10_p2_asym70", "u10", "both", "p2", "ens4_5050_tta4", 0.55, 0.70),
        ("r54_grand4x4_u10_p2_p60", "u10", "both", "p2", "ens4_5050_tta4", 0.60, 0.60),
    ]

    suites = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    n_written = 0
    for tname, scope, rmode, gmode, smode, min_u8_p, min_z_p in configs:
        for sname in suites:
            tmpl_p = pathlib.Path(proto["template_files"][sname]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r54_{tname}_{sname}.jsonl"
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
                            thresh = min_u8_p if c["src"] == "u8" else min_z_p
                            boxes_to_eval: List[List[float]] = []
                            if rmode in ("r50", "both"):
                                b50 = _get_r50_box(c, gmode)
                                if b50 is not None:
                                    boxes_to_eval.append(b50)
                            if rmode in ("r54", "both"):
                                b54 = _get_r54_box(c, gmode)
                                if b54 is not None and b54 not in boxes_to_eval:
                                    boxes_to_eval.append(b54)
                            for bb in boxes_to_eval:
                                sc = _score_any(_box_key(sname, cid, bb), smode)
                                if sc["best_cls"] != "none" and sc["best_p"] >= thresh:
                                    scored_cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})

                        fused = _greedy_nms_scored(scored_cands, same_iou, cross_iou)
                        row["predictions_in_scope"] = fused
                        row["duplicate_count"] = count_duplicates(fused)
                        row["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            row["merged_visual_tokens"] = 576
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            n_written += 1

    print(f"R54_APPLY_STAGE2_OK files={n_written}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "refine_p1", "refine_p2", "rescore_tta4", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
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
