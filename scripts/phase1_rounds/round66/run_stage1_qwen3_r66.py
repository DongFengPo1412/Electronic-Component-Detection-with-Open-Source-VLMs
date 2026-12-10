"""Phase 1 Round 66: Wide-Snap Fast5 Refiner Bridge + Teacher-Denoised Hard-CE Tight-Halo Verifier v8 + Distinct12 Supplement."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pathlib
import random
import re
import subprocess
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
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
R65_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS, R58_SCRIPTS, R65_SCRIPTS):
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

from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from build_phase1_round65_protocol import render_tight_halo_crop_384  # noqa: E402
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
R66_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round66-20261129\phase1_round66_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round66-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

REFINER_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. If a real SMD component "
    "(capacitor, resistor, inductor, transistor, diode, or ic) is centered or partially inside the red box, "
    "output its exact tight bounding box in [0,1000] crop coordinates and true class as JSON: "
    '{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}. '
    'If the red box contains only background, via, trace, silkscreen, or no valid component, output: {"label": "none"}.'
)
KD_HALO2_PROMPT = (
    "Inspect the SMD component tightly framed just inside the thin red rim in this zoomed PCB crop. "
    "Examine package body, solder terminations, pin count, polarity markings, and printed codes to classify it:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)

SIX_CLASSES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic"]
VALID_CLASSES = set(SIX_CLASSES)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]

SUITE_INPUTS = [
    ("fics_dev6", R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    ("nat6", R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    ("fpic_extra6", R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    ("phone2", R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
]


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _img_path_map() -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for sname, inp_p, kname in SUITE_INPUTS:
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            out[(sname, c["case_id"])] = c["image_path"]
    return out


def _split_vis_fro(w_p: pathlib.Path, scale: float = 2.0) -> float:
    sd = safetensors_load_file(str(w_p))
    vis_sq = 0.0
    for k, t_a in sd.items():
        if k.endswith(".lora_A.weight") and "visual" in k:
            k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
            dw = (sd[k_b].float() @ t_a.float()) * scale
            vis_sq += float((dw * dw).sum().item())
    return round(math.sqrt(vis_sq), 5)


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
            pair_ious = [_iou(boxes[a], boxes[b]) for p, a in enumerate(c_idx) for b in c_idx[p + 1 :]]
            mean_iou = sum(pair_ious) / max(1, len(pair_ious))
        sc = (len(c_idx), mean_iou)
        if sc > best_score:
            best_score = sc
            best_cluster = c_idx
    cons_bb = [round(sum(boxes[j][d] for j in best_cluster) / len(best_cluster), 2) for d in range(4)]
    return cons_bb, len(best_cluster), n


def do_refine_fast5_widesnap() -> None:
    proto = json.loads(R66_PROTO.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = proto["crop_params"]

    fast5_cands = json.loads(pathlib.Path(proto["cached_files"]["r65_fast_s1_pools"]["path"]).read_text(encoding="utf-8"))["fast5_r22"]
    r58b_fast5 = json.loads(pathlib.Path(proto["cached_files"]["r65_fast_pools_refined"]["path"]).read_text(encoding="utf-8"))["fast5_ref"]
    ckpt = proto["refiner_r62A"]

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

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}

    fast5_r62_rot0: Dict[str, Any] = {}
    fast5_dual_rot0: Dict[str, Any] = {}
    wall_by_suite: Dict[str, float] = {}

    for suite_target in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        ts = time.perf_counter()
        sub_c = [c for c in fast5_cands if c["suite"] == suite_target]
        for c in sub_c:
            k, sname, cid, bb = c["key"], c["suite"], c["case_id"], c["bbox_xyxy"]
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            crop, meta, _ = render_refiner_crop_384(
                img_cache[ip], bb, None, out_size=int(cp["out_size"]),
                context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0, apply_photo_aug=False
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": REFINER_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 144
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            raw = processor.decode(out_ids[0, in_len:].tolist(), skip_special_tokens=True)
            del inputs, out_ids
            lbl, box_1000 = _parse_refiner_json(raw)
            rbox62: Optional[List[float]] = None
            if lbl in VALID_CLASSES and box_1000 is not None:
                rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + box_1000[0] * meta["cw"] / 1000.0))
                ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + box_1000[1] * meta["ch"] / 1000.0))
                rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + box_1000[2] * meta["cw"] / 1000.0))
                ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + box_1000[3] * meta["ch"] / 1000.0))
                if rx2 - rx1 >= 3.0 and ry2 - ry1 >= 3.0:
                    rbox62 = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]

            fast5_r62_rot0[k] = {"suite": sname, "case_id": cid, "cons_bb": rbox62, "label": lbl, "ref_votes": 1 if rbox62 is not None else 0}
            rbox58 = r58b_fast5[k]["cons_bb"]
            boxes_dual = [b for b in (rbox58, rbox62) if b is not None]
            cons_bb, v_dual, _ = _fuse_multiview_boxes(boxes_dual, cluster_iou=0.45)
            fast5_dual_rot0[k] = {"suite": sname, "case_id": cid, "cons_bb": cons_bb, "ref_votes": v_dual}
        wall_by_suite[suite_target] = round(time.perf_counter() - ts, 3)
        print(f"[R66_FAST5_R62A] {suite_target}: cands={len(sub_c)} wall_s={wall_by_suite[suite_target]}", flush=True)

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    (RAW_DIR / "stage1_qwen3_r66_fast5_widesnap_refined.json").write_text(
        json.dumps({
            "fast5_r62_wall_by_suite": wall_by_suite,
            "fast5_r62_rot0": fast5_r62_rot0,
            "fast5_dual_rot0": fast5_dual_rot0,
        }),
        encoding="utf-8",
    )

    all_map: Dict[str, Dict[str, Any]] = {}
    r65_boxes = json.loads(pathlib.Path(proto["cached_files"]["r65_all_eval_boxes"]["path"]).read_text(encoding="utf-8"))["boxes"]
    for item in r65_boxes:
        all_map[item["key"]] = item
    added = 0
    for d in list(fast5_r62_rot0.values()) + list(fast5_dual_rot0.values()):
        bb = d["cons_bb"]
        if bb is not None:
            rk = _box_key(d["suite"], d["case_id"], bb)
            if rk not in all_map:
                all_map[rk] = {"key": rk, "suite": d["suite"], "case_id": d["case_id"], "bbox_xyxy": bb}
                added += 1

    all_list = [all_map[k] for k in sorted(all_map.keys())]
    (CACHE_DIR / "r66_all_eval_boxes.json").write_text(
        json.dumps({"total": len(all_list), "r65_cnt": len(r65_boxes), "fast62_added": added, "boxes": all_list}),
        encoding="utf-8",
    )
    print(f"QWEN3_R66_REFINE_FAST5_WIDESNAP_OK r62_valid={sum(1 for v in fast5_r62_rot0.values() if v['cons_bb'])} dual_valid={sum(1 for v in fast5_dual_rot0.values() if v['cons_bb'])} all_eval_boxes={len(all_list)}", flush=True)


def do_train(arm: str) -> None:
    proto = json.loads(R66_PROTO.read_text(encoding="utf-8"))
    assert arm in proto["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    arm_cfg = proto["arms"][arm]
    seed = int(arm_cfg["seed"])
    exp_vis = int(arm_cfg["expected_vis_modules"])
    ga = int(arm_cfg["grad_accum"])
    expected_updates = int(arm_cfg["total_updates"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])
    records = json.loads(pathlib.Path(arm_cfg["manifest"]).read_text(encoding="utf-8"))["records"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(0)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, quantization_config=bnb_cfg, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    base_model.enable_input_require_grads()

    peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=arm_cfg["target_modules"])
    model = get_peft_model(base_model, peft_cfg)
    base_fp_before = base_weight_fingerprint(model)

    pe_mod = model.base_model.model.model.visual.patch_embed
    def _vis_req_grad_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out
    hook_h = pe_mod.register_forward_hook(_vis_req_grad_hook)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis
    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))

    optimizer = bnb.optim.AdamW8bit(lora_params, lr=peak_lr, weight_decay=0.01)
    total_updates = len(records) // ga
    assert total_updates == expected_updates

    t0 = time.perf_counter()
    mlosses: List[float] = []
    vis_nonzero_grads_step1 = 0
    model.train()

    for u in range(1, total_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_u = peak_lr * (u / warmup) if u <= warmup else min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_u

        acc_loss = 0.0
        for g in range(ga):
            rec = records[(u - 1) * ga + g]
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], KD_HALO2_PROMPT, rec["target_text"])
            assert enc["merged_visual_tokens"] == 144 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            labels = enc["labels"].to("cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                valid = shift_labels != -100
                sel_logits = shift_logits[valid].float()
                sel_labels = shift_labels[valid]
                loss = F.cross_entropy(sel_logits, sel_labels) / float(ga)
            loss.backward()
            acc_loss += float(loss.item())
            del out, shift_logits, shift_labels, valid, sel_logits, sel_labels, loss, dev, labels, enc
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(1 for _, p in vis_lora_params if p.grad is not None and p.grad.detach().abs().max().item() > 0.0)
            assert vis_nonzero_grads_step1 >= exp_vis
            print(f"[R66_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{2*exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (100, 200, 300, 400, 500):
            print(f"[QWEN3_R66_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hook_h.remove()
    ckpt_dir = ADAPTERS_DIR / f"qwen3_r66_{arm}_step500"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts = {
        "step_500": {
            "step": 500, "dir": str(ckpt_dir), "weights_file": str(w_p),
            "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
            "deltaW_fro": fro, "visual_deltaW_fro": vis_fro,
        }
    }

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "seed": seed, "merged_visual_tokens": 144, "train_crops": len(records),
        "expected_vis_modules": exp_vis, "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts,
    }
    (RAW_DIR / f"stage1_qwen3_r66_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R66_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro500={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_ver8_denoise(only: Optional[str] = None) -> None:
    proto = json.loads(R66_PROTO.read_text(encoding="utf-8"))
    kcp = proto["kd_crop_params"]
    eval_boxes = json.loads((CACHE_DIR / "r66_all_eval_boxes.json").read_text(encoding="utf-8"))["boxes"]
    arm_names = ("armA_r66_ver384_denoise_s72", "armB_r66_ver384_denoise_s73")

    if only is None:
        t0_all = time.perf_counter()
        for arm in arm_names:
            part_p = RAW_DIR / f"r66_ver8_part_{arm}.json"
            if not part_p.exists():
                rc = subprocess.call([sys.executable, __file__, "rescore_ver8_denoise", "--only", arm])
                assert part_p.exists(), f"Missing {part_p} after rc={rc}"
        part_a = json.loads((RAW_DIR / f"r66_ver8_part_{arm_names[0]}.json").read_text(encoding="utf-8"))
        part_b = json.loads((RAW_DIR / f"r66_ver8_part_{arm_names[1]}.json").read_text(encoding="utf-8"))
        fast62_ref = json.loads((RAW_DIR / "stage1_qwen3_r66_fast5_widesnap_refined.json").read_text(encoding="utf-8"))
        r65_kd_ts = json.loads(pathlib.Path(proto["cached_files"]["r65_ver7_kd_scores"]["path"]).read_text(encoding="utf-8"))["timing_summary"]

        scores_a, scores_b = part_a["scores"], part_b["scores"]
        scores_out: Dict[str, Any] = {}
        for item in eval_boxes:
            rk = item["key"]
            pa0, pa2, pa4 = scores_a[rk]["rot0"], scores_a[rk]["tta2"], scores_a[rk]["tta4"]
            pb4 = scores_b[rk]["tta4"]
            den2 = {cn: 0.5 * (pa4[cn] + pb4[cn]) for cn in CLASS_NAMES}

            def _pack(pm: Dict[str, float]) -> Dict[str, Any]:
                pm_r = {cn: round(float(pm[cn]), 5) for cn in CLASS_NAMES}
                bc = max(CLASS_NAMES, key=lambda cn: pm_r[cn])
                return {"probs": pm_r, "best_cls": bc, "best_p": pm_r[bc]}

            scores_out[rk] = {"armA_rot0": _pack(pa0), "armA_tta2": _pack(pa2), "armA_tta4": _pack(pa4), "den2_tta4": _pack(den2)}

        timing_summary = {
            "armA_single_pass_ms": part_a["mean_single_pass_ms"],
            "armB_single_pass_ms": part_b["mean_single_pass_ms"],
            "fast5_s1_timing": proto["fast5_meta"]["s1_timing"],
            "fast5_r62_wall_by_suite": fast62_ref["fast5_r62_wall_by_suite"],
            "fast5_r58_wall_by_suite": r65_kd_ts["fast5_ref_wall_by_suite"],
            "med10_s1_timing": proto["med10_meta"]["s1_timing"],
            "med10_extra_ref_wall_by_suite": r65_kd_ts["med10_extra_ref_wall_by_suite"],
        }
        wall_s = round(time.perf_counter() - t0_all, 2)
        (RAW_DIR / "stage1_qwen3_r66_ver8_denoise_scores.json").write_text(
            json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "timing_summary": timing_summary, "scores": scores_out}),
            encoding="utf-8",
        )
        print(f"QWEN3_R66_RESCORE_VER8_DENOISE_OK unique_boxes={len(scores_out)} single_pass_ms={part_a['mean_single_pass_ms']} wall_s={wall_s}", flush=True)
        return

    assert only in arm_names
    part_p = RAW_DIR / f"r66_ver8_part_{only}.json"
    if part_p.exists():
        return

    ip_map = _img_path_map()
    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    rec = json.loads((RAW_DIR / f"stage1_qwen3_r66_{only}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_500"]
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    scores_arm: Dict[str, Any] = {}
    n_passes = 0
    for i, item in enumerate(eval_boxes, start=1):
        rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
        ip = ip_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        im = img_cache[ip]
        probs_list = []
        for rot_k in range(4):
            crop = render_tight_halo_crop_384(
                im, bb, out_size=int(kcp["out_size"]), context_scale=float(kcp["context_scale"]),
                min_crop_side=float(kcp["min_crop_side"]), halo_pad=int(kcp["halo_pad"]),
                red_width=int(kcp["red_width"]), rot_k=rot_k, apply_aug=False
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": KD_HALO2_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
            assert int(inputs["pixel_values"].shape[0] // 4) == 144
            with torch.inference_mode():
                out = model(**inputs)
                logits = out.logits[0, -1, tok_ids].float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            del inputs, out, logits
            n_passes += 1
            probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
        scores_arm[rk] = {
            "rot0": probs_list[0],
            "tta2": {cn: 0.5 * (probs_list[0][cn] + probs_list[2][cn]) for cn in CLASS_NAMES},
            "tta4": {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES},
        }
        if i % 300 == 0 or i == len(eval_boxes):
            print(f"[R66_VER8_{only}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = time.perf_counter() - t0
    part_p.write_text(json.dumps({"mean_single_pass_ms": round(1000.0 * wall_s / max(1, n_passes), 2), "scores": scores_arm}), encoding="utf-8")
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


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
    proto = json.loads(R66_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    r63_pools = json.loads(pathlib.Path(proto["cached_files"]["r63_pools"]["path"]).read_text(encoding="utf-8"))["pools"]
    rot270_cons = json.loads(pathlib.Path(proto["cached_files"]["r64_rot270_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r65_fast_ref = json.loads(pathlib.Path(proto["cached_files"]["r65_fast_pools_refined"]["path"]).read_text(encoding="utf-8"))
    r66_fast_ref = json.loads((RAW_DIR / "stage1_qwen3_r66_fast5_widesnap_refined.json").read_text(encoding="utf-8"))

    heavy_pools: Dict[str, Any] = dict(r63_pools)
    for k, rec in rot270_cons.items():
        heavy_pools[k] = {
            "suite": rec["suite"], "case_id": rec["case_id"], "src": "rot270",
            "tta8": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
            "tta12": {"cons_bb": rec["cons_bb"], "ref_votes": int(rec["ref_votes"])},
        }
    heavy_by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in heavy_pools.values():
        heavy_by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

    def _index_fast(dmap: Dict[str, Any]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
        out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for rec in dmap.values():
            out.setdefault((rec["suite"], rec["case_id"]), []).append(rec)
        return out

    f62_by_sc = _index_fast(r66_fast_ref["fast5_r62_rot0"])
    fdual_by_sc = _index_fast(r66_fast_ref["fast5_dual_rot0"])
    med10_by_sc = _index_fast(r65_fast_ref["med10_ref"])

    u8_r49 = json.loads(pathlib.Path(proto["cached_files"]["r51_r49ver_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    u8_r52 = json.loads(pathlib.Path(proto["cached_files"]["r52_ver2_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    z_ver = json.loads(pathlib.Path(proto["cached_files"]["r53_z_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r54_ver = json.loads(pathlib.Path(proto["cached_files"]["r54_ver4_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r55_ver = json.loads(pathlib.Path(proto["cached_files"]["r55_ver3_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r57_ver = json.loads(pathlib.Path(proto["cached_files"]["r57_ver384_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r58_ver = json.loads(pathlib.Path(proto["cached_files"]["r58_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r59_ver = json.loads(pathlib.Path(proto["cached_files"]["r59_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r60_ver = json.loads(pathlib.Path(proto["cached_files"]["r60_ver8_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r62_ver = json.loads(pathlib.Path(proto["cached_files"]["r62_ver10_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    rot270_ver = json.loads(pathlib.Path(proto["cached_files"]["r64_rot270_ver8_cls6_tta4"]["path"]).read_text(encoding="utf-8"))["ver8_scores"]
    r64_ver6 = json.loads(pathlib.Path(proto["cached_files"]["r64_ver6_halo_tta4"]["path"]).read_text(encoding="utf-8"))["scores"]
    r66_den = json.loads((RAW_DIR / "stage1_qwen3_r66_ver8_denoise_scores.json").read_text(encoding="utf-8"))["scores"]

    def _get_ver12_probs(rk: str) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        p64 = r64_ver6[rk]["tta4"]["probs"]
        p66 = r66_den[rk]["den2_tta4"]["probs"]
        for vm in (rot270_ver, r62_ver, r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                return rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"], p64, p66
        p57 = r57_ver[rk]["tta4"]["probs"]
        p55 = r55_ver[rk]["tta4"]["probs"]
        if rk in r54_ver:
            p49, p52 = r54_ver[rk]["r49_tta4"]["probs"], r54_ver[rk]["r52_tta4"]["probs"]
        elif rk in z_ver:
            p49, p52 = z_ver[rk]["r49_tta4"]["probs"], z_ver[rk]["r52_tta4"]["probs"]
        else:
            p49, p52 = u8_r49[rk]["tta4"]["probs"], u8_r52[rk]["tta4"]["probs"]
        return p49, p52, p55, p57, p64, p66

    def _eval_vmode(rk: str, vmode: str) -> Dict[str, float]:
        if vmode in ("armA_rot0", "armA_tta2", "armA_tta4", "den2_tta4"):
            return r66_den[rk][vmode]["probs"]
        p49, p52, p55, p57, p64, p66 = _get_ver12_probs(rk)
        if vmode == "ens12den":
            return {c: 0.16*p49[c] + 0.19*p52[c] + 0.15*p55[c] + 0.20*p57[c] + 0.14*p64[c] + 0.16*p66[c] for c in CLASS_NAMES}
        if vmode == "ens12denhr":
            return {c: 0.14*p49[c] + 0.18*p52[c] + 0.14*p55[c] + 0.23*p57[c] + 0.14*p64[c] + 0.17*p66[c] for c in CLASS_NAMES}
        raise ValueError(vmode)

    # (tname, pool_kind, allowed_srcs, min_v_map, vmode, use_distinct12, th_map)
    configs = [
        ("r66_fast_tierS_r62rot0_den1_rot0", "fast62", {"fast62"}, {"fast62": 1}, "armA_rot0", False, {"fast62": 0.48}),
        ("r66_fast_tierS_r62rot0_den1_tta4", "fast62", {"fast62"}, {"fast62": 1}, "armA_tta4", False, {"fast62": 0.48}),
        ("r66_fast_tierS2_dualref0_den1_tta2", "fastdual", {"fastdual"}, {"fastdual": 1}, "armA_tta2", False, {"fastdual": 0.48}),
        ("r66_fast_tierM_med10_den2_tta4", "med10", {"med10"}, {"med10": 1}, "den2_tta4", False, {"med10": 0.48}),
        ("r66_den1_only_u14_v3_rot0", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "armA_rot0", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r66_den2_only_u14_v3_p48", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "den2_tta4", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r66_ens12den_u8_v2_p52", "heavy", {"u8"}, {"u8": 2}, "ens12den", False, {"u8": 0.52}),
        ("r66_ens12denhr_u8only_v3_p50", "heavy", {"u8"}, {"u8": 3}, "ens12denhr", False, {"u8": 0.50}),
        ("r66_ens12den_u14_v3_p48_a65_r58", "heavy", {"u8", "z", "rot"}, {"u8": 3, "z": 3, "rot": 3}, "ens12den", False, {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r66_ens12denhr_u14_v4_p45_a60_r55", "heavy", {"u8", "z", "rot"}, {"u8": 4, "z": 4, "rot": 4}, "ens12denhr", False, {"u8": 0.45, "z": 0.60, "rot": 0.55}),
        ("r66_ens12denhr_distinct12_u14_v4", "heavy", {"u8", "z", "rot"}, {"u8": 4, "z": 4, "rot": 4}, "ens12denhr", True, {"u8": 0.45, "z": 0.60, "rot": 0.55}),
        ("r66_ens12denhr_distinct12_u16strict_v3", "heavy", {"u8", "z", "rot", "rot270"}, {"u8": 3, "z": 3, "rot": 3, "rot270": 5}, "ens12denhr", True, {"u8": 0.48, "z": 0.65, "rot": 0.58, "rot270": 0.66}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, pool_kind, allowed_srcs, min_v_map, vmode, use_d12, th_map in configs:
            out_rows = []
            tot_boxes = 0
            d12_added = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    if pool_kind in ("fast62", "fastdual", "med10"):
                        src_map = {"fast62": f62_by_sc, "fastdual": fdual_by_sc, "med10": med10_by_sc}[pool_kind]
                        for it in src_map.get((sname, cid), []):
                            bb, votes = it["cons_bb"], int(it["ref_votes"])
                            if bb is None or votes < min_v_map[pool_kind]:
                                continue
                            rk = _box_key(sname, cid, bb)
                            pv = _eval_vmode(rk, vmode)
                            bc = max(CLASS_NAMES, key=lambda c: pv[c])
                            bp = pv[bc]
                            if bc != "none" and bp >= th_map[pool_kind]:
                                cands.append({"label": bc, "bbox_xyxy": bb, "score": bp})
                    else:
                        valid_tta8_bbs: List[List[float]] = []
                        recs = heavy_by_sc.get((sname, cid), [])
                        for rec in recs:
                            src = rec["src"]
                            if src not in allowed_srcs:
                                continue
                            bb8, v8 = rec["tta8"]["cons_bb"], int(rec["tta8"]["ref_votes"])
                            if bb8 is not None and v8 >= min_v_map[src]:
                                valid_tta8_bbs.append(bb8)
                                rk = _box_key(sname, cid, bb8)
                                pv = _eval_vmode(rk, vmode)
                                bc = max(CLASS_NAMES, key=lambda c: pv[c])
                                bp = pv[bc]
                                if bc != "none" and bp >= th_map[src]:
                                    cands.append({"label": bc, "bbox_xyxy": bb8, "score": bp})

                        if use_d12:
                            for rec in recs:
                                src = rec["src"]
                                if src not in allowed_srcs or src == "rot270":
                                    continue
                                bb12, v12 = rec["tta12"]["cons_bb"], int(rec["tta12"]["ref_votes"])
                                if bb12 is None or v12 < 6:
                                    continue
                                if max((_iou(bb12, b8) for b8 in valid_tta8_bbs), default=0.0) < 0.35:
                                    rk12 = _box_key(sname, cid, bb12)
                                    pv12 = _eval_vmode(rk12, vmode)
                                    bc12 = max(CLASS_NAMES, key=lambda c: pv12[c])
                                    bp12 = pv12[bc12]
                                    if bc12 != "none" and bp12 >= th_map[src]:
                                        cands.append({"label": bc12, "bbox_xyxy": bb12, "score": bp12 * 0.97})
                                        d12_added += 1

                    kept = _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r66_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = {"boxes": tot_boxes, "d12_added": d12_added}
        print(f"[R66_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r66_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R66_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("refine_fast5_widesnap")
    tr = sub.add_parser("train")
    tr.add_argument("--arm", required=True)
    sv = sub.add_parser("rescore_ver8_denoise")
    sv.add_argument("--only", default=None)
    sub.add_parser("apply_stage2")

    args = ap.parse_args()
    if args.cmd == "refine_fast5_widesnap":
        do_refine_fast5_widesnap()
    elif args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "rescore_ver8_denoise":
        do_rescore_ver8_denoise(args.only)
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
