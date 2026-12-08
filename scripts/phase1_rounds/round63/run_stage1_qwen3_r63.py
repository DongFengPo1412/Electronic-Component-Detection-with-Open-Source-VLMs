"""Phase 1 Round 63: Decoupled Objectness + 1:1:1:1:1:1 Balanced @384px Tight-Crop 6-Class Specialist + Tri-Source Fusion."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R63_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R63_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig  # noqa: E402
from build_phase1_round63_protocol import render_specialist6_crop_384  # noqa: E402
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
R63_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129\phase1_round63_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

SPECIALIST6_PROMPT = (
    "Inspect the SMD electronic component framed inside the red bounding box in this zoomed PCB crop. "
    "Focus carefully on package shape, lead/pin count, polarity bands, coil windings, and body markings "
    "to classify it into exact one of the 6 classes:\n"
    "A: capacitor\nB: resistor\nC: inductor\nD: transistor\nE: diode\nF: ic\n"
    "Answer with a single letter (A, B, C, D, E, or F)."
)
SPECIALIST6_CLASSES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic"]
SPECIALIST6_TOKEN_IDS = [32, 33, 34, 35, 36, 37]

SUITE_INPUTS = {
    "fics_dev6": (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
    "nat6": (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
    "fpic_extra6": (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
    "phone2": (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
}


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


def do_train(arm: str) -> None:
    proto = json.loads(R63_PROTO.read_text(encoding="utf-8"))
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
    assert total_updates == 450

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
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], SPECIALIST6_PROMPT, rec["target_text"])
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
            print(f"[R63_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{2*exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (90, 180, 270, 360, 450):
            print(f"[QWEN3_R63_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hook_h.remove()
    ckpt_dir = ADAPTERS_DIR / f"qwen3_r63_{arm}_step450"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts = {
        "step_450": {
            "step": 450, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r63_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R63_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro450={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_cls6() -> None:
    proto = json.loads(R63_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    eval_boxes = json.loads(pathlib.Path(proto["eval_boxes_file"]).read_text(encoding="utf-8"))["boxes"]

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (p, key) in SUITE_INPUTS.items():
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(SPECIALIST6_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    t0 = time.perf_counter()
    arm_names = ("armA_r63_cls384_bal_s66", "armB_r63_cls384_bal_s67")
    per_arm_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm in arm_names:
        part_p = RAW_DIR / f"r63_cls6_part_{arm}.json"
        if part_p.exists():
            per_arm_t4[arm] = json.loads(part_p.read_text(encoding="utf-8"))
            print(f"[R63_CLS6_{arm}] loaded cached part ({len(per_arm_t4[arm])})", flush=True)
            continue

        rec = json.loads((RAW_DIR / f"stage1_qwen3_r63_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_450"]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel)
        model.eval()
        torch.cuda.empty_cache()

        at4: Dict[str, Dict[str, float]] = {}
        for i, item in enumerate(eval_boxes, start=1):
            rk, sname, cid, bb = item["key"], item["suite"], item["case_id"], item["bbox_xyxy"]
            ip = ip_map[(sname, cid)]
            if ip not in img_cache:
                with Image.open(ip) as im:
                    img_cache[ip] = im.convert("RGB")
            im = img_cache[ip]
            probs_list = []
            for rot_k in range(4):
                crop = render_specialist6_crop_384(im, bb, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k, apply_aug=False)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": SPECIALIST6_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 144
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(SPECIALIST6_CLASSES, probs)})
            at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in SPECIALIST6_CLASSES}
            if i % 300 == 0 or i == len(eval_boxes):
                print(f"[R63_CLS6_{arm}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        part_p.write_text(json.dumps(at4), encoding="utf-8")
        per_arm_t4[arm] = at4
        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()

    a_n, b_n = arm_names
    scores_out: Dict[str, Any] = {}
    for item in eval_boxes:
        rk = item["key"]
        pm_t4 = {cn: round(0.5 * (per_arm_t4[a_n][rk][cn] + per_arm_t4[b_n][rk][cn]), 5) for cn in SPECIALIST6_CLASSES}
        bc_t4 = max(SPECIALIST6_CLASSES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {"tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]}}

    wall_s = round(time.perf_counter() - t0, 2)
    (RAW_DIR / "stage1_qwen3_r63_cls384_bal_tta4.json").write_text(
        json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8"
    )
    print(f"QWEN3_R63_RESCORE_CLS6_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R63_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    pools = json.loads(pathlib.Path(proto["pools_file"]).read_text(encoding="utf-8"))["pools"]
    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in pools.values():
        by_sc.setdefault((rec["suite"], rec["case_id"]), []).append(rec)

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
    cls6_ver = json.loads((RAW_DIR / "stage1_qwen3_r63_cls384_bal_tta4.json").read_text(encoding="utf-8"))["scores"]

    ALL7 = SPECIALIST6_CLASSES + ["none"]

    def _get_ver7(rk: str, ver_mode: str) -> Dict[str, float]:
        for vm in (r62_ver, r60_ver, r59_ver, r58_ver):
            if rk in vm:
                rec = vm[rk]
                p49, p52, p55, p57 = rec["r49_tta4"]["probs"], rec["r52_tta4"]["probs"], rec["r55_tta4"]["probs"], rec["r57_tta4"]["probs"]
                break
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
            return {cn: 0.25 * (p49[cn] + p52[cn] + p55[cn] + p57[cn]) for cn in ALL7}
        return {cn: 0.20 * p49[cn] + 0.25 * p52[cn] + 0.20 * p55[cn] + 0.35 * p57[cn] for cn in ALL7}

    # (tname, branch, allowed_srcs, min_votes, ver_mode, cls_mode, gate_mode, th_map)
    configs = [
        ("r63_tta8_obj_veronly_u14", "tta8", {"u8", "z", "rot"}, 3, "ens8", "ver_only", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta8_obj_verref_u14", "tta8", {"u8", "z", "rot"}, 3, "ens8", "ver_ref", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta8_tribal_u10_p52_a68", "tta8", {"u8", "z"}, 3, "ens8", "tri_bal", "obj", {"u8": 0.52, "z": 0.68}),
        ("r63_tta8_tribal_u8_p55", "tta8", {"u8"}, 2, "ens8", "tri_bal", "obj", {"u8": 0.55}),
        ("r63_tta8_tribal_u14_p52_a68_r62", "tta8", {"u8", "z", "rot"}, 3, "ens8", "tri_bal", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta8_tribal_u14_hr_p50", "tta8", {"u8", "z", "rot"}, 3, "ens8hr", "tri_bal", "obj", {"u8": 0.50, "z": 0.65, "rot": 0.58}),
        ("r63_tta8_trispec_u14_p52", "tta8", {"u8", "z", "rot"}, 3, "ens8", "tri_spec", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta8_trispec_u14_hr_p48", "tta8", {"u8", "z", "rot"}, 4, "ens8hr", "tri_spec", "obj", {"u8": 0.48, "z": 0.63, "rot": 0.58}),
        ("r63_tta12_tribal_u14_p52", "tta12", {"u8", "z", "rot"}, 4, "ens8", "tri_bal", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta12_tribal_u14_hr_p48", "tta12", {"u8", "z", "rot"}, 5, "ens8hr", "tri_bal", "obj", {"u8": 0.48, "z": 0.63, "rot": 0.58}),
        ("r63_tta12_trispec_u14_p52", "tta12", {"u8", "z", "rot"}, 4, "ens8", "tri_spec", "obj", {"u8": 0.52, "z": 0.68, "rot": 0.62}),
        ("r63_tta8_joint_tribal_u14_p46", "tta8", {"u8", "z", "rot"}, 3, "ens8", "tri_bal", "joint", {"u8": 0.46, "z": 0.62, "rot": 0.56}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, branch, allowed_srcs, min_votes, ver_mode, cls_mode, gate_mode, th_map in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for rec in by_sc.get((sname, cid), []):
                        if rec["src"] not in allowed_srcs:
                            continue
                        sub = rec[branch]
                        bb, votes = sub["cons_bb"], int(sub["ref_votes"])
                        if bb is None or votes < min_votes:
                            continue
                        rk = _box_key(sname, cid, bb)
                        pv7 = _get_ver7(rk, ver_mode)
                        p_obj = 1.0 - pv7["none"]
                        p_ver6 = {c: pv7[c] / max(1e-6, p_obj) for c in SPECIALIST6_CLASSES}

                        ref_cnts = rec["ref_cls_counts"]
                        tot_rc = sum(ref_cnts.get(c, 0) for c in SPECIALIST6_CLASSES)
                        p_ref12 = ({c: ref_cnts.get(c, 0) / float(tot_rc) for c in SPECIALIST6_CLASSES} if tot_rc > 0 else p_ver6)
                        p_cls384 = cls6_ver[rk]["tta4"]["probs"]

                        if cls_mode == "ver_only":
                            p6 = p_ver6
                        elif cls_mode == "ver_ref":
                            p6 = {c: 0.70 * p_ver6[c] + 0.30 * p_ref12[c] for c in SPECIALIST6_CLASSES}
                        elif cls_mode == "tri_bal":
                            p6 = {c: 0.45 * p_ver6[c] + 0.35 * p_cls384[c] + 0.20 * p_ref12[c] for c in SPECIALIST6_CLASSES}
                        else:
                            p6 = {c: 0.30 * p_ver6[c] + 0.50 * p_cls384[c] + 0.20 * p_ref12[c] for c in SPECIALIST6_CLASSES}

                        best_c = max(SPECIALIST6_CLASSES, key=lambda c: p6[c])
                        th = th_map[rec["src"]]
                        if gate_mode == "obj":
                            if p_obj >= th:
                                cands.append({"label": best_c, "bbox_xyxy": bb, "score": p_obj * (0.5 + 0.5 * p6[best_c])})
                        else:
                            jscore = p_obj * p6[best_c]
                            if jscore >= th:
                                cands.append({"label": best_c, "bbox_xyxy": bb, "score": jscore})

                    kept = _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r63_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R63_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r63_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R63_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("train")
    sp.add_argument("--arm", required=True)
    sub.add_parser("rescore_cls6_tta4")
    sub.add_parser("apply_stage2")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "rescore_cls6_tta4":
        do_rescore_cls6()
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
