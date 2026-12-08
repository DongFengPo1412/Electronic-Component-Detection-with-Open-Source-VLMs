"""Phase 1 Round 61: Self-Mined 384x384 Verifier v5 + 10-Verifier Multi-Res Grand Ensemble."""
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
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R57_SCRIPTS):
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
from build_phase1_round57_protocol import render_redbox_crop_384  # noqa: E402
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
R61_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round61-20261129\phase1_round61_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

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
    proto = json.loads(R61_PROTO.read_text(encoding="utf-8"))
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
    assert total_updates == 550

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
            enc = encode_qwen3_sft_sample(processor, rec["image_path"], CROP_PROMPT, rec["target_text"])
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
            assert vis_nonzero_grads_step1 >= exp_vis, f"vis_nonzero_grads_step1={vis_nonzero_grads_step1} < {exp_vis}"
            print(f"[R61_{arm}] step=1 vis_nonzero_grads={vis_nonzero_grads_step1}/{2*exp_vis} peak_mib={torch.cuda.max_memory_allocated(0)/(1024*1024):.1f}", flush=True)

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()
        mlosses.append(acc_loss)
        if len(mlosses) > 25:
            mlosses.pop(0)
        if u in (110, 220, 330, 440, 550):
            print(f"[QWEN3_R61_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hook_h.remove()
    ckpt_dir = ADAPTERS_DIR / f"qwen3_r61_{arm}_step550"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0)
    assert vis_fro > 0.0
    saved_ckpts = {
        "step_550": {
            "step": 550, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r61_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"QWEN3_R61_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro550={fro} vis_fro={vis_fro}", flush=True)


def do_rescore_v5() -> None:
    proto = json.loads(R61_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    eval_boxes = json.loads(pathlib.Path(proto["eval_boxes_file"]).read_text(encoding="utf-8"))["boxes"]

    ip_map: Dict[Tuple[str, str], str] = {}
    for sname, (p, key) in SUITE_INPUTS.items():
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            ip_map[(sname, c["case_id"])] = c["image_path"]

    img_cache: Dict[str, Image.Image] = {}
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    t0 = time.perf_counter()
    arm_names = ("armA_r61_ver384m_vis_s62", "armB_r61_ver384m_vis_s63")
    per_arm_t4: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arm in arm_names:
        rec = json.loads((RAW_DIR / f"stage1_qwen3_r61_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_550"]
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
                crop = render_redbox_crop_384(im, bb, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rot_k, apply_aug=False)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": CROP_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
                assert int(inputs["pixel_values"].shape[0] // 4) == 144
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, tok_ids].float()
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                probs_list.append({cn: float(pv) for cn, pv in zip(CLASS_NAMES, probs)})
            at4[rk] = {cn: 0.25 * sum(probs_list[j][cn] for j in range(4)) for cn in CLASS_NAMES}
            if i % 250 == 0 or i == len(eval_boxes):
                print(f"[R61_V5_{arm}] {i}/{len(eval_boxes)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        per_arm_t4[arm] = at4
        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()

    a_n, b_n = arm_names
    scores_out: Dict[str, Any] = {}
    for item in eval_boxes:
        rk = item["key"]
        pm_t4 = {cn: round(0.5 * (per_arm_t4[a_n][rk][cn] + per_arm_t4[b_n][rk][cn]), 5) for cn in CLASS_NAMES}
        bc_t4 = max(CLASS_NAMES, key=lambda cn: pm_t4[cn])
        scores_out[rk] = {"tta4": {"probs": pm_t4, "best_cls": bc_t4, "best_p": pm_t4[bc_t4]}}

    wall_s = round(time.perf_counter() - t0, 2)
    (RAW_DIR / "stage1_qwen3_r61_ver384v5_tta4.json").write_text(
        json.dumps({"unique_boxes": len(scores_out), "wall_seconds": wall_s, "scores": scores_out}), encoding="utf-8"
    )
    print(f"QWEN3_R61_RESCORE_V5_OK unique_boxes={len(scores_out)} wall_s={wall_s}", flush=True)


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
    proto = json.loads(R61_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    r59_cons = json.loads(pathlib.Path(proto["cached_files"]["r59_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r60_cons = json.loads(pathlib.Path(proto["cached_files"]["r60_rot_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    by_sc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in list(r59_cons.values()) + list(r60_cons.values()):
        if rec["cons_bb"] is not None:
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
    r61_ver = json.loads((RAW_DIR / "stage1_qwen3_r61_ver384v5_tta4.json").read_text(encoding="utf-8"))["scores"]

    def _score_box(rk: str, ver_mode: str) -> Dict[str, Any]:
        p61 = r61_ver[rk]["tta4"]["probs"]
        if ver_mode == "v5":
            pm = p61
        else:
            for vm in (r60_ver, r59_ver, r58_ver):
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

            if ver_mode == "ver384x4":
                pm = {cn: 0.50 * p57[cn] + 0.50 * p61[cn] for cn in CLASS_NAMES}
            elif ver_mode == "ens10":
                pm = {cn: 0.20 * (p49[cn] + p52[cn] + p55[cn] + p57[cn] + p61[cn]) for cn in CLASS_NAMES}
            elif ver_mode == "ens10hr":
                pm = {cn: 0.15 * p49[cn] + 0.15 * p52[cn] + 0.15 * p55[cn] + 0.25 * p57[cn] + 0.30 * p61[cn] for cn in CLASS_NAMES}
            else:
                raise ValueError(ver_mode)
        bc = max(CLASS_NAMES, key=lambda cn: pm[cn])
        return {"probs": pm, "best_cls": bc, "best_p": pm[bc]}

    configs = [
        ("r61_v5_u10_v3_p48_a65", {"u8", "z"}, 3, "v5", {"u8": 0.48, "z": 0.65}),
        ("r61_v5_u14_v3_p48_a65_r58", {"u8", "z", "rot"}, 3, "v5", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r61_ver384x4_u10_v3_p48_a65", {"u8", "z"}, 3, "ver384x4", {"u8": 0.48, "z": 0.65}),
        ("r61_ver384x4_u14_v3_p48_a65_r58", {"u8", "z", "rot"}, 3, "ver384x4", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r61_ens10_u10_v3_p48_a65", {"u8", "z"}, 3, "ens10", {"u8": 0.48, "z": 0.65}),
        ("r61_ens10_u10_v2_u8only_p52", {"u8"}, 2, "ens10", {"u8": 0.52}),
        ("r61_ens10_u14_v3_p48_a65_r58", {"u8", "z", "rot"}, 3, "ens10", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r61_ens10hr_u10_v3_p46_a62", {"u8", "z"}, 3, "ens10hr", {"u8": 0.46, "z": 0.62}),
        ("r61_ens10hr_u14_v3_p48_a65_r58", {"u8", "z", "rot"}, 3, "ens10hr", {"u8": 0.48, "z": 0.65, "rot": 0.58}),
        ("r61_ens10hr_u14_v4_p45_a60_r55", {"u8", "z", "rot"}, 4, "ens10hr", {"u8": 0.45, "z": 0.60, "rot": 0.55}),
        ("r61_ens10hr_u14_v3_p46_a62_r55", {"u8", "z", "rot"}, 3, "ens10hr", {"u8": 0.46, "z": 0.62, "rot": 0.55}),
        ("r61_ens10hr_u8only_v3_p50", {"u8"}, 3, "ens10hr", {"u8": 0.50}),
    ]

    summary: Dict[str, Any] = {}
    for sname, tinfo in proto["template_files"].items():
        tpath_str = tinfo["path"] if isinstance(tinfo, dict) else tinfo
        trows = [json.loads(ln) for ln in pathlib.Path(tpath_str).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tname, allowed_srcs, min_votes, ver_mode, th_map in configs:
            out_rows = []
            tot_boxes = 0
            for row in trows:
                r = copy.deepcopy(row)
                r["target"] = tname
                cid = r["case_id"]
                if r["task"] == "six_class":
                    cands: List[Dict[str, Any]] = []
                    for rec in by_sc.get((sname, cid), []):
                        if rec["src"] not in allowed_srcs or int(rec["ref_votes"]) < min_votes:
                            continue
                        bb = rec["cons_bb"]
                        sc = _score_box(_box_key(sname, cid, bb), ver_mode)
                        if sc["best_cls"] != "none" and sc["best_p"] >= th_map[rec["src"]]:
                            cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})
                    kept = _greedy_nms_scored(cands, same_iou, cross_iou)
                    tot_boxes += len(kept)
                    r["predictions_in_scope"] = kept
                    r["duplicate_count"] = count_duplicates(kept)
                    assert r["duplicate_count"] == 0
                    r["explicit_empty"] = bool(len(kept) == 0)
                    if sname != "phone2":
                        r["merged_visual_tokens"] = 576
                out_rows.append(r)
            out_p = RAW_DIR / f"stage1_qwen3_r61_{tname}_{sname}.jsonl"
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in out_rows) + "\n", encoding="utf-8")
            summary.setdefault(tname, {})[sname] = tot_boxes
        print(f"[R61_APPLY] {sname}: { {k: v[sname] for k, v in summary.items()} }", flush=True)

    (RAW_DIR / "stage1_qwen3_r61_apply_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"QWEN3_R61_APPLY_OK targets={len(configs)} files={len(configs)*4}", flush=True)


def main() -> None:
    check_dual_vram_gate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("train")
    sp.add_argument("--arm", required=True)
    sub.add_parser("rescore_v5_tta4")
    sub.add_parser("apply_stage2")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arm)
    elif args.cmd == "rescore_v5_tta4":
        do_rescore_v5()
    elif args.cmd == "apply_stage2":
        do_apply_stage2()


if __name__ == "__main__":
    main()
