"""Phase 1 Round 49: Pure-VLM Stage-2 Visual-Prompted Crop Verifier & Reclassifier."""
from __future__ import annotations

import argparse
import copy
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
R49_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R49_SCRIPTS):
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
from build_phase1_round49_protocol import render_redbox_crop  # noqa: E402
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
R49_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round49-20261129\phase1_round49_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"

CROP_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. Classify the component tightly framed inside the red box:\n"
    "A: capacitor\n"
    "B: resistor\n"
    "C: inductor\n"
    "D: transistor\n"
    "E: diode\n"
    "F: ic\n"
    "N: none (background, via, trace, silkscreen, or poorly aligned box)\n"
    "Answer with a single letter (A, B, C, D, E, F, or N)."
)
CLASS_NAMES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic", "none"]
CLASS_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 45]  # A, B, C, D, E, F, N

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


def do_train(arm: str) -> None:
    proto = json.loads(R49_PROTO.read_text(encoding="utf-8"))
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

    records = json.loads(pathlib.Path(proto["train_crops_manifest"]).read_text(encoding="utf-8"))["records"]
    assert len(records) == 1200 and len(records) % ga == 0
    total_updates = len(records) // ga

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

    if exp_vis > 0:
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
            enc = encode_qwen3_sft_sample(processor, rec["crop_path"], CROP_PROMPT, rec["letter"])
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

        if u == 1 and exp_vis > 0:
            vis_nonzero_grads_step1 = sum(
                1 for _, p in vis_lora_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
            )
            assert vis_nonzero_grads_step1 >= exp_vis

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        if u in (75, 150, 225, 300):
            print(f"[QWEN3_R49_{arm.upper()}] step={u}/{total_updates} loss={sum(mlosses)/len(mlosses):.4f} gn={gn:.3f}", flush=True)

    ckpt_dir = ADAPTERS_DIR / f"qwen3_r49_{arm}_step300"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    w_p = ckpt_dir / "adapter_model.safetensors"
    fro = compute_adapter_fro(w_p)
    vis_fro = _split_vis_fro(w_p, scale=2.0) if exp_vis > 0 else 0.0
    saved_ckpts["step_300"] = {
        "step": 300, "dir": str(ckpt_dir), "weights_file": str(w_p),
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
    (RAW_DIR / f"stage1_qwen3_r49_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R49_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro300={fro} vis_fro={vis_fro}", flush=True)


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def do_score_crops(arm: str) -> None:
    proto = json.loads(R49_PROTO.read_text(encoding="utf-8"))
    cp = proto["crop_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    rec = json.loads((RAW_DIR / f"stage1_qwen3_r49_{arm}_train_receipt.json").read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_300"]

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    # Load image paths per (suite, case_id)
    img_path_map: Dict[Tuple[str, str], str] = {}
    for sname, (inp_p, kname) in SUITE_INPUTS.items():
        for c in json.loads(inp_p.read_text(encoding="utf-8"))[kname]:
            img_path_map[(sname, c["case_id"])] = c["image_path"]

    # Collect unique candidate boxes across all Stage-1 files
    unique_items: Dict[str, Tuple[str, str, List[float]]] = {}
    for _, info in proto["stage1_files"].items():
        p = pathlib.Path(info["path"])
        assert sha256_file(p) == info["sha256"]
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["task"] != "six_class":
                continue
            for b in r["predictions_in_scope"]:
                bb = [float(v) for v in b["bbox_xyxy"]]
                k = _box_key(r["suite"], r["case_id"], bb)
                if k not in unique_items:
                    unique_items[k] = (r["suite"], r["case_id"], bb)

    t0 = time.perf_counter()
    img_cache: Dict[str, Image.Image] = {}
    scores: Dict[str, Any] = {}
    tok_ids = torch.tensor(CLASS_TOKEN_IDS, dtype=torch.long, device="cuda:0")

    for i, (k, (sname, cid, bb)) in enumerate(unique_items.items(), start=1):
        ip = img_path_map[(sname, cid)]
        if ip not in img_cache:
            with Image.open(ip) as im:
                img_cache[ip] = im.convert("RGB")
        crop = render_redbox_crop(
            img_cache[ip], bb, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=0
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": CROP_PROMPT}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[crop], padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 64

        with torch.inference_mode():
            out = model(**inputs)
            logits = out.logits[0, -1, tok_ids].float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        pmap = {cname: round(float(pv), 5) for cname, pv in zip(CLASS_NAMES, probs)}
        best_idx = max(range(len(CLASS_NAMES)), key=lambda idx: probs[idx])
        scores[k] = {"probs": pmap, "p_none": pmap["none"], "best_cls": CLASS_NAMES[best_idx], "best_p": round(float(probs[best_idx]), 5)}
        if i % 250 == 0 or i == len(unique_items):
            print(f"[SCORE_CROPS_{arm}] {i}/{len(unique_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    out_p = RAW_DIR / f"stage1_qwen3_r49_{arm}_crop_scores.json"
    out_p.write_text(json.dumps({"arm": arm, "unique_boxes": len(scores), "wall_seconds": wall_s, "scores": scores}), encoding="utf-8")
    print(f"QWEN3_R49_SCORE_{arm.upper()}_OK unique_boxes={len(scores)} wall_s={wall_s}", flush=True)


def _greedy_nms_scored(cands: List[Dict[str, Any]], same_iou: float, cross_iou: float) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in ordered:
        bb = c["bbox_xyxy"]
        sup = False
        for k in kept:
            v = _iou(bb, k["bbox_xyxy"])
            if (c["label"] == k["label"] and v >= same_iou) or (v >= cross_iou):
                sup = True
                break
        if not sup:
            kept.append({"label": c["label"], "bbox_xyxy": [round(float(x), 2) for x in bb]})
    return kept


def do_apply_stage2() -> None:
    proto = json.loads(R49_PROTO.read_text(encoding="utf-8"))
    same_iou = float(proto["nms_params"]["same_iou"])
    cross_iou = float(proto["nms_params"]["cross_iou"])

    sc_a = json.loads((RAW_DIR / "stage1_qwen3_r49_armA_r49_cropver_llm_crop_scores.json").read_text(encoding="utf-8"))["scores"]
    sc_b = json.loads((RAW_DIR / "stage1_qwen3_r49_armB_r49_cropver_vis_llm_crop_scores.json").read_text(encoding="utf-8"))["scores"]

    sc_ens2: Dict[str, Any] = {}
    for k, va in sc_a.items():
        vb = sc_b[k]
        pmap = {c: 0.5 * (va["probs"][c] + vb["probs"][c]) for c in CLASS_NAMES}
        best_c = max(CLASS_NAMES, key=lambda c: pmap[c])
        sc_ens2[k] = {"probs": pmap, "p_none": pmap["none"], "best_cls": best_c, "best_p": pmap[best_c]}

    configs = [
        ("s2_ms6c2_armA_map", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_a, "map", 0.0),
        ("s2_ms6c2_armB_map", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_b, "map", 0.0),
        ("s2_ms6c2_ens2_map", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map", 0.0),
        ("s2_ms6c2_ens2_keep_lbl", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "keep_lbl", 0.50),
        ("s2_ms6c2_ens2_p65", "r45_ms6_ce_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map_thr", 0.65),
        ("s2_quad_ens2_map", "r45_ens3_quad448_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map", 0.0),
        ("s2_quad_ens2_p65", "r45_ens3_quad448_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map_thr", 0.65),
        ("s2_router_ens2_map", "r45_ms_scale_router", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map", 0.0),
        ("s2_router_ens2_p65", "r45_ms_scale_router", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map_thr", 0.65),
        ("s2_ens3ce_ens2_map", "r44_ens3_ce_tok768_cons2", ("fics_dev6", "nat6", "fpic_extra6", "phone2"), sc_ens2, "map", 0.0),
        ("s2_r43e4c2_ens2_map", "r43_ens4_tok768_cons2", ("fics_dev6", "nat6"), sc_ens2, "map", 0.0),
    ]

    for tname, pool_pref, suites, smap, mode, thr in configs:
        for sname in suites:
            in_p = pathlib.Path(proto["stage1_files"][f"{pool_pref}_{sname}"]["path"])
            out_p = RAW_DIR / f"stage1_qwen3_r49_{tname}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for ln in in_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = copy.deepcopy(json.loads(ln))
                    r["target"] = tname
                    if r["task"] == "six_class":
                        cands = []
                        for b in r["predictions_in_scope"]:
                            bb = [float(v) for v in b["bbox_xyxy"]]
                            sc = smap[_box_key(sname, r["case_id"], bb)]
                            if mode == "keep_lbl":
                                if sc["p_none"] < thr:
                                    cands.append({"label": b["label"], "bbox_xyxy": bb, "score": 1.0 - sc["p_none"]})
                            elif mode == "map":
                                if sc["best_cls"] != "none":
                                    cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})
                            elif mode == "map_thr":
                                if sc["best_cls"] != "none" and sc["best_p"] >= thr:
                                    cands.append({"label": sc["best_cls"], "bbox_xyxy": bb, "score": sc["best_p"]})
                        fused = _greedy_nms_scored(cands, same_iou, cross_iou)
                        r["predictions_in_scope"] = fused
                        r["duplicate_count"] = count_duplicates(fused)
                        r["explicit_empty"] = bool(len(fused) == 0)
                        if sname != "phone2":
                            r["merged_visual_tokens"] = 576
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    print("R49_APPLY_STAGE2_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "score_crops", "apply_stage2"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "score_crops":
        do_score_crops(args.arg)
    else:
        do_apply_stage2()


if __name__ == "__main__":
    main()
