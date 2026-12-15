"""Qwen2-VL-2B-Instruct & DeepSeek-VL-1.3B-Chat Round 82 Track B:
Pure FICS-DSLR -> FPIC12 Zero-Shot Cross-Domain Evaluation (12 windows, 189 GT).
Strict env isolation: NEVER add dependency-overlay; must run on base transformers 4.46.x.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R76_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import parse_deepseek_json_output, parse_qwen2_native_output, same_class_nms  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402
from prepare_r76_corpora import render_redbox_crop_aug  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"

Q2_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
Q2_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
Q2_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
Q2_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")

DS_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\ds_sub384_s1")
DS_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_ds_sub384_s1_train_meta.json")
DS_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_crop7_v2")
DS_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw\r74_ds_crop7_v2_train_meta.json")

R82_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213")
INPUTS_DIR = R82_CACHE / "inputs"
RAW_DIR = R82_CACHE / "raw"
CROPS_DIR = R82_CACHE / "stage2_crops"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
CROP7_V4_PROMPT = (
    "Classify the electronic component inside the red box in this zoomed PCB crop. "
    "Use package and pin cues: capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often dark with printed digits), "
    "inductor (wire coil, ferrite bead, or chunky shielded core), "
    "diode (2-terminal body with cathode stripe/band), "
    "transistor (3-terminal SOT-23/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip), or "
    "background (empty PCB/via/pad/misaligned). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def parse_crop7_label(raw_clean: str) -> Dict[str, Any]:
    s = str(raw_clean or "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return {"pred_label": s, "parse_status": "ok"}
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return {"pred_label": lbl, "parse_status": "extracted"}
    return {"pred_label": "parse_fail", "parse_status": "parse_fail"}


def extract_7class_confidence(step0_logits, first_tok_ids: Dict[str, int], pred_label: str) -> Dict[str, Any]:
    import torch

    logits = step0_logits.float()
    probs_full = torch.softmax(logits, dim=-1)
    idx_list = [first_tok_ids[k] for k in VALID_7]
    sub_logits = torch.stack([logits[idx] for idx in idx_list])
    sub_probs = torch.softmax(sub_logits, dim=-1).tolist()
    p7 = {lbl: float(p) for lbl, p in zip(VALID_7, sub_probs)}
    sorted_p = sorted(p7.values(), reverse=True)
    return {
        "p_pred_7": round(p7.get(pred_label, 0.0), 6),
        "p_fg_7": round(1.0 - p7["background"], 6),
        "p_bg_7": round(p7["background"], 6),
        "p_pred_full": round(float(probs_full[first_tok_ids[pred_label]]) if pred_label in first_tok_ids else 0.0, 6),
        "margin_top2": round(float(sorted_p[0] - sorted_p[1]), 6),
        "probs_7": {k: round(v, 6) for k, v in p7.items()},
    }


def do_q2_s1() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    s1_jsonl = RAW_DIR / "r82_fpic12_q2_s1_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_q2_s1_meta.json"
    s2_in_p = INPUTS_DIR / "r82_fpic12_q2_s2_inputs_only.json"
    if meta_p.is_file() and s2_in_p.is_file() and s1_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 12 and sha256_file(s1_jsonl) == m.get("calls_sha256"):
            print("[fpic12_q2_s1] Already completed, skipping.", flush=True)
            return

    tr_meta = json.loads(Q2_S1_META.read_text(encoding="utf-8"))
    assert sha256_file(Q2_S1_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(Q2_S1_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r82_fpic12_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    windows = doc["windows"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=451584)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(Q2_S1_ADAPTER), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(Q2_S1_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_id = int(base_gen.eos_token_id[0] if isinstance(base_gen.eos_token_id, list) else base_gen.eos_token_id)
    gen_cfg = GenerationConfig(
        max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_count = 0
    s2_props: List[Dict[str, Any]] = []
    out_dir = CROPS_DIR / "fpic12_q2"
    out_dir.mkdir(parents=True, exist_ok=True)

    with s1_jsonl.open("w", encoding="utf-8") as f:
        for i, w in enumerate(windows):
            ip = Path(w["image_path"])
            assert_not_sealed_board(w["family"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == w["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] == eos_id)
            trunc = bool((not eos_hit) and len(toks) >= 512)
            if trunc:
                trunc_count += 1
            raw_special = processor.decode(toks, skip_special_tokens=False)
            parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
            f.write(
                json.dumps(
                    {
                        "call_id": f"fpic12_q2_s1__{w['case_id']}",
                        "arm": "qwen2_r82_fpic12_cross",
                        "case_id": w["case_id"],
                        "window_id": w["window_id"],
                        "family": w["family"],
                        "gen_tokens": len(toks),
                        "eos_hit": eos_hit,
                        "truncated": trunc,
                        "gpu_s": gpu_s,
                        "raw_special_text": raw_special,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            mapped = []
            for it in parsed["items"]:
                nx1, ny1, nx2, ny2 = [max(0.0, min(1000.0, float(v))) for v in it["norm_box"]]
                px1, py1, px2, py2 = [round(v * 768.0 / 1000.0, 2) for v in (nx1, ny1, nx2, ny2)]
                if px2 > px1 + 1.0 and py2 > py1 + 1.0:
                    mapped.append({"label": it["label"], "bbox": [px1, py1, px2, py2], "score": 1.0})
            post_nms = same_class_nms(mapped, iou_thresh=0.50)
            for idx, box in enumerate(post_nms):
                cid = f"q2_fpic_{w['window_id']}_p{idx:04d}"
                cp = out_dir / f"{cid}.png"
                render_redbox_crop_aug(rgb, box["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(cp, format="PNG")
                s2_props.append(
                    {
                        "crop_id": cid,
                        "case_id": w["case_id"],
                        "window_id": w["window_id"],
                        "family": w["family"],
                        "orig_label": box["label"],
                        "bbox": box["bbox"],
                        "score": box["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )
            print(f"[fpic12_q2_s1] {i + 1}/12 {w['window_id']} st={parsed['parse_status']} n_nms={len(post_nms)} {gpu_s}s", flush=True)

    s2_in_p.write_text(json.dumps({"gt_included": False, "total": len(s2_props), "proposals": s2_props}, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": "qwen2_r82_fpic12_cross_s1",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": 12,
        "truncated_calls": trunc_count,
        "total_stage2_proposals": len(s2_props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(s1_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_Q2_S1_OK calls=12 props={len(s2_props)} infer_s={meta['total_infer_s']}s", flush=True)


def do_q2_s2() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    out_jsonl = RAW_DIR / "r82_fpic12_q2_s2_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_q2_s2_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[fpic12_q2_s2] Already completed, skipping.", flush=True)
            return

    doc = json.loads((INPUTS_DIR / "r82_fpic12_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    props = doc["proposals"]
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {"arm": "qwen2_r82_fpic12_cross", "load_s": 0.0, "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl)}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    tr_meta = json.loads(Q2_S2_META.read_text(encoding="utf-8"))
    assert sha256_file(Q2_S2_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(Q2_S2_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
    assert len(set(first_tok_ids.values())) == 7

    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(Q2_S2_ADAPTER), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(Q2_S2_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, p in enumerate(props):
            ip = Path(p["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = processor.decode(gen_out.sequences[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            conf = extract_7class_confidence(gen_out.scores[0][0], first_tok_ids, parsed["pred_label"])
            f.write(
                json.dumps(
                    {
                        "call_id": f"fpic12_q2_s2__{p['crop_id']}",
                        "arm": "qwen2_r82_fpic12_cross",
                        "case_id": p["case_id"],
                        "crop_id": p["crop_id"],
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                        **conf,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()

    meta = {
        "arm": "qwen2_r82_fpic12_cross",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_Q2_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}s", flush=True)


def do_ds_s1() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    assert transformers.__version__.startswith("4.46")
    s1_jsonl = RAW_DIR / "r82_fpic12_ds_s1_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_ds_s1_meta.json"
    s2_in_p = INPUTS_DIR / "r82_fpic12_ds_s2_inputs_only.json"
    if meta_p.is_file() and s2_in_p.is_file() and s1_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 48 and sha256_file(s1_jsonl) == m.get("calls_sha256"):
            print("[fpic12_ds_s1] Already completed, skipping.", flush=True)
            return

    tr_meta = json.loads(DS_S1_META.read_text(encoding="utf-8"))
    assert sha256_file(DS_S1_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(DS_S1_ADAPTER / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    doc = json.loads((INPUTS_DIR / "r82_fpic12_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    subtiles = doc["ds_subtiles"]
    windows_by_cid = {w["case_id"]: w for w in doc["windows"]}
    assert len(subtiles) == 48

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(DS_S1_ADAPTER), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(DS_S1_ADAPTER / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_count = 0
    boxes_by_cid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with s1_jsonl.open("w", encoding="utf-8") as f:
        for i, st in enumerate(subtiles):
            ip = Path(st["image_path"])
            assert_not_sealed_board(st["family"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == st["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{st['prompt']}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=eos_id, bos_token_id=tok.bos_token_id, eos_token_id=eos_id,
                    max_new_tokens=256, do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = gen_out[0].cpu().tolist()
            eos_hit = bool(toks and toks[-1] == eos_id)
            trunc = bool((not eos_hit) and len(toks) >= 256)
            if trunc:
                trunc_count += 1
            raw_clean = tok.decode(toks, skip_special_tokens=True)
            parsed = parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)
            ox, oy = st["offset_xy"]
            for it in parsed["items"]:
                x1, y1, x2, y2 = [max(0.0, min(1000.0, float(v))) for v in it["norm_box"]]
                bx1 = round(ox + x1 * 384.0 / 1000.0, 2)
                by1 = round(oy + y1 * 384.0 / 1000.0, 2)
                bx2 = round(ox + x2 * 384.0 / 1000.0, 2)
                by2 = round(oy + y2 * 384.0 / 1000.0, 2)
                if bx2 > bx1 + 1.0 and by2 > by1 + 1.0:
                    boxes_by_cid[st["case_id"]].append(
                        {
                            "label": it["label"],
                            "bbox": [bx1, by1, bx2, by2],
                            "score": 1.0,
                        }
                    )
            f.write(
                json.dumps(
                    {
                        "call_id": f"fpic12_ds_s1__{st['window_id']}_q{st['quad_index']}",
                        "arm": "deepseek_r82_fpic12_cross",
                        "case_id": st["case_id"],
                        "window_id": st["window_id"],
                        "quad_index": st["quad_index"],
                        "gen_tokens": len(toks),
                        "eos_hit": eos_hit,
                        "truncated": trunc,
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if (i + 1) % 16 == 0 or i + 1 == 48:
                print(f"[fpic12_ds_s1] {i + 1}/48 {st['window_id']}_q{st['quad_index']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    out_dir = CROPS_DIR / "fpic12_ds"
    out_dir.mkdir(parents=True, exist_ok=True)
    s2_props: List[Dict[str, Any]] = []
    for cid, w in windows_by_cid.items():
        post_nms = same_class_nms(boxes_by_cid.get(cid, []), iou_thresh=0.50)
        if not post_nms:
            continue
        with Image.open(w["image_path"]) as im:
            rgb = im.convert("RGB")
            for idx, box in enumerate(post_nms):
                crop_id = f"ds_fpic_{w['window_id']}_p{idx:04d}"
                cp = out_dir / f"{crop_id}.png"
                render_redbox_crop(rgb, box["bbox"], out_size=320, context_scale=2.5, min_side=128.0).save(cp, format="PNG")
                s2_props.append(
                    {
                        "crop_id": crop_id,
                        "case_id": cid,
                        "window_id": w["window_id"],
                        "family": w["family"],
                        "orig_label": box["label"],
                        "bbox": box["bbox"],
                        "score": box["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )

    s2_in_p.write_text(json.dumps({"gt_included": False, "total": len(s2_props), "proposals": s2_props}, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": "deepseek_r82_fpic12_cross_s1",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": 48,
        "truncated_calls": trunc_count,
        "total_stage2_proposals": len(s2_props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(s1_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_DS_S1_OK calls=48 props={len(s2_props)} infer_s={meta['total_infer_s']}s", flush=True)


def do_ds_s2() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    assert transformers.__version__.startswith("4.46")
    out_jsonl = RAW_DIR / "r82_fpic12_ds_s2_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_ds_s2_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[fpic12_ds_s2] Already completed, skipping.", flush=True)
            return

    doc = json.loads((INPUTS_DIR / "r82_fpic12_ds_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    props = doc["proposals"]
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {"arm": "deepseek_r82_fpic12_cross", "load_s": 0.0, "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl), "gt_read_during_inference": False}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("FPIC12_DS_S2_OK calls=0 infer_s=0.0s", flush=True)
        return

    tr_meta = json.loads(DS_S2_META.read_text(encoding="utf-8"))
    assert sha256_file(DS_S2_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(DS_S2_ADAPTER / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(DS_S2_ADAPTER), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(DS_S2_ADAPTER / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in props:
            ip = Path(p["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{CROP7_PROMPT}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=eos_id, bos_token_id=tok.bos_token_id, eos_token_id=eos_id,
                    max_new_tokens=16, do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = tok.decode(gen_out[0].cpu().tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"fpic12_ds_s2__{p['crop_id']}",
                        "arm": "deepseek_r82_fpic12_cross",
                        "case_id": p["case_id"],
                        "crop_id": p["crop_id"],
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()

    meta = {
        "arm": "deepseek_r82_fpic12_cross",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_DS_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fpic12_q2_s1", "fpic12_q2_s2", "fpic12_ds_s1", "fpic12_ds_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("fpic12_q2_s1", "fpic12_q2_s2", "fpic12_ds_s1", "fpic12_ds_s2"):
            print(f"=== Subprocess R82 Q2/DS [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("Q2_DS_FPIC12_R82_OK", flush=True)
    elif args.phase == "fpic12_q2_s1":
        do_q2_s1()
    elif args.phase == "fpic12_q2_s2":
        do_q2_s2()
    elif args.phase == "fpic12_ds_s1":
        do_ds_s1()
    elif args.phase == "fpic12_ds_s2":
        do_ds_s2()


if __name__ == "__main__":
    main()
