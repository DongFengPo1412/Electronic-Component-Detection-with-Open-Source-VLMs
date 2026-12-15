"""Qwen2-VL-2B-Instruct Round 76:
Scaled 600-tile Stage-1 (exact frozen R75 q3_s1_train_600 corpus, 4-bit LLM LoRA + FP32 visual.merger)
+ frozen R74 qwen2_crop7_v2 Stage-2 pure single-model pipeline on unseen s20_front.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# IMPORTANT: Do NOT insert Qwen3 dependency-overlay for Qwen2 (uses base env transformers 4.46.3)
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen2_native_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402
from vision_float_dtype import guard_float_input_dtype  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
MIN_PIXELS, MAX_PIXELS = 65536, 451584

R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R74_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters")
R74_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw")
R75_CORPUS_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")
R76_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213")
ADAPTER_DIR = R76_CACHE / "adapters" / "qwen2_s1_600"
RAW_DIR = R76_CACHE / "raw"
CORPUS_DIR = R76_CACHE / "corpus"

S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_state_dict(sd: Dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def format_qwen2_native(boxes: List[Dict[str, Any]]) -> str:
    if not boxes:
        return "[]"
    return "".join(
        f"<|object_ref_start|>{b['label']}<|object_ref_end|><|box_start|>({int(b['bbox_2d'][0])},{int(b['bbox_2d'][1])}),({int(b['bbox_2d'][2])},{int(b['bbox_2d'][3])})<|box_end|>"
        for b in boxes
    )


def parse_crop7_label(raw_clean: str) -> Dict[str, Any]:
    s = str(raw_clean or "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return {"pred_label": s, "parse_status": "ok"}
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return {"pred_label": lbl, "parse_status": "extracted"}
    return {"pred_label": "parse_fail", "parse_status": "parse_fail"}


def do_train_s1() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import save_file
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(R75_CORPUS_600.read_text(encoding="utf-8"))["rows"]
    assert len(corpus) == 600
    seed = 76
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.enable_input_require_grads()

    llm_params, merger_params = [], []
    for name, p in model.named_parameters():
        if "visual.merger" in name:
            assert p.is_floating_point()
            p.data = p.data.float()
            p.requires_grad = True
            merger_params.append(p)
        elif "visual." in name:
            p.requires_grad = False
        elif p.requires_grad:
            llm_params.append(p)

    model.train()
    init_lora_sha = sha256_state_dict(get_peft_model_state_dict(model))
    init_merger_sha = sha256_state_dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in model.base_model.model.visual.merger.state_dict().items()})
    optimizer = bnb.optim.PagedAdamW8bit(
        [{"params": llm_params, "lr": 2e-4, "base_lr": 2e-4}, {"params": merger_params, "lr": 5e-5, "base_lr": 5e-5}],
        weight_decay=0.0,
    )

    epochs = 2
    grad_accum = 8
    steps_per_ep = math.ceil(len(corpus) / grad_accum)
    total_updates = epochs * steps_per_ep
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)
    pe_dtypes = set()
    merger_nonzero = 0
    step_logs: List[Dict[str, Any]] = []

    with ExitStack() as stack:
        stack.enter_context(guard_float_input_dtype(model.base_model.model.visual))

        def pe_hook(_m, hook_args):
            v = hook_args[0]
            assert v.is_floating_point(), f"Invalid patch_embed dtype: {v.dtype}"
            pe_dtypes.add(str(v.dtype))

        h = model.base_model.model.visual.patch_embed.register_forward_pre_hook(pe_hook)
        stack.callback(h.remove)
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        u = 0

        for ep in range(epochs):
            order = list(corpus)
            rng.shuffle(order)
            for bi in range(steps_per_ep):
                u += 1
                mult = (u / warmup) if u <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup))))
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * mult
                chunk = order[bi * grad_accum : (bi + 1) * grad_accum]
                denom = float(len(chunk))
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for ex in chunk:
                    ip = Path(ex["image_path"])
                    assert_not_sealed_board(ex["board_id"])
                    target_text = format_qwen2_native(ex["boxes"])
                    with Image.open(ip) as im:
                        rgb = im.convert("RGB")
                    p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                    f_msgs = [
                        {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]},
                        {"role": "assistant", "content": [{"type": "text", "text": target_text}]},
                    ]
                    sp = processor.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
                    sf = processor.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)
                    ipe = processor(text=[sp], images=[rgb], padding=True, return_tensors="pt")
                    infe = processor(text=[sf], images=[rgb], padding=True, return_tensors="pt")
                    plen, flen = int(ipe["input_ids"].shape[1]), int(infe["input_ids"].shape[1])
                    labels = infe["input_ids"].clone()
                    labels[:, :plen] = -100
                    tail = infe["input_ids"][0, plen:].tolist()
                    assert eos_id in tail
                    er = tail.index(eos_id)
                    if plen + er + 1 < flen:
                        labels[:, plen + er + 1 :] = -100
                    dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in infe.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**dev, labels=labels.to("cuda:0"))
                    lv = float(out.loss.detach().item())
                    if not math.isfinite(lv):
                        raise FloatingPointError(f"Non-finite loss at step={u}")
                    (out.loss / denom).backward()
                    losses.append(lv)
                m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_params if p.grad is not None))
                if m_gn > 0.0:
                    merger_nonzero += 1
                gn = float(torch.nn.utils.clip_grad_norm_(llm_params + merger_params, 1.0).item())
                assert math.isfinite(gn) and gn > 0.0
                optimizer.step()
                step_logs.append({"u": u, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
                if u % 25 == 0 or u == total_updates:
                    print(f"[qwen2_s1_600] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha
    assert sha256_state_dict(merger_bf16) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(ADAPTER_DIR))
    m_path = ADAPTER_DIR / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(m_path))

    meta = {
        "arm": "qwen2_r76_s1_600",
        "epochs": epochs,
        "steps": total_updates,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "merger_sha256": sha256_file(m_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r76_qwen2_s1_600_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_QWEN2_600_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer_s1() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    tr_meta = json.loads((RAW_DIR / "r76_qwen2_s1_600_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(ADAPTER_DIR / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    doc = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    s20_tiles = doc["s20_front_t768"]["tiles"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(ADAPTER_DIR / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=eos_raw,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    out_jsonl = RAW_DIR / "r76_qwen2_s1_600_calls.jsonl"
    tile_parsed_items: Dict[int, List[Dict[str, Any]]] = {}
    spec_fields = set(TileSpec.__dataclass_fields__.keys())
    tile_specs = [TileSpec(**{k: v for k, v in t.items() if k in spec_fields}) for t in s20_tiles]

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_count = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for t in s20_tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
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
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= 768)
            if trunc:
                trunc_count += 1
            raw_special = processor.decode(toks, skip_special_tokens=False)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
            tidx = int(t["tile_index"])
            tile_parsed_items[tidx] = parsed["items"]
            f.write(
                json.dumps(
                    {
                        "call_id": f"qwen2_s1_600__s20_front_T{tidx:03d}",
                        "arm": "qwen2_r76_s1_600",
                        "model_key": "qwen2",
                        "tile_index": tidx,
                        "gen_tokens": len(toks),
                        "eos_hit": eos_hit,
                        "truncated": trunc,
                        "gpu_s": gpu_s,
                        "raw_special_text": raw_special,
                        "raw_clean_text": raw_clean,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if tidx % 10 == 0 or tidx == len(s20_tiles) - 1:
                print(f"[qwen2_s1_600_infer] T{tidx:03d}/{len(s20_tiles)} tok={len(toks)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed_items, iou_thresh=0.50)
    (RAW_DIR / "r76_qwen2_s1_600_proposals.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    # Render 320x320 context=2.5 min_side=128 crops matching frozen R74 qwen2_crop7_v2
    crops_dir = CORPUS_DIR / "q2_stage2_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    stage2_items: List[Dict[str, Any]] = []
    with Image.open(S20_TIF) as im:
        board_rgb = im.convert("RGB")
        for idx, p in enumerate(recon["post_nms_boxes"]):
            cid = f"q2_s20_p{idx:04d}"
            cp = crops_dir / f"{cid}.png"
            render_redbox_crop(board_rgb, p["bbox"], out_size=320, context_scale=2.5, min_side=128.0).save(cp, format="PNG")
            stage2_items.append(
                {
                    "crop_id": cid,
                    "orig_label": p["label"],
                    "bbox": p["bbox"],
                    "score": p["score"],
                    "image_path": str(cp),
                    "image_sha256": sha256_file(cp),
                }
            )

    (CORPUS_DIR / "r76_q2_stage2_inputs_only.json").write_text(
        json.dumps({"gt_included": False, "side_id": "s20_front", "proposals": stage2_items}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen2_r76_s1_600",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(s20_tiles),
        "truncated_calls": trunc_count,
        "reconstructed_counts": recon["counts"],
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r76_qwen2_s1_600_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_600_S1_OK calls={len(s20_tiles)} post_nms={recon['counts']['post_nms']} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    s2_doc = json.loads((CORPUS_DIR / "r76_q2_stage2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r76_qwen2_s1_600_s2_calls.jsonl"
    meta_p = RAW_DIR / "r76_qwen2_s1_600_s2_infer_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {
            "arm": "qwen2_r76_s1_600_2stage_pure",
            "stage2_adapter": "r74_qwen2_crop7_v2",
            "gt_read_during_inference": False,
            "exact_reload_verified": True,
            "load_s": 0.0,
            "total_infer_s": 0.0,
            "calls": 0,
            "peak_vram_mib": 0.0,
            "calls_sha256": sha256_file(out_jsonl),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("INFER_QWEN2_600_S2_OK calls=0 infer_s=0.0", flush=True)
        return

    q2_crop_dir = R74_ADAPTERS / "qwen2_crop7_v2"
    q2_crop_meta = json.loads((R74_RAW / "r74_qwen2_crop7_v2_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(q2_crop_dir / "adapter_model.safetensors") == q2_crop_meta["lora_sha256"]
    assert sha256_file(q2_crop_dir / "visual_merger_bf16.safetensors") == q2_crop_meta["merger_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(q2_crop_dir), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(q2_crop_dir / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in props:
            ip = Path(p["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"qwen2_crop7v2_r76__{p['crop_id']}",
                        "arm": "qwen2_r76_s1_600_2stage_pure",
                        "crop_id": p["crop_id"],
                        "model_key": "qwen2",
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    meta = {
        "arm": "qwen2_r76_s1_600_2stage_pure",
        "stage2_adapter": "r74_qwen2_crop7_v2",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_600_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train_s1", "infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("train_s1", "infer_s1", "infer_s2"):
            print(f"=== Subprocess Qwen2 S1-600 R76 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN2_S1_600_R76_OK", flush=True)
    elif args.phase == "train_s1":
        do_train_s1()
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
