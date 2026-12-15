"""Qwen2-VL-2B-Instruct Round 73 Pure-VLM 7-Way 224px Crop Classifier (visual.merger + LLM LoRA)."""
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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from vision_float_dtype import guard_float_input_dtype

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R73_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round73-20261213")
ADAPTER_DIR = R73_CACHE / "adapters" / "qwen2_crop7"
RAW_DIR = R73_CACHE / "raw"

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


def parse_crop7_label(raw_clean: str) -> Dict[str, Any]:
    s = str(raw_clean or "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return {"pred_label": s, "parse_status": "ok"}
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return {"pred_label": lbl, "parse_status": "extracted"}
    return {"pred_label": "parse_fail", "parse_status": "parse_fail"}


def do_train() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import save_file
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads((R73_CACHE / "corpus" / "crop7_train_420.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 420
    seed = 73
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=50176, max_pixels=50176)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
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
    steps_per_ep = math.ceil(len(crops) / grad_accum)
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
            order = list(crops)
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
                    assert sha256_file(ip) == ex["image_sha256"]
                    with Image.open(ip) as im:
                        rgb = im.convert("RGB")
                    p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_PROMPT}]}]
                    f_msgs = [
                        {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_PROMPT}]},
                        {"role": "assistant", "content": [{"type": "text", "text": ex["target_text"]}]},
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
                    (out.loss / denom).backward()
                    losses.append(lv)
                m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_params if p.grad is not None))
                if m_gn > 0.0:
                    merger_nonzero += 1
                gn = float(torch.nn.utils.clip_grad_norm_(llm_params + merger_params, 1.0).item())
                assert math.isfinite(gn) and gn > 0.0
                optimizer.step()
                step_logs.append({"u": u, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
                if u % 20 == 0 or u == total_updates:
                    print(f"[qwen2_crop7] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha
    assert sha256_state_dict(merger_bf16) != init_merger_sha and merger_nonzero > 0
    model.save_pretrained(str(ADAPTER_DIR))
    m_path = ADAPTER_DIR / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(m_path))

    meta = {
        "arm": "qwen2_crop7", "steps": total_updates, "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes), "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"), "merger_sha256": sha256_file(m_path),
        "loss_first3": step_logs[:3], "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r73_qwen2_crop7_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_CROP7_QWEN2_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    tr_meta = json.loads((RAW_DIR / "r73_qwen2_crop7_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(ADAPTER_DIR / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=50176, max_pixels=50176)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(ADAPTER_DIR / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    ev_doc = json.loads((R73_CACHE / "corpus" / "r73_eval_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    items = [("qwen2_s20_proposals", x) for x in ev_doc["qwen2_s20_proposals"]] + [("s20_oracle_crop7_diag", x) for x in ev_doc["s20_oracle_crop7_diag"]]

    pe_count = 0

    def pe_hook(_m, hook_args):
        nonlocal pe_count
        assert hook_args[0].is_floating_point()
        pe_count += 1

    h = model.base_model.model.visual.patch_embed.register_forward_pre_hook(pe_hook)
    torch.cuda.reset_peak_memory_stats(0)
    out_jsonl = RAW_DIR / "r73_qwen2_crop7_calls.jsonl"
    tot_gpu_s = 0.0
    try:
        with out_jsonl.open("w", encoding="utf-8") as f:
            for i, (suite, item) in enumerate(items):
                ip = Path(item["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == item["image_sha256"]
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
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_crop7_label(raw_clean)
                f.write(json.dumps({
                    "call_id": f"qwen2_crop7__{suite}__{item['crop_id']}", "suite": suite, "crop_id": item["crop_id"],
                    "model_key": "qwen2", "gpu_s": gpu_s, "raw_clean_text": raw_clean, **parsed,
                }, ensure_ascii=False) + "\n")
                if (i + 1) % 60 == 0:
                    print(f"[qwen2_crop7_infer] {i+1}/{len(items)} {parsed['pred_label']} {gpu_s}s", flush=True)
    finally:
        h.remove()

    meta = {
        "arm": "qwen2_crop7", "gt_read_during_inference": False, "exact_reload_verified": True,
        "load_s": load_s, "total_infer_s": round(tot_gpu_s, 3), "calls": len(items),
        "patch_embed_float_calls": pe_count,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r73_qwen2_crop7_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_CROP7_QWEN2_OK calls={len(items)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()
    if args.mode == "all":
        for m in ("train", "infer"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", m], check=True)
        print("CROP7_QWEN2_R73_OK", flush=True)
    elif args.mode == "train":
        do_train()
    else:
        do_infer()


if __name__ == "__main__":
    main()
