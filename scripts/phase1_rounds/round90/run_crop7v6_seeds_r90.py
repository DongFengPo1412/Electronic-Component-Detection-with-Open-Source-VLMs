"""Qwen3-VL-2B-Instruct Round 90 Multi-Seed Stage-2 Hard-Mined Crop7-v6 (s202, s303):
- --seed {s202,s303} --phase train: Warm-start from matched R80 qwen3_crop7_v4_{seed} on R88's 1,440 real-mined crops
  (120 updates, grad_accum=12, LR 6e-5->1e-5, BF16 unquantized vision).
- --seed {s202,s303} --phase infer: Evaluate on frozen R84 2,428 views (607 R83 proposals x 4 rotations, bs=8, use_model_defaults=False).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R80_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
CORPUS_P = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\corpus\crop7_v6_hardmine_1440.json")

R90_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213")
ADAPTERS_DIR = R90_CACHE / "adapters"
RAW_DIR = R90_CACHE / "raw"

SEED_MAP = {"s202": 202, "s303": 303}
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")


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


def do_train(seed_tag: str) -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57")
    seed = SEED_MAP[seed_tag]
    adapter_out = ADAPTERS_DIR / f"qwen3_r90_crop7v6_{seed_tag}"
    meta_p = RAW_DIR / f"r90_crop7v6_{seed_tag}_train_meta.json"
    r80_adapter = R80_CACHE / "adapters" / f"qwen3_crop7_v4_{seed_tag}"
    r80_meta_p = R80_CACHE / "raw" / f"r80_crop7v4_{seed_tag}_train_meta.json"

    if meta_p.is_file() and (adapter_out / "adapter_model.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(adapter_out / "adapter_model.safetensors") == m.get("lora_sha256"):
            print(f"[crop7_v6_{seed_tag}] Already completed & SHA-verified, skipping.", flush=True)
            print(f"TRAIN_CROP7V6_{seed_tag.upper()}_OK wall={m['train_wall_s']}s loss_end={m['loss_last3'][-1]['loss']} peak={m['peak_vram_mib']}", flush=True)
            return

    r80_meta = json.loads(r80_meta_p.read_text(encoding="utf-8"))
    assert sha256_file(r80_adapter / "adapter_model.safetensors") == r80_meta["lora_sha256"]
    adapter_out.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads(CORPUS_P.read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1440
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": "cuda:0"},
    )
    assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n)
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(r80_adapter), is_trainable=True)
    model.enable_input_require_grads()
    model.train()

    merger_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("merger" in n)]
    assert len(merger_lora_params) >= 8
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[crop7_v6_{seed_tag}] Warm-start from R80 {seed_tag} verified | trainable={len(trainable)} merger={len(merger_lora_params)}", flush=True)

    init_sd = get_peft_model_state_dict(model)
    init_sha = sha256_state_dict(init_sd)
    init_merger_sha = sha256_state_dict({k: v for k, v in init_sd.items() if "merger" in k})

    lr_max, lr_min = 6e-5, 1e-5
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr_max, weight_decay=0.0)
    grad_accum = 12
    total_updates = math.ceil(len(crops) / grad_accum)
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)
    order = list(crops)
    rng.shuffle(order)

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    step_logs: List[Dict[str, Any]] = []
    merger_nonzero = 0

    for bi in range(total_updates):
        u = bi + 1
        lr_now = lr_max * (u / warmup) if u <= warmup else lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        chunk = order[bi * grad_accum : (bi + 1) * grad_accum]
        denom = float(len(chunk))
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for ex in chunk:
            ip = Path(ex["image_path"])
            assert_not_sealed_board(ex["board_id"])
            assert ex["board_id"] not in FORBIDDEN_IN_TRAIN
            assert sha256_file(ip) == ex["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": ex["prompt"]}]}]
            f_msgs = [
                {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": ex["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": ex["target_label"]}]},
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
        m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_lora_params if p.grad is not None))
        if m_gn > 0.0:
            merger_nonzero += 1
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        optimizer.step()
        step_logs.append({"u": u, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4), "lr": round(lr_now, 7)})
        if u == 5:
            pk = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            print(f"[crop7_v6_{seed_tag}] step 5 peak_vram_mib={pk:.1f} loss={step_logs[-1]['loss']}", flush=True)
        if u % 20 == 0 or u == total_updates:
            print(f"[crop7_v6_{seed_tag}] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    end_sd = get_peft_model_state_dict(model)
    assert sha256_state_dict(end_sd) != init_sha
    assert sha256_state_dict({k: v for k, v in end_sd.items() if "merger" in k}) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(adapter_out))
    meta = {
        "arm": f"qwen3_r90_crop7v6_{seed_tag}",
        "seed": seed,
        "warmstart_from": str(r80_adapter),
        "steps": total_updates,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unquantized": True,
        "merger_lora_tensors": len(merger_lora_params),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(adapter_out / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_CROP7V6_{seed_tag.upper()}_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer(seed_tag: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    adapter_out = ADAPTERS_DIR / f"qwen3_r90_crop7v6_{seed_tag}"
    train_meta_p = RAW_DIR / f"r90_crop7v6_{seed_tag}_train_meta.json"
    out_jsonl = RAW_DIR / f"r90_v6_{seed_tag}_rot4_calls.jsonl"
    meta_p = RAW_DIR / f"r90_v6_{seed_tag}_rot4_meta.json"

    tr_meta = json.loads(train_meta_p.read_text(encoding="utf-8"))
    assert sha256_file(adapter_out / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["views"]) == 2428
    views = doc["views"]

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    rem = [v for v in views if v["view_id"] not in existing]
    load_s, bs, oom_fb, peak_vram = 0.0, 8, 0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
        processor.tokenizer.padding_side = "left"
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = None
        for attempt in range(2):
            try:
                base_model = AutoModelForImageTextToText.from_pretrained(
                    QWEN3_DIR, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
                )
                break
            except OSError:
                gc.collect()
                if attempt == 1:
                    raise
                time.sleep(2.0)

        model = PeftModel.from_pretrained(base_model, str(adapter_out), is_trainable=False).eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        gen_cfg = GenerationConfig(
            max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
            eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        idx = 0
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            while idx < len(rem):
                chunk = rem[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for v in chunk:
                        ip = Path(v["image_path"])
                        assert_not_sealed_board(v["board_id"])
                        assert_not_sealed_path(ip)
                        assert sha256_file(ip) == v["image_sha256"]
                        with Image.open(ip) as im:
                            rgb = im.convert("RGB")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                        rgbs.append(rgb)
                    inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
                    prompt_len = int(inputs["input_ids"].shape[1])
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    with torch.inference_mode():
                        gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True, use_model_defaults=False)
                    torch.cuda.synchronize()
                    per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 4)
                    for bi, v in enumerate(chunk):
                        raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        conf = extract_7class_confidence(gen_out.scores[0][bi], first_tok_ids, parsed["pred_label"])
                        row = {
                            "call_id": f"qwen3_r90_v6_{seed_tag}_rot4__{v['view_id']}",
                            "arm": f"qwen3_r90_v6_{seed_tag}_rot4",
                            "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                            "side_id": v["side_id"], "board_id": v["board_id"],
                            "batch_size": len(chunk), "gpu_s_amortized": per_s, "raw_clean_text": raw_clean,
                            **parsed, **conf,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[v["view_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 400 < bs or len(existing) == 2428:
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[v6_{seed_tag}_rot4] {len(existing)}/2428 gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 4 if bs > 4 else (2 if bs > 2 else 1)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen3_r90_v6_{seed_tag}_rot4",
        "seed": SEED_MAP[seed_tag],
        "pixel_edge": 200704,
        "load_s": load_s,
        "total_infer_s": tot_gpu_s,
        "calls": len(all_rows),
        "effective_batch_size": bs,
        "oom_fallbacks": oom_fb,
        "peak_vram_mib": peak_vram,
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_CROP7V6_{seed_tag.upper()}_ROT4_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", choices=("s202", "s303"), required=True)
    parser.add_argument("--phase", choices=("train", "infer"), required=True)
    args = parser.parse_args()
    if args.phase == "train":
        do_train(args.seed)
    else:
        do_infer(args.seed)


if __name__ == "__main__":
    main()
