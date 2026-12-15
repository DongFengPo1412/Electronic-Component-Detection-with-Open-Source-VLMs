"""Qwen3-VL-2B-Instruct Round 76:
448x448 Crop7-v3 (1,080 crops, context=1.8, unquantized BF16 vision tower + merger/deepstack LoRA).
"""
from __future__ import annotations

import argparse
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

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R76_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213")
ADAPTER_DIR = R76_CACHE / "adapters" / "qwen3_crop7_v3"
RAW_DIR = R76_CACHE / "raw"
CORPUS_DIR = R76_CACHE / "corpus"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
MERGER_LORA_REGEX = r".*(language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2))$"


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
    import transformers
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57"), f"Wrong transformers version: {transformers.__version__}"
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads((CORPUS_DIR / "crop7_v3_train_1080.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1080
    seed = 76
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=bnb_cfg,
        device_map={"": "cuda:0"},
    )
    assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n), "Visual tower must stay unquantized!"
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=MERGER_LORA_REGEX),
    )
    model.enable_input_require_grads()
    model.train()

    merger_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("merger" in n)]
    assert len(merger_lora_params) >= 8, f"Expected >=8 visual merger LoRA tensors, got {len(merger_lora_params)}"
    print(f"[qwen3_crop7_v3] Unquantized vision tower verified | merger LoRA tensors={len(merger_lora_params)}", flush=True)

    init_sd = get_peft_model_state_dict(model)
    init_sha = sha256_state_dict(init_sd)
    init_merger_sha = sha256_state_dict({k: v for k, v in init_sd.items() if "merger" in k})

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=2e-4, weight_decay=0.0)

    epochs = 2
    grad_accum = 8
    steps_per_ep = math.ceil(len(crops) / grad_accum)
    total_updates = epochs * steps_per_ep
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    step_logs: List[Dict[str, Any]] = []
    merger_nonzero = 0
    u = 0

    for ep in range(epochs):
        order = list(crops)
        rng.shuffle(order)
        for bi in range(steps_per_ep):
            u += 1
            lr_now = 2e-4 * (u / warmup) if u <= warmup else 2e-5 + 0.5 * (2e-4 - 2e-5) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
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
            step_logs.append({"u": u, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
            if u % 30 == 0 or u == total_updates:
                print(f"[qwen3_crop7_v3] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    end_sd = get_peft_model_state_dict(model)
    assert sha256_state_dict(end_sd) != init_sha
    assert sha256_state_dict({k: v for k, v in end_sd.items() if "merger" in k}) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(ADAPTER_DIR))
    meta = {
        "arm": "qwen3_crop7_v3",
        "epochs": epochs,
        "steps": total_updates,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unquantized": True,
        "merger_lora_tensors": len(merger_lora_params),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r76_qwen3_crop7_v3_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_CROP7V3_QWEN3_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    tr_meta = json.loads((RAW_DIR / "r76_qwen3_crop7_v3_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False).eval()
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

    ev_doc = json.loads((CORPUS_DIR / "r76_q3_eval_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    items = [("qwen3_s20_proposals_448", x) for x in ev_doc["qwen3_s20_proposals_448"]] + [
        ("s20_oracle_crop7_diag_448", x) for x in ev_doc["s20_oracle_crop7_diag_448"]
    ]

    torch.cuda.reset_peak_memory_stats(0)
    out_jsonl = RAW_DIR / "r76_qwen3_crop7_v3_calls.jsonl"
    tot_gpu_s = 0.0
    vis_tok_seen = None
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
            if vis_tok_seen is None:
                thw = inputs["image_grid_thw"][0]
                vis_tok_seen = int(thw[1].item() * thw[2].item() // 4)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"qwen3_crop7v3__{suite}__{item['crop_id']}",
                        "suite": suite,
                        "crop_id": item["crop_id"],
                        "model_key": "qwen3",
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (i + 1) % 60 == 0 or i + 1 == len(items):
                print(f"[qwen3_crop7_v3_infer] {i + 1}/{len(items)} vis_tok={vis_tok_seen} last={parsed['pred_label']}", flush=True)

    meta = {
        "arm": "qwen3_crop7_v3",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "vis_tokens_per_crop": vis_tok_seen,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(items),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r76_qwen3_crop7_v3_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_CROP7V3_QWEN3_OK calls={len(items)} vis_tok={vis_tok_seen} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()
    if args.mode == "all":
        for m in ("train", "infer"):
            print(f"=== Subprocess Qwen3 Crop7-v3 R76 [{m}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", m], check=True)
        print("CROP7V3_QWEN3_R76_OK", flush=True)
    elif args.mode == "train":
        do_train()
    else:
        do_infer()


if __name__ == "__main__":
    main()
