"""Qwen3-VL-2B-Instruct Round 72 Equal-Budget Table B 240-Tile SFT & unseen s20_front inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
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
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from dslr_lib_r70 import parse_qwen3_json_output

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R71_TABLEB_JSON = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213\train_corpus\tableB_train_sft_240.json")
R72_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round72-20261213")
ADAPTER_DIR = R72_CACHE / "adapters" / "qwen3_tableB_240"
RAW_DIR = R72_CACHE / "raw"

COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    'Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: '
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] '
    "with integer coordinates in [0,1000], or [] if none."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_state_dict(sd: Dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def format_tableB_compact(targets: List[Dict[str, Any]]) -> str:
    if not targets:
        return "[]"
    arr = [{"bbox_2d": [int(v) for v in t["bbox_norm1000"]], "label": t["label"]} for t in targets]
    return json.dumps(arr, separators=(",", ":"))


def do_train() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57"), f"Wrong transformers overlay: {transformers.__version__}"
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(R71_TABLEB_JSON.read_text(encoding="utf-8"))["tiles"]
    assert len(corpus) == 240
    seed = 71
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(
        QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824}
    )
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        ),
    )
    model.enable_input_require_grads()
    model.train()

    init_lora_sha = sha256_state_dict(get_peft_model_state_dict(model))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=2e-4, weight_decay=0.0)

    epochs = 2
    grad_accum = 8
    steps_per_epoch = math.ceil(len(corpus) / grad_accum)
    total_updates = epochs * steps_per_epoch
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)

    torch.cuda.reset_peak_memory_stats(0)
    t_start = time.perf_counter()
    step_logs: List[Dict[str, Any]] = []
    u_step = 0

    for ep in range(epochs):
        order = list(corpus)
        rng.shuffle(order)
        for b_i in range(steps_per_epoch):
            u_step += 1
            if u_step <= warmup:
                lr_now = 2e-4 * (u_step / warmup)
            else:
                prog = (u_step - warmup) / max(1, total_updates - warmup)
                lr_now = 2e-5 + 0.5 * (2e-4 - 2e-5) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            chunk = order[b_i * grad_accum : (b_i + 1) * grad_accum]
            denom = float(len(chunk))
            optimizer.zero_grad(set_to_none=True)
            losses = []

            for ex in chunk:
                ip = Path(ex["image_path"])
                assert_not_sealed_board(ex["board_id"])
                assert sha256_file(ip) == ex["image_sha256"]
                target_text = format_tableB_compact(ex["targets"])
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
                f_msgs = [
                    {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target_text}]},
                ]
                sp = processor.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
                sf = processor.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)
                ip_enc = processor(text=[sp], images=[rgb], padding=True, return_tensors="pt")
                inf_enc = processor(text=[sf], images=[rgb], padding=True, return_tensors="pt")
                plen, flen = int(ip_enc["input_ids"].shape[1]), int(inf_enc["input_ids"].shape[1])
                assert (inf_enc["input_ids"][0, :plen] == ip_enc["input_ids"][0]).all().item()
                labels = inf_enc["input_ids"].clone()
                labels[:, :plen] = -100
                tail = inf_enc["input_ids"][0, plen:].tolist()
                assert eos_id in tail
                eos_rel = tail.index(eos_id)
                if plen + eos_rel + 1 < flen:
                    labels[:, plen + eos_rel + 1 :] = -100

                dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in inf_enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev, labels=labels.to("cuda:0"))
                lv = float(out.loss.detach().item())
                if not math.isfinite(lv):
                    raise FloatingPointError(f"Non-finite loss at u_step={u_step}")
                (out.loss / denom).backward()
                losses.append(lv)

            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            assert math.isfinite(gn) and gn > 0.0
            optimizer.step()
            step_logs.append({"u": u_step, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4)})
            if u_step % 10 == 0 or u_step == total_updates:
                print(f"[qwen3_tableB] step {u_step}/{total_updates} loss={step_logs[-1]['loss']} gn={step_logs[-1]['gn']}", flush=True)

    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha, "Qwen3 LoRA failed to update!"
    model.save_pretrained(str(ADAPTER_DIR))

    meta = {
        "arm": "qwen3_tableB_240", "transformers_version": transformers.__version__,
        "epochs": epochs, "steps": total_updates, "train_wall_s": round(time.perf_counter() - t_start, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3], "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r72_qwen3_tableB_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_QWEN3_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    tr_meta = json.loads((RAW_DIR / "r72_qwen3_tableB_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824}
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    doc = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    s20_tiles = doc["s20_front_t768"]["tiles"]
    prompt_sha = sha256_text(COMPACT_T768_PROMPT)

    torch.cuda.reset_peak_memory_stats(0)
    out_jsonl = RAW_DIR / "r72_qwen3_tableB_s20_calls.jsonl"
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for t in s20_tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            thw = inputs["image_grid_thw"][0]
            vis_tok = int(thw[1].item() * thw[2].item() // 4)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= 512)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            row = {
                "call_id": f"qwen3_tableB_240__s20_front_T{int(t['tile_index']):03d}",
                "arm": "qwen3_tableB_240", "model_key": "qwen3", "model_name": "Qwen3-VL-2B-Instruct",
                "board_id": "s20", "side_id": "s20_front", "tile_index": int(t["tile_index"]),
                "image_sha256": t["image_sha256"], "prompt_sha256": prompt_sha,
                "vis_tokens": vis_tok, "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                "gpu_s": gpu_s, "raw_clean_text": raw_clean, "parsed": parsed,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if int(t["tile_index"]) % 10 == 0:
                print(f"[qwen3_tableB_infer] T{int(t['tile_index']):03d} vis={vis_tok} tok={len(toks)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    meta = {
        "arm": "qwen3_tableB_240", "gt_read_during_inference": False, "exact_reload_verified": True,
        "load_s": load_s, "total_infer_s": round(tot_gpu_s, 3), "calls": len(s20_tiles),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r72_qwen3_tableB_s20_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN3_OK calls={len(s20_tiles)} infer_s={meta['total_infer_s']} peak={meta['peak_vram_mib']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()
    if args.mode == "all":
        for m in ("train", "infer"):
            print(f"=== Subprocess Qwen3 Table B R72 [{m}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", m], check=True)
        print("QWEN3_TABLEB_R72_OK", flush=True)
    elif args.mode == "train":
        do_train()
    else:
        do_infer()


if __name__ == "__main__":
    main()
