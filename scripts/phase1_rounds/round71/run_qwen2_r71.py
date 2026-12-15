"""Qwen2-VL-2B-Instruct Round 71 Native-Tag SFT (4-bit LLM LoRA + BF16 visual.merger) & s20_front inference."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R70_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from dslr_lib_r70 import parse_qwen2_native_output
from vision_float_dtype import guard_float_input_dtype

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
MIN_PIXELS, MAX_PIXELS = 65536, 451584  # 576 merged visual tokens at 768x768

R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R71_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213")
TRAIN_CORPUS_JSON = R71_CACHE / "train_corpus" / "tableB_train_sft_240.json"
ADAPTER_DIR = R71_CACHE / "adapters" / "qwen2_r71_native_sft"
RAW_DIR = R71_CACHE / "raw"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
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


def format_qwen2_native_target(targets: List[Dict[str, Any]]) -> str:
    if not targets:
        return "[]"
    parts = []
    for t in targets:
        x1, y1, x2, y2 = [int(v) for v in t["bbox_norm1000"]]
        parts.append(f"<|object_ref_start|>{t['label']}<|object_ref_end|><|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>")
    return "".join(parts)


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

    corpus = json.loads(TRAIN_CORPUS_JSON.read_text(encoding="utf-8"))["tiles"]
    assert len(corpus) == 240
    seed = 71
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
        QWEN2_DIR,
        local_files_only=True,
        attn_implementation="sdpa",
        quantization_config=bnb_cfg,
        device_map={"": "cuda:0"},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.enable_input_require_grads()

    llm_params = []
    merger_params = []
    for name, p in model.named_parameters():
        if "visual.merger" in name:
            assert p.is_floating_point(), f"Expected float merger param {name}, got {p.dtype}"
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
        [
            {"params": llm_params, "lr": 2e-4, "base_lr": 2e-4},
            {"params": merger_params, "lr": 5e-5, "base_lr": 5e-5},
        ],
        weight_decay=0.0,
    )

    epochs = 2
    grad_accum = 8
    steps_per_epoch = math.ceil(len(corpus) / grad_accum)
    total_updates = epochs * steps_per_epoch
    warmup = max(1, int(round(total_updates * 0.1)))
    rng = random.Random(seed)
    eos_id = processor.tokenizer.eos_token_id

    pe_dtypes = set()
    merger_nonzero_steps = 0
    step_logs: List[Dict[str, Any]] = []

    with ExitStack() as stack:
        ginfo = stack.enter_context(guard_float_input_dtype(model.base_model.model.visual))
        assert ginfo["old_dtype"] in ("torch.uint8", "torch.bfloat16", "torch.float32")

        def pe_hook(_m, hook_args):
            v = hook_args[0]
            assert v.is_floating_point(), f"Invalid patch_embed dtype: {v.dtype}"
            pe_dtypes.add(str(v.dtype))

        h = model.base_model.model.visual.patch_embed.register_forward_pre_hook(pe_hook)
        stack.callback(h.remove)

        torch.cuda.reset_peak_memory_stats(0)
        t_start = time.perf_counter()
        u_step = 0
        for ep in range(epochs):
            order = list(corpus)
            rng.shuffle(order)
            for b_i in range(steps_per_epoch):
                u_step += 1
                if u_step <= warmup:
                    mult = u_step / warmup
                else:
                    prog = (u_step - warmup) / max(1, total_updates - warmup)
                    mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * mult

                chunk = order[b_i * grad_accum : (b_i + 1) * grad_accum]
                denom = float(len(chunk))
                optimizer.zero_grad(set_to_none=True)
                losses = []

                for ex in chunk:
                    ip = Path(ex["image_path"])
                    assert_not_sealed_board(ex["board_id"])
                    assert sha256_file(ip) == ex["image_sha256"]
                    target_text = format_qwen2_native_target(ex["targets"])
                    with Image.open(ip) as im:
                        rgb = im.convert("RGB")
                    p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                    f_msgs = [
                        {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]},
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

                m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_params if p.grad is not None))
                if m_gn > 0.0:
                    merger_nonzero_steps += 1
                all_trainable = llm_params + merger_params
                gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
                assert math.isfinite(gn) and gn > 0.0
                optimizer.step()
                step_logs.append({"u": u_step, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
                if u_step % 10 == 0 or u_step == total_updates:
                    print(f"[qwen2_r71] step {u_step}/{total_updates} loss={step_logs[-1]['loss']} gn={step_logs[-1]['gn']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    end_lora_sha = sha256_state_dict(get_peft_model_state_dict(model))
    end_merger_sha = sha256_state_dict(merger_bf16)
    assert end_lora_sha != init_lora_sha, "Qwen2 LoRA weights failed to update!"
    assert end_merger_sha != init_merger_sha and merger_nonzero_steps > 0, "Qwen2 visual.merger failed to update!"

    model.save_pretrained(str(ADAPTER_DIR))
    merger_sf_path = ADAPTER_DIR / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(merger_sf_path))

    train_meta = {
        "arm": "qwen2_r71_native_sft",
        "epochs": epochs,
        "steps": total_updates,
        "train_wall_s": round(time.perf_counter() - t_start, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes),
        "merger_nonzero_steps": merger_nonzero_steps,
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "merger_sha256": sha256_file(merger_sf_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r71_qwen2_train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    print(f"TRAIN_QWEN2_OK wall={train_meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={train_meta['peak_vram_mib']}", flush=True)


def do_infer() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    train_meta = json.loads((RAW_DIR / "r71_qwen2_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == train_meta["lora_sha256"]
    assert sha256_file(ADAPTER_DIR / "visual_merger_bf16.safetensors") == train_meta["merger_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    m_sd = load_file(str(ADAPTER_DIR / "visual_merger_bf16.safetensors"))
    model.base_model.model.visual.merger.load_state_dict(m_sd, strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=eos_raw,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    r70_in = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    assert r70_in.get("gt_included") is False
    s20_tiles = r70_in["s20_front_t768"]["tiles"]
    prompt_sha = sha256_text(QWEN2_NATIVE_PROMPT)

    pe_logs: List[Dict[str, Any]] = []

    def pe_hook(_m, hook_args):
        v = hook_args[0]
        assert v.is_floating_point(), f"Invalid patch_embed dtype: {v.dtype}"
        pe_logs.append({"dtype": str(v.dtype), "shape": list(v.shape)})

    h = model.base_model.model.visual.patch_embed.register_forward_pre_hook(pe_hook)
    torch.cuda.reset_peak_memory_stats(0)
    out_jsonl = RAW_DIR / "r71_qwen2_s20_calls.jsonl"
    tot_gpu_s = 0.0
    try:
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
                thw = inputs["image_grid_thw"][0]
                vis_tok = int(thw[1].item() * thw[2].item() // 4)
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, generation_config=gen_cfg)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                tot_gpu_s += gpu_s
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 512)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "call_id": f"qwen2_r71_native_sft__s20_front_T{int(t['tile_index']):03d}",
                    "workstream": "qwen2_r71_s20_t768",
                    "arm": "qwen2_r71_native_sft",
                    "model_key": "qwen2",
                    "model_name": "Qwen2-VL-2B-Instruct",
                    "board_id": "s20",
                    "side_id": "s20_front",
                    "tile_index": int(t["tile_index"]),
                    "image_sha256": t["image_sha256"],
                    "prompt_sha256": prompt_sha,
                    "vis_tokens": vis_tok,
                    "gen_tokens": len(toks),
                    "eos_hit": eos_hit,
                    "truncated": trunc,
                    "gpu_s": gpu_s,
                    "raw_text": raw_special,
                    "raw_clean_text": raw_clean,
                    "parsed": parsed,
                    "diag": {"patch_embed_in": pe_logs[-1] if pe_logs else None},
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if int(t["tile_index"]) % 10 == 0:
                    print(f"[qwen2_r71_infer] T{int(t['tile_index']):03d} vis={vis_tok} tok={len(toks)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)
    finally:
        h.remove()

    infer_meta = {
        "arm": "qwen2_r71_native_sft",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(s20_tiles),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_calls": len(pe_logs),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r71_qwen2_s20_meta.json").write_text(json.dumps(infer_meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_OK calls={len(s20_tiles)} infer_s={infer_meta['total_infer_s']} peak={infer_meta['peak_vram_mib']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()
    if args.mode == "all":
        for m in ("train", "infer"):
            print(f"=== Subprocess Qwen2 R71 [{m}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", m], check=True)
        print("QWEN2_R71_TRAIN_AND_INFER_OK", flush=True)
    elif args.mode == "train":
        do_train()
    else:
        do_infer()


if __name__ == "__main__":
    main()
