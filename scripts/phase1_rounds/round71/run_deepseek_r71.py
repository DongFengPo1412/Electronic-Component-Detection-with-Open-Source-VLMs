"""DeepSeek-VL-1.3B-Chat Round 71 L1/L2 Ablation: LLM-LoRA vs Aligner+LLM-LoRA (isolated subprocesses)."""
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

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_path
from dslr_lib_r70 import parse_quadrant_r70, parse_yes_no_r70

DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"
R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R71_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213")
TRAIN_JSON = R71_CACHE / "train_corpus" / "deepseek_l1_l2_train.json"
ADAPTERS_DIR = R71_CACHE / "adapters"
RAW_DIR = R71_CACHE / "raw"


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


def do_train(arm: str) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import get_cosine_schedule_with_warmup
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    train_aligner = arm == "ds_aligner_llm"
    arm_dir = ADAPTERS_DIR / f"deepseek_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    train_doc = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    samples = list(train_doc["samples"])
    seed = 71
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(
        DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)

    for p in model.vision_model.parameters():
        p.requires_grad = False
    model.vision_model.eval()

    aligner_params = []
    for p in model.aligner.parameters():
        if train_aligner:
            p.data = p.data.float()
            p.requires_grad = True
            aligner_params.append(p)
        else:
            p.requires_grad = False
    model.aligner.train() if train_aligner else model.aligner.eval()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)
    model.language_model.config.use_cache = False
    model.language_model.gradient_checkpointing_enable()
    if not train_aligner:
        model.language_model.enable_input_require_grads()
    model.language_model.train()

    vision_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()})
    aligner_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.aligner.state_dict().items()})
    lora_init_sha = sha256_state_dict(get_peft_model_state_dict(model.language_model))

    # Pre-tokenize/encode all training samples cleanly (images are 384x384 compact tensors)
    encoded: List[Dict[str, Any]] = []
    for s in samples:
        ip = Path(s["image_path"])
        assert_not_sealed_path(ip)
        assert sha256_file(ip) == s["image_sha256"]
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
        conv = [
            {"role": "User", "content": f"<image_placeholder>{s['prompt']}", "images": ["img"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = processor(conversations=conv, images=[rgb], force_batchify=True)
        plen = int(prep.input_ids.shape[1])
        ans_ids = tok.encode(s["target_text"], add_special_tokens=False) + [eos_id]
        target_t = torch.tensor([ans_ids], dtype=torch.long)
        n_sup = len(ans_ids)

        full_ids = torch.cat([prep.input_ids, target_t], dim=1)
        full_attn = torch.cat([prep.attention_mask, torch.ones((1, n_sup), dtype=prep.attention_mask.dtype)], dim=1)
        full_seq_m = torch.cat([prep.images_seq_mask, torch.zeros((1, n_sup), dtype=torch.bool)], dim=1)
        labels = torch.full_like(full_ids, -100)
        labels[0, plen:] = target_t[0]
        assert (labels[0, :plen] == -100).all().item()
        encoded.append(
            {
                "sample_id": s["sample_id"],
                "input_ids": full_ids,
                "attention_mask": full_attn,
                "pixel_values": prep.pixel_values,
                "images_seq_mask": full_seq_m,
                "images_emb_mask": prep.images_emb_mask,
                "labels": labels,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(encoded)
    grad_accum = 8
    total_steps = math.ceil(len(encoded) / grad_accum)
    warmup_steps = max(1, int(round(total_steps * 0.1)))

    lora_params = [p for p in model.language_model.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": 2e-4}]
    if train_aligner:
        param_groups.append({"params": aligner_params, "lr": 1e-4})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    torch.cuda.reset_peak_memory_stats(0)
    optimizer.zero_grad()
    all_trainable = lora_params + aligner_params
    step_logs: List[Dict[str, Any]] = []
    aligner_nonzero_steps = 0

    for step_idx in range(total_steps):
        chunk = encoded[step_idx * grad_accum : (step_idx + 1) * grad_accum]
        denom = float(len(chunk))
        losses = []
        for ex in chunk:
            input_ids = ex["input_ids"].to("cuda:0")
            attn_mask = ex["attention_mask"].to("cuda:0")
            pixel_values = ex["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
            img_seq_mask = ex["images_seq_mask"].to("cuda:0")
            img_emb_mask = ex["images_emb_mask"].to("cuda:0")
            labels = ex["labels"].to("cuda:0")

            if train_aligner:
                from einops import rearrange

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    bs, n_img = pixel_values.shape[0:2]
                    images = rearrange(pixel_values, "b n c h w -> (b n) c h w")
                    with torch.no_grad():
                        vis_feats = model.vision_model(images)
                    images_embeds = model.aligner(vis_feats)
                    images_embeds = rearrange(images_embeds, "(b n) t d -> b (n t) d", b=bs, n=n_img)
                    emb_mask_flat = rearrange(img_emb_mask, "b n t -> b (n t)")
                    safe_ids = input_ids.clone()
                    safe_ids[safe_ids < 0] = 0
                    inputs_embeds = model.language_model.get_input_embeddings()(safe_ids).clone()
                    inputs_embeds[img_seq_mask] = images_embeds[emb_mask_flat].to(inputs_embeds.dtype)
                    out = model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
            else:
                with torch.no_grad():
                    inputs_embeds = model.prepare_inputs_embeds(
                        input_ids=input_ids,
                        pixel_values=pixel_values,
                        images_seq_mask=img_seq_mask,
                        images_emb_mask=img_emb_mask,
                    )
                inputs_embeds = inputs_embeds.detach().requires_grad_(True)
                out = model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
            lv = float(out.loss.detach().item())
            if not math.isfinite(lv):
                raise FloatingPointError(f"Non-finite loss at step {step_idx}")
            (out.loss / denom).backward()
            losses.append(lv)

        a_gn = 0.0
        if train_aligner:
            a_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in aligner_params if p.grad is not None))
            if a_gn > 0.0:
                aligner_nonzero_steps += 1
        total_gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        assert math.isfinite(total_gn) and total_gn > 0.0
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        step_logs.append({"step": step_idx + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(total_gn, 4), "aligner_gn": round(a_gn, 4)})
        if (step_idx + 1) % 10 == 0 or step_idx + 1 == total_steps:
            print(f"[{arm}] step {step_idx+1}/{total_steps} loss={step_logs[-1]['loss']} gn={step_logs[-1]['gn']} a_gn={step_logs[-1]['aligner_gn']}", flush=True)

    vision_end_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()})
    aligner_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.aligner.state_dict().items()}
    aligner_end_sha = sha256_state_dict(aligner_bf16)
    lora_end_sha = sha256_state_dict(get_peft_model_state_dict(model.language_model))

    assert vision_end_sha == vision_init_sha, "Vision encoder unexpectedly mutated!"
    assert lora_end_sha != lora_init_sha, "LoRA weights failed to update!"
    if train_aligner:
        assert aligner_end_sha != aligner_init_sha and aligner_nonzero_steps > 0, "Aligner failed to update!"
    else:
        assert aligner_end_sha == aligner_init_sha, "Aligner mutated when frozen!"

    model.language_model.save_pretrained(str(arm_dir))
    aligner_sf_path = arm_dir / "aligner_bf16.safetensors"
    if train_aligner:
        save_file(aligner_bf16, str(aligner_sf_path))

    adapter_sf = arm_dir / "adapter_model.safetensors"
    train_meta = {
        "arm": arm,
        "train_aligner": train_aligner,
        "samples": len(encoded),
        "steps": total_steps,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unchanged": vision_end_sha == vision_init_sha,
        "lora_sha256": sha256_file(adapter_sf),
        "aligner_sha256": sha256_file(aligner_sf_path) if train_aligner else aligner_end_sha,
        "aligner_nonzero_steps": aligner_nonzero_steps,
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / f"r71_{arm}_train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    print(f"TRAIN_OK {arm} wall={train_meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={train_meta['peak_vram_mib']}", flush=True)


def do_infer(arm: str) -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    train_meta = json.loads((RAW_DIR / f"r71_{arm}_train_meta.json").read_text(encoding="utf-8"))
    arm_dir = ADAPTERS_DIR / f"deepseek_{arm}"
    assert sha256_file(arm_dir / "adapter_model.safetensors") == train_meta["lora_sha256"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(
        DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.language_model = PeftModel.from_pretrained(model.language_model, str(arm_dir), is_trainable=False)
    if train_meta["train_aligner"]:
        a_sf = arm_dir / "aligner_bf16.safetensors"
        assert sha256_file(a_sf) == train_meta["aligner_sha256"]
        model.aligner.load_state_dict(load_file(str(a_sf)), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    r70_in = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    assert r70_in.get("gt_included") is False
    tok = processor.tokenizer
    eos_set = {int(tok.eos_token_id)}
    l1_tpl = "Does this PCB image contain any {cls}? Answer with a single word: Yes or No."
    l2_tpl = "In which quadrant is the {cls} located? Answer strictly one of: top-left, top-right, bottom-left, bottom-right, or none."

    queries: List[Dict[str, Any]] = []
    for q in r70_in["deepseek_l1_presence"]:
        queries.append({**q, "workstream": "deepseek_l1_presence", "max_tok": 16, "prompt": l1_tpl.format(cls=q["target_class"])})
    for q in r70_in["deepseek_l2_quadrant"]:
        queries.append({**q, "workstream": "deepseek_l2_quadrant", "max_tok": 24, "prompt": l2_tpl.format(cls=q["target_class"])})

    torch.cuda.reset_peak_memory_stats(0)
    out_jsonl = RAW_DIR / f"r71_{arm}_calls.jsonl"
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for q in queries:
            ip = Path(q["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == q["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [
                {"role": "User", "content": f"<image_placeholder>{q['prompt']}", "images": ["img"]},
                {"role": "Assistant", "content": ""},
            ]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=prep.attention_mask,
                    pad_token_id=tok.eos_token_id,
                    bos_token_id=tok.bos_token_id,
                    eos_token_id=tok.eos_token_id,
                    max_new_tokens=q["max_tok"],
                    do_sample=False,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = gen_out[0].cpu().tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            raw_clean = tok.decode(toks, skip_special_tokens=True)
            parsed = parse_yes_no_r70(raw_clean) if q["workstream"] == "deepseek_l1_presence" else parse_quadrant_r70(raw_clean)
            row = {
                "call_id": f"{arm}__{q['query_id']}",
                "query_id": q["query_id"],
                "workstream": q["workstream"],
                "arm": arm,
                "model_key": "deepseek",
                "model_name": "DeepSeek-VL-1.3B-Chat",
                "target_class": q["target_class"],
                "image_sha256": q["image_sha256"],
                "gpu_s": gpu_s,
                "gen_tokens": len(toks),
                "eos_hit": eos_hit,
                "raw_clean_text": raw_clean,
                "raw_sha256": sha256_text(raw_clean),
                "parsed": parsed,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    infer_meta = {
        "arm": arm,
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "total_calls": len(queries),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / f"r71_{arm}_infer_meta.json").write_text(json.dumps(infer_meta, indent=2), encoding="utf-8")
    print(f"INFER_OK {arm} calls={len(queries)} infer_s={infer_meta['total_infer_s']} peak={infer_meta['peak_vram_mib']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("ds_llm_only", "ds_aligner_llm", "all"), default="all")
    parser.add_argument("--phase", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()

    if args.arm == "all":
        for a in ("ds_llm_only", "ds_aligner_llm"):
            for ph in ("train", "infer"):
                print(f"=== Subprocess DeepSeek R71: {a} [{ph}] ===", flush=True)
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", a, "--phase", ph], check=True)
        print("DEEPSEEK_R71_BOTH_ARMS_OK", flush=True)
    elif args.phase == "all":
        for ph in ("train", "infer"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", args.arm, "--phase", ph], check=True)
    elif args.phase == "train":
        do_train(args.arm)
    else:
        do_infer(args.arm)


if __name__ == "__main__":
    main()
