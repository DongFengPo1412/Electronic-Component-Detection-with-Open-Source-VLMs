"""DeepSeek-VL-1.3B-Chat Round 72: L3 Single-Box Flip-Shift + Table B 240-Tile Equal-Budget SFT."""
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
from typing import Any, Dict, List, Optional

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

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from dslr_lib_r70 import parse_deepseek_json_output, strip_code_fences_any

DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"
R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R71_TABLEB_JSON = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213\train_corpus\tableB_train_sft_240.json")
R72_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round72-20261213")
R72_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round72-20261213")
ADAPTERS_DIR = R72_CACHE / "adapters"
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


def parse_l3_single_box(raw_clean: str) -> Dict[str, Any]:
    s = strip_code_fences_any(raw_clean).strip()
    low = s.lower()
    if low in ("null", "none", "absent", "[]", "{}"):
        return {"bbox_2d": None, "is_null": True, "parse_status": "null"}
    try:
        obj = json.loads(s)
        if obj is None:
            return {"bbox_2d": None, "is_null": True, "parse_status": "null"}
        if isinstance(obj, dict) and isinstance(obj.get("bbox_2d"), list) and len(obj["bbox_2d"]) == 4:
            bb = [float(v) for v in obj["bbox_2d"]]
            if all(math.isfinite(v) for v in bb):
                return {"bbox_2d": bb, "is_null": False, "parse_status": "ok"}
    except Exception:
        pass
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", s)
    if m:
        bb = [float(m.group(i)) for i in range(1, 5)]
        return {"bbox_2d": bb, "is_null": False, "parse_status": "regex_recovered"}
    return {"bbox_2d": None, "is_null": False, "parse_status": "parse_fail"}


def format_tableB_compact(targets: List[Dict[str, Any]]) -> str:
    if not targets:
        return "[]"
    arr = [{"bbox_2d": [int(v) for v in t["bbox_norm1000"]], "label": t["label"]} for t in targets]
    return json.dumps(arr, separators=(",", ":"))


def do_train(arm: str) -> None:
    from einops import rearrange
    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import get_cosine_schedule_with_warmup
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    arm_dir = ADAPTERS_DIR / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    seed = 71
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if arm == "ds_l3_single_box":
        raw_items = json.loads((R72_CACHE / "corpus" / "ds_l3_single_box_train.json").read_text(encoding="utf-8"))["samples"]
        train_pairs = [
            {"id": x["query_id"], "image_path": x["image_path"], "image_sha256": x["image_sha256"], "prompt": x["prompt"], "target": x["target_text"]}
            for x in raw_items
        ]
    else:
        raw_tiles = json.loads(R71_TABLEB_JSON.read_text(encoding="utf-8"))["tiles"]
        train_pairs = [
            {
                "id": t["tile_uid"], "board_id": t["board_id"],
                "image_path": t["image_path"], "image_sha256": t["image_sha256"],
                "prompt": COMPACT_T768_PROMPT, "target": format_tableB_compact(t["targets"]),
            }
            for t in raw_tiles
        ]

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
        p.data = p.data.float()
        p.requires_grad = True
        aligner_params.append(p)
    model.aligner.train()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none",
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)
    model.language_model.config.use_cache = False
    model.language_model.gradient_checkpointing_enable()
    model.language_model.train()

    vision_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()})
    aligner_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.aligner.state_dict().items()})
    lora_init_sha = sha256_state_dict(get_peft_model_state_dict(model.language_model))

    encoded: List[Dict[str, Any]] = []
    for item in train_pairs:
        ip = Path(item["image_path"])
        assert_not_sealed_path(ip)
        if "board_id" in item:
            assert_not_sealed_board(item["board_id"])
        assert sha256_file(ip) == item["image_sha256"]
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
        conv = [
            {"role": "User", "content": f"<image_placeholder>{item['prompt']}", "images": ["img"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = processor(conversations=conv, images=[rgb], force_batchify=True)
        plen = int(prep.input_ids.shape[1])
        ans_ids = tok.encode(item["target"], add_special_tokens=False) + [eos_id]
        target_t = torch.tensor([ans_ids], dtype=torch.long)
        n_sup = len(ans_ids)
        full_ids = torch.cat([prep.input_ids, target_t], dim=1)
        full_attn = torch.cat([prep.attention_mask, torch.ones((1, n_sup), dtype=prep.attention_mask.dtype)], dim=1)
        full_seq_m = torch.cat([prep.images_seq_mask, torch.zeros((1, n_sup), dtype=torch.bool)], dim=1)
        labels = torch.full_like(full_ids, -100)
        labels[0, plen:] = target_t[0]
        assert (labels[0, :plen] == -100).all().item()
        encoded.append({
            "input_ids": full_ids, "attention_mask": full_attn, "pixel_values": prep.pixel_values,
            "images_seq_mask": full_seq_m, "images_emb_mask": prep.images_emb_mask, "labels": labels,
        })

    epochs = 2
    grad_accum = 8
    steps_per_epoch = math.ceil(len(encoded) / grad_accum)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(round(total_steps * 0.1)))

    lora_params = [p for p in model.language_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": 2e-4}, {"params": aligner_params, "lr": 1e-4}], weight_decay=0.01
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    all_trainable = lora_params + aligner_params

    torch.cuda.reset_peak_memory_stats(0)
    rng = random.Random(seed)
    step_logs: List[Dict[str, Any]] = []
    aligner_nonzero = 0
    u_step = 0

    for ep in range(epochs):
        order = list(encoded)
        rng.shuffle(order)
        for b_i in range(steps_per_epoch):
            u_step += 1
            chunk = order[b_i * grad_accum : (b_i + 1) * grad_accum]
            denom = float(len(chunk))
            optimizer.zero_grad()
            losses = []
            for ex in chunk:
                input_ids = ex["input_ids"].to("cuda:0")
                attn_mask = ex["attention_mask"].to("cuda:0")
                pixel_values = ex["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
                img_seq_mask = ex["images_seq_mask"].to("cuda:0")
                img_emb_mask = ex["images_emb_mask"].to("cuda:0")
                labels = ex["labels"].to("cuda:0")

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

                lv = float(out.loss.detach().item())
                if not math.isfinite(lv):
                    raise FloatingPointError(f"Non-finite loss at step {u_step}")
                (out.loss / denom).backward()
                losses.append(lv)

            a_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in aligner_params if p.grad is not None))
            if a_gn > 0.0:
                aligner_nonzero += 1
            gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
            assert math.isfinite(gn) and gn > 0.0
            optimizer.step()
            scheduler.step()
            step_logs.append({"step": u_step, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "a_gn": round(a_gn, 4)})
            if u_step % 10 == 0 or u_step == total_steps:
                print(f"[{arm}] step {u_step}/{total_steps} loss={step_logs[-1]['loss']} gn={step_logs[-1]['gn']} a_gn={step_logs[-1]['a_gn']}", flush=True)

    vision_end_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()})
    aligner_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.aligner.state_dict().items()}
    assert vision_end_sha == vision_init_sha, "Vision encoder mutated!"
    assert sha256_state_dict(aligner_bf16) != aligner_init_sha and aligner_nonzero > 0, "Aligner failed to update!"
    assert sha256_state_dict(get_peft_model_state_dict(model.language_model)) != lora_init_sha, "LoRA failed to update!"

    model.language_model.save_pretrained(str(arm_dir))
    a_path = arm_dir / "aligner_bf16.safetensors"
    save_file(aligner_bf16, str(a_path))
    meta = {
        "arm": arm, "epochs": epochs, "steps": total_steps, "samples": len(encoded),
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unchanged": True, "aligner_nonzero_steps": aligner_nonzero,
        "lora_sha256": sha256_file(arm_dir / "adapter_model.safetensors"),
        "aligner_sha256": sha256_file(a_path),
        "loss_first3": step_logs[:3], "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / f"r72_{arm}_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_OK {arm} wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer(arm: str) -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    tr_meta = json.loads((RAW_DIR / f"r72_{arm}_train_meta.json").read_text(encoding="utf-8"))
    arm_dir = ADAPTERS_DIR / arm
    assert sha256_file(arm_dir / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(arm_dir / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(
        DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.language_model = PeftModel.from_pretrained(model.language_model, str(arm_dir), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(arm_dir / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_set = {int(tok.eos_token_id)}
    queries: List[Dict[str, Any]] = []
    if arm == "ds_l3_single_box":
        doc = json.loads((R72_CACHE / "corpus" / "ds_l3_test_inputs_only.json").read_text(encoding="utf-8"))
        assert doc.get("gt_included") is False
        for s in doc["samples"]:
            queries.append({
                "call_id": f"{arm}__{s['query_id']}", "query_id": s["query_id"],
                "tile_index": None, "image_path": s["image_path"], "image_sha256": s["image_sha256"],
                "prompt": s["prompt"], "max_tok": 64, "kind": "l3",
            })
        out_jsonl = RAW_DIR / "r72_ds_l3_calls.jsonl"
        meta_p = RAW_DIR / "r72_ds_l3_infer_meta.json"
    else:
        doc = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
        assert doc.get("gt_included") is False
        for t in doc["s20_front_t768"]["tiles"]:
            queries.append({
                "call_id": f"{arm}__s20_front_T{int(t['tile_index']):03d}",
                "query_id": f"s20_front_T{int(t['tile_index']):03d}",
                "tile_index": int(t["tile_index"]), "image_path": t["image_path"],
                "image_sha256": t["image_sha256"], "prompt": COMPACT_T768_PROMPT,
                "max_tok": 512, "kind": "det",
            })
        out_jsonl = RAW_DIR / "r72_ds_tableB_s20_calls.jsonl"
        meta_p = RAW_DIR / "r72_ds_tableB_s20_meta.json"

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, q in enumerate(queries):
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
            vis_tok = int(prep["images_seq_mask"].sum().item())
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                    max_new_tokens=q["max_tok"], do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = gen_out[0].cpu().tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= q["max_tok"])
            raw_clean = tok.decode(toks, skip_special_tokens=True)
            parsed = parse_l3_single_box(raw_clean) if q["kind"] == "l3" else parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)
            row = {
                "call_id": q["call_id"], "query_id": q["query_id"], "arm": arm,
                "model_key": "deepseek", "model_name": "DeepSeek-VL-1.3B-Chat",
                "tile_index": q["tile_index"], "image_sha256": q["image_sha256"],
                "vis_tokens": vis_tok, "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                "gpu_s": gpu_s, "raw_clean_text": raw_clean, "raw_sha256": sha256_text(raw_clean), "parsed": parsed,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"[{arm}_infer] {i+1}/{len(queries)} tok={len(toks)} st={parsed['parse_status']} {gpu_s}s", flush=True)

    meta = {
        "arm": arm, "gt_read_during_inference": False, "exact_reload_verified": True,
        "load_s": load_s, "total_infer_s": round(tot_gpu_s, 3), "calls": len(queries),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_OK {arm} calls={len(queries)} infer_s={meta['total_infer_s']} peak={meta['peak_vram_mib']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("ds_l3_single_box", "deepseek_tableB_240", "all"), default="all")
    parser.add_argument("--phase", choices=("train", "infer", "all"), default="all")
    args = parser.parse_args()
    if args.arm == "all":
        for a in ("ds_l3_single_box", "deepseek_tableB_240"):
            for ph in ("train", "infer"):
                print(f"=== Subprocess DeepSeek R72: {a} [{ph}] ===", flush=True)
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", a, "--phase", ph], check=True)
        print("DEEPSEEK_R72_OK", flush=True)
    elif args.phase == "all":
        for ph in ("train", "infer"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--arm", args.arm, "--phase", ph], check=True)
    elif args.phase == "train":
        do_train(args.arm)
    else:
        do_infer(args.arm)


if __name__ == "__main__":
    main()
