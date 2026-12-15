"""DeepSeek-VL-1.3B-Chat Round 75:
Native 384x384 sub-tile Stage-1 (warm-started from R74 ds_zoom256_box)
+ frozen R74 ds_crop7_v2 (80.85%) Stage-2 pure single-model pipeline on unseen s20_front.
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

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_deepseek_json_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402

DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"
R74_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters")
R74_RAW = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw")
R75_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213")
ADAPTERS_DIR = R75_CACHE / "adapters"
RAW_DIR = R75_CACHE / "raw"
CORPUS_DIR = R75_CACHE / "corpus"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")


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


def do_train_s1() -> None:
    from einops import rearrange
    import numpy as np
    import torch
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from transformers import get_cosine_schedule_with_warmup
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    arm_dir = ADAPTERS_DIR / "ds_sub384_s1"
    arm_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    seed = 75
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_doc = json.loads((CORPUS_DIR / "ds_sub384_train_400.json").read_text(encoding="utf-8"))
    items = train_doc["rows"]
    assert len(items) == 400

    warm_dir = R74_ADAPTERS / "ds_zoom256_box"
    warm_meta = json.loads((R74_RAW / "r74_ds_zoom256_box_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(warm_dir / "adapter_model.safetensors") == warm_meta["lora_sha256"]
    assert sha256_file(warm_dir / "aligner_bf16.safetensors") == warm_meta["aligner_sha256"]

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

    model.aligner.load_state_dict(load_file(str(warm_dir / "aligner_bf16.safetensors")), strict=True)
    model.language_model = PeftModel.from_pretrained(model.language_model, str(warm_dir), is_trainable=True)

    aligner_params = []
    for p in model.aligner.parameters():
        p.data = p.data.float()
        p.requires_grad = True
        aligner_params.append(p)
    model.aligner.train()
    model.language_model.config.use_cache = False
    model.language_model.gradient_checkpointing_enable()
    model.language_model.train()

    vision_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()})
    aligner_init_sha = sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.aligner.state_dict().items()})
    lora_init_sha = sha256_state_dict(get_peft_model_state_dict(model.language_model))

    encoded: List[Dict[str, Any]] = []
    for it in items:
        assert_not_sealed_board(it["board_id"])
        ip = Path(it["image_path"])
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
        conv = [
            {"role": "User", "content": f"<image_placeholder>{it['prompt']}", "images": ["img"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = processor(conversations=conv, images=[rgb], force_batchify=True)
        plen = int(prep.input_ids.shape[1])
        ans_ids = tok.encode(it["target"], add_special_tokens=False) + [eos_id]
        target_t = torch.tensor([ans_ids], dtype=torch.long)
        n_sup = len(ans_ids)
        full_ids = torch.cat([prep.input_ids, target_t], dim=1)
        full_attn = torch.cat([prep.attention_mask, torch.ones((1, n_sup), dtype=prep.attention_mask.dtype)], dim=1)
        full_seq_m = torch.cat([prep.images_seq_mask, torch.zeros((1, n_sup), dtype=torch.bool)], dim=1)
        labels = torch.full_like(full_ids, -100)
        labels[0, plen:] = target_t[0]
        encoded.append(
            {
                "input_ids": full_ids,
                "attention_mask": full_attn,
                "pixel_values": prep.pixel_values,
                "images_seq_mask": full_seq_m,
                "images_emb_mask": prep.images_emb_mask,
                "labels": labels,
            }
        )

    epochs = 2
    grad_accum = 8
    steps_per_ep = math.ceil(len(encoded) / grad_accum)
    total_steps = epochs * steps_per_ep
    warmup = max(1, int(round(total_steps * 0.1)))

    lora_params = [p for p in model.language_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": 2e-4}, {"params": aligner_params, "lr": 1e-4}],
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    all_trainable = lora_params + aligner_params

    torch.cuda.reset_peak_memory_stats(0)
    rng = random.Random(seed)
    step_logs: List[Dict[str, Any]] = []
    aligner_nonzero = 0
    u = 0

    for ep in range(epochs):
        order = list(encoded)
        rng.shuffle(order)
        for bi in range(steps_per_ep):
            u += 1
            chunk = order[bi * grad_accum : (bi + 1) * grad_accum]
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
                (out.loss / denom).backward()
                losses.append(lv)
            a_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in aligner_params if p.grad is not None))
            if a_gn > 0.0:
                aligner_nonzero += 1
            gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
            assert math.isfinite(gn) and gn > 0.0
            optimizer.step()
            scheduler.step()
            step_logs.append({"u": u, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "a_gn": round(a_gn, 4)})
            if u % 25 == 0 or u == total_steps:
                print(f"[ds_sub384_s1] step {u}/{total_steps} loss={step_logs[-1]['loss']} a_gn={step_logs[-1]['a_gn']}", flush=True)

    assert sha256_state_dict({k: v.to(torch.bfloat16) for k, v in model.vision_model.state_dict().items()}) == vision_init_sha
    aligner_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.aligner.state_dict().items()}
    assert sha256_state_dict(aligner_bf16) != aligner_init_sha and aligner_nonzero > 0
    assert sha256_state_dict(get_peft_model_state_dict(model.language_model)) != lora_init_sha

    model.language_model.save_pretrained(str(arm_dir))
    a_path = arm_dir / "aligner_bf16.safetensors"
    save_file(aligner_bf16, str(a_path))
    meta = {
        "arm": "ds_sub384_s1",
        "warm_start": "r74_ds_zoom256_box",
        "epochs": epochs,
        "steps": total_steps,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "aligner_nonzero_steps": aligner_nonzero,
        "lora_sha256": sha256_file(arm_dir / "adapter_model.safetensors"),
        "aligner_sha256": sha256_file(a_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    (RAW_DIR / "r75_ds_sub384_s1_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_DS_SUB384_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer_s1() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    arm_dir = ADAPTERS_DIR / "ds_sub384_s1"
    tr_meta = json.loads((RAW_DIR / "r75_ds_sub384_s1_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(arm_dir / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(arm_dir / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    doc = json.loads((CORPUS_DIR / "ds_sub384_s20_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    tiles = doc["tiles"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(arm_dir), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(arm_dir / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    out_jsonl = RAW_DIR / "r75_ds_sub384_s1_calls.jsonl"
    tile_parsed_items: Dict[int, List[Dict[str, Any]]] = {}
    tile_specs = [TileSpec(**t["tile_spec"]) for t in tiles]

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_count = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for t in tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{t['prompt']}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=prep.attention_mask,
                    pad_token_id=eos_id,
                    bos_token_id=tok.bos_token_id,
                    eos_token_id=eos_id,
                    max_new_tokens=256,
                    do_sample=False,
                    use_cache=True,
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
            tidx = int(t["tile_index"])
            tile_parsed_items[tidx] = parsed["items"]
            f.write(
                json.dumps(
                    {
                        "call_id": f"ds_sub384_s1__s20_front_T{tidx:03d}",
                        "arm": "deepseek_r75_sub384_s1",
                        "model_key": "deepseek",
                        "tile_index": tidx,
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
            if tidx % 25 == 0 or tidx == len(tiles) - 1:
                print(f"[ds_sub384_s1_infer] T{tidx:03d}/{len(tiles)} tok={len(toks)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    # Reconstruct GT-free & render 320px crops for frozen R74 ds_crop7_v2
    recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed_items, iou_thresh=0.50)
    (RAW_DIR / "r75_ds_sub384_s1_proposals.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    crops_dir = CORPUS_DIR / "stage2_crops" / "ds"
    crops_dir.mkdir(parents=True, exist_ok=True)
    stage2_items: List[Dict[str, Any]] = []
    with Image.open(S20_TIF) as im:
        board_rgb = im.convert("RGB")
        for idx, p in enumerate(recon["post_nms_boxes"]):
            cid = f"ds_s20_p{idx:04d}"
            crop_img = render_redbox_crop(board_rgb, p["bbox"], out_size=320, context_scale=2.5, min_side=128.0)
            cp = crops_dir / f"{cid}.png"
            crop_img.save(cp, format="PNG")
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

    s2_in_p = CORPUS_DIR / "r75_ds_stage2_inputs_only.json"
    s2_in_p.write_text(
        json.dumps({"gt_included": False, "side_id": "s20_front", "proposals": stage2_items}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "deepseek_r75_sub384_s1",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(tiles),
        "truncated_calls": trunc_count,
        "reconstructed_counts": recon["counts"],
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r75_ds_sub384_s1_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_DS_SUB384_S1_OK calls={len(tiles)} post_nms={recon['counts']['post_nms']} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    s2_doc = json.loads((CORPUS_DIR / "r75_ds_stage2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r75_ds_sub384_s2_calls.jsonl"
    meta_p = RAW_DIR / "r75_ds_sub384_s2_infer_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {
            "arm": "deepseek_r75_sub384_2stage_pure",
            "stage2_adapter": "r74_ds_crop7_v2",
            "gt_read_during_inference": False,
            "exact_reload_verified": True,
            "load_s": 0.0,
            "total_infer_s": 0.0,
            "calls": 0,
            "peak_vram_mib": 0.0,
            "calls_sha256": sha256_file(out_jsonl),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("INFER_DS_SUB384_S2_OK calls=0 infer_s=0.0", flush=True)
        return

    ds_crop_dir = R74_ADAPTERS / "ds_crop7_v2"
    ds_crop_meta = json.loads((R74_RAW / "r74_ds_crop7_v2_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ds_crop_dir / "adapter_model.safetensors") == ds_crop_meta["lora_sha256"]
    assert sha256_file(ds_crop_dir / "aligner_bf16.safetensors") == ds_crop_meta["aligner_sha256"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(ds_crop_dir), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(ds_crop_dir / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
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
                    inputs_embeds=inputs_embeds,
                    attention_mask=prep.attention_mask,
                    pad_token_id=tok.eos_token_id,
                    bos_token_id=tok.bos_token_id,
                    eos_token_id=tok.eos_token_id,
                    max_new_tokens=8,
                    do_sample=False,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = tok.decode(gen_out[0].cpu().tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"ds_crop7v2_r75__{p['crop_id']}",
                        "arm": "deepseek_r75_sub384_2stage_pure",
                        "crop_id": p["crop_id"],
                        "model_key": "deepseek",
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    meta = {
        "arm": "deepseek_r75_sub384_2stage_pure",
        "stage2_adapter": "r74_ds_crop7_v2",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_DS_SUB384_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train_s1", "infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("train_s1", "infer_s1", "infer_s2"):
            print(f"=== Subprocess DeepSeek R75 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("DEEPSEEK_SUB384_R75_OK", flush=True)
    elif args.phase == "train_s1":
        do_train_s1()
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
