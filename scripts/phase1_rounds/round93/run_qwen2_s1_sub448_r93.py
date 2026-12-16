"""Qwen2-VL-2B-Instruct Round 93 Matched-Scale 448x448 Stage-1 Fine-Tuning & Multi-Scale Stage-2:
- --phase train_s1: Warm-start R76 qwen2_s1_600 on 960 pure-train 448x448 sub-tiles (120 updates, grad_accum=8,
  FP32 visual.merger, guard_float_input_dtype, min_pixels=65536, max_pixels=200704).
- --phase infer_s1_sub448: Infer on R89 140 s20_front 448x448 sub-tiles, reconstruct global boxes, build Multi-Scale Union
  with R76 T768 s20_front proposals, render 448px ctx=1.8 Rot4 crops for R93 Sub448 proposals.
- --phase infer_s2_v4: Run frozen R81 qwen2_r81_crop7v4 (bs=4 with automatic bs=1 safety fallback) on Sub448 Rot4 crops.
- --phase infer_s2_v6: Run frozen R91 qwen2_r91_crop7v6 (bs=4 with automatic bs=1 safety fallback) on Sub448 Rot4 crops.
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; base transformers 4.46.x only.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R70_SCRIPTS, R80_SCRIPTS, R84_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import cleanroom_box_iou  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen2_native_output, reconstruct_board_from_tile_preds, same_class_nms  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402
from vision_float_dtype import guard_float_input_dtype  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R81_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R91_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\adapters\qwen2_r91_crop7v6")
R91_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_crop7v6_train_meta.json")

R81_Q2_550_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R89_SUB448_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213\inputs\r89_q2_s20_sub448_inputs_only.json")
S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")

R93_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213")
ADAPTER_S1 = R93_CACHE / "adapters" / "qwen2_r93_s1_sub448"
RAW_DIR = R93_CACHE / "raw"
INPUTS_DIR = R93_CACHE / "inputs"
CORPUS_P = R93_CACHE / "corpus" / "q2_s1_sub448_train_960.json"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)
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


def do_train_s1() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import load_file, save_file
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    meta_p = RAW_DIR / "r93_q2_s1_sub448_train_meta.json"
    if meta_p.is_file() and (ADAPTER_S1 / "adapter_model.safetensors").is_file() and (ADAPTER_S1 / "visual_merger_bf16.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            sha256_file(ADAPTER_S1 / "adapter_model.safetensors") == m.get("lora_sha256")
            and sha256_file(ADAPTER_S1 / "visual_merger_bf16.safetensors") == m.get("merger_sha256")
        ):
            print("[qwen2_r93_s1_sub448] Train already completed & SHA-verified, skipping.", flush=True)
            print(f"TRAIN_Q2_S1_SUB448_R93_OK wall={m['train_wall_s']}s loss_end={m['loss_last3'][-1]['loss']} peak={m['peak_vram_mib']}", flush=True)
            return

    r76_meta = json.loads(R76_S1_META.read_text(encoding="utf-8"))
    assert sha256_file(R76_S1_ADAPTER / "adapter_model.safetensors") == r76_meta["lora_sha256"]
    assert sha256_file(R76_S1_ADAPTER / "visual_merger_bf16.safetensors") == r76_meta["merger_sha256"]
    ADAPTER_S1.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = json.loads(CORPUS_P.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 960
    seed = 93
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=200704)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(R76_S1_ADAPTER), is_trainable=True)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(R76_S1_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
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
    assert len(merger_params) > 0 and len(llm_params) > 0
    model.train()

    init_lora_sha = sha256_state_dict(get_peft_model_state_dict(model))
    init_merger_sha = sha256_state_dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in model.base_model.model.visual.merger.state_dict().items()})
    print(f"[qwen2_r93_s1_sub448] Warm-start R76 verified | llm={len(llm_params)} merger={len(merger_params)}", flush=True)

    optimizer = bnb.optim.PagedAdamW8bit(
        [{"params": llm_params, "lr": 8e-5, "base_lr": 8e-5, "min_lr": 1e-5}, {"params": merger_params, "lr": 2.5e-5, "base_lr": 2.5e-5, "min_lr": 3e-6}],
        weight_decay=0.0,
    )
    grad_accum = 8
    total_updates = math.ceil(len(rows) / grad_accum)
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)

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

        for bi in range(total_updates):
            u = bi + 1
            for pg in optimizer.param_groups:
                if u <= warmup:
                    pg["lr"] = pg["base_lr"] * (u / warmup)
                else:
                    pg["lr"] = pg["min_lr"] + 0.5 * (pg["base_lr"] - pg["min_lr"]) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup)))
            chunk = order[bi * grad_accum : (bi + 1) * grad_accum]
            denom = float(len(chunk))
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for ex in chunk:
                ip = Path(ex["image_path"])
                assert_not_sealed_board(ex["board_id"])
                assert ex["board_id"] not in FORBIDDEN_IN_TRAIN
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == ex["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": ex["prompt"]}]}]
                f_msgs = [
                    {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": ex["prompt"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]},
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
            step_logs.append({"u": u, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
            if u == 5:
                pk = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                print(f"[qwen2_r93_s1_sub448] step 5 peak_vram_mib={pk:.1f} loss={step_logs[-1]['loss']}", flush=True)
            if u % 20 == 0 or u == total_updates:
                print(f"[qwen2_r93_s1_sub448] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha
    assert sha256_state_dict(merger_bf16) != init_merger_sha and merger_nonzero > 0
    model.save_pretrained(str(ADAPTER_S1))
    m_path = ADAPTER_S1 / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(m_path))

    meta = {
        "arm": "qwen2_r93_s1_sub448",
        "seed": seed,
        "warmstart_from": str(R76_S1_ADAPTER),
        "steps": total_updates,
        "min_pixels": 65536,
        "max_pixels": 200704,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_S1 / "adapter_model.safetensors"),
        "merger_sha256": sha256_file(m_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TRAIN_Q2_S1_SUB448_R93_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer_s1_sub448() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    tr_m = json.loads((RAW_DIR / "r93_q2_s1_sub448_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_S1 / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(ADAPTER_S1 / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads(R89_SUB448_IN.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["subtiles"]) == 140
    subtiles = doc["subtiles"]

    out_jsonl = RAW_DIR / "r93_q2_s20_sub448_s1_calls.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["sub_id"]] = r

    rem = [st for st in subtiles if st["sub_id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=200704)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_S1), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(ADAPTER_S1 / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
            eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            for st in rem:
                assert_not_sealed_board(st["board_id"])
                ip = Path(st["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == st["image_sha256"]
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
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 512)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "call_id": f"q2_r93_sub448__{st['sub_id']}",
                    "arm": "qwen2_r93_s20_sub448_s1",
                    "sub_id": st["sub_id"], "tile_index": int(st["tile_index"]),
                    "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                    "gpu_s": gpu_s, "raw_special_text": raw_special, "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[st["sub_id"]] = row
                if len(existing) % 20 == 0 or len(existing) == 140:
                    avg_s = round(sum(r["gpu_s"] for r in existing.values()) / len(existing), 2)
                    print(f"[q2_r93_s1_sub448] {len(existing)}/140 avg_s={avg_s}s last={len(parsed['items'])}/{gpu_s}s", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    spec_fields = set(TileSpec.__dataclass_fields__.keys())
    sub_specs = [TileSpec(**{k: v for k, v in st["tile_spec"].items() if k in spec_fields}) for st in subtiles]
    sub_parsed = {int(st["tile_index"]): existing[st["sub_id"]]["parsed"]["items"] for st in subtiles}
    recon = reconstruct_board_from_tile_preds(sub_specs, sub_parsed, iou_thresh=0.50)
    (RAW_DIR / "r93_q2_s20_sub448_proposals.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    # Render 448px ctx=1.8 Rot4 crops for all newly reconstructed Sub448 proposals
    crops_dir = INPUTS_DIR / "q2_s20_sub448_s2_rot4_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    rot4_views: List[Dict[str, Any]] = []
    sub448_props: List[Dict[str, Any]] = []
    with Image.open(S20_TIF) as im:
        board_rgb = im.convert("RGB")
        for idx, p in enumerate(recon["post_nms_boxes"]):
            cid = f"q2_r93_sub448_p{idx:04d}"
            sub448_props.append({"crop_id": cid, "side_id": "s20_front", "board_id": "s20", "orig_label": p["label"], "bbox": p["bbox"], "score": 1.0})
            for rot_tag in ("orig", "rot90", "rot180", "rot270"):
                cp = crops_dir / f"{cid}__{rot_tag}.png"
                if not cp.is_file():
                    render_redbox_crop_v5(
                        board_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=rot_tag, box_expand=0.0, box_width=3
                    ).save(cp, format="PNG")
                rot4_views.append({
                    "view_id": f"{cid}__{rot_tag}", "crop_id": cid, "view": rot_tag,
                    "side_id": "s20_front", "board_id": "s20", "orig_label": p["label"],
                    "bbox": p["bbox"], "image_path": str(cp), "image_sha256": sha256_file(cp),
                })

    (INPUTS_DIR / "r93_q2_s20_sub448_s2_rot4_inputs_only.json").write_text(
        json.dumps({"schema_version": "r93_q2_sub448_s2_rot4_v1", "gt_included": False, "proposals": sub448_props, "views": rot4_views}, indent=2),
        encoding="utf-8",
    )

    all_rows = [existing[st["sub_id"]] for st in subtiles]
    meta = {
        "arm": "qwen2_r93_s20_sub448_s1", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s"] for r in all_rows), 3),
        "calls": len(all_rows), "proposals_reconstructed": len(sub448_props),
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r93_q2_s20_sub448_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_Q2_S1_SUB448_R93_OK calls=140 props={len(sub448_props)} infer_s={meta['total_infer_s']}s peak={peak_vram} MiB", flush=True)


def do_infer_s2(s2_tag: str, adapter_dir: Path, meta_path: Path, out_name: str, meta_name: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_m = json.loads(meta_path.read_text(encoding="utf-8"))
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(adapter_dir / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r93_q2_s20_sub448_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]
    out_jsonl = RAW_DIR / out_name
    meta_p = RAW_DIR / meta_name

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    rem = [v for v in views if v["view_id"] not in existing]
    load_s, bs, oom_fb, parse_fb, peak_vram = 0.0, 4, 0, 0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
        processor.tokenizer.padding_side = "left"
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(adapter_dir / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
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
                        gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True)
                    torch.cuda.synchronize()
                    per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 4)

                    batch_rows = []
                    batch_pf = 0
                    for bi, v in enumerate(chunk):
                        raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        if parsed["parse_status"] == "parse_fail":
                            batch_pf += 1
                        conf = extract_7class_confidence(gen_out.scores[0][bi], first_tok_ids, parsed["pred_label"])
                        batch_rows.append({
                            "call_id": f"q2_r93_{s2_tag}__{v['view_id']}", "arm": f"qwen2_r93_{s2_tag}",
                            "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                            "side_id": v["side_id"], "board_id": v["board_id"],
                            "batch_size": len(chunk), "gpu_s_amortized": per_s, "raw_clean_text": raw_clean,
                            **parsed, **conf,
                        })
                    if bs > 1 and batch_pf > 0:
                        parse_fb += 1
                        bs = 1
                        continue
                    for row in batch_rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[row["view_id"]] = row
                    f.flush()
                    idx += len(chunk)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 2 if bs > 2 else 1
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen2_r93_{s2_tag}", "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb, "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tag_upper = "V4" if s2_tag == "sub448_s2_v4_rot4" else "V6"
    print(f"INFER_Q2_S2_{tag_upper}_R93_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train_s1", "infer_s1_sub448", "infer_s2_v4", "infer_s2_v6"), required=True)
    args = parser.parse_args()
    if args.phase == "train_s1":
        do_train_s1()
    elif args.phase == "infer_s1_sub448":
        do_infer_s1_sub448()
    elif args.phase == "infer_s2_v4":
        do_infer_s2("sub448_s2_v4_rot4", R81_S2_ADAPTER, R81_S2_META, "r93_q2_sub448_s2_v4_rot4_calls.jsonl", "r93_q2_sub448_s2_v4_meta.json")
    else:
        do_infer_s2("sub448_s2_v6_rot4", R91_S2_ADAPTER, R91_S2_META, "r93_q2_sub448_s2_v6_rot4_calls.jsonl", "r93_q2_sub448_s2_v6_meta.json")


if __name__ == "__main__":
    main()
