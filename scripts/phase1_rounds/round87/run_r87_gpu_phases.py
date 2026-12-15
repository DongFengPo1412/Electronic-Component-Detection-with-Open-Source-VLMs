"""Qwen3-VL-2B-Instruct Round 87 GPU Runner (1 isolated GPU phase per subprocess):
1. --phase s2_v4_s202       : Frozen R80 Crop7-v4 s202 on R84 2,428 views (607 x 4 rot)
2. --phase s2_v4_s303       : Frozen R80 Crop7-v4 s303 on R84 2,428 views (607 x 4 rot)
3. --phase fpic12_bf16_rot4 : Frozen R80 Crop7-v4 s101 on R87 644 BF16 FPIC12 views (161 x 4 rot)
4. --phase train_nl_v2      : Warm-start NF4-LLM+BF16-Vis Stage-1 from R75 qwen3_s1_600 on 960 balanced NL pairs
5. --phase infer_nl_s1_v2   : Infer 60 unseen NL queries (NF4-LLM+BF16-Vis, bs=4) + render 4-rot Stage-2 crops
6. --phase infer_nl_s2_v2   : Run frozen R80 Crop7-v4 s101 on rendered 4-rot NL60 v2 crops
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
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen3_json_output  # noqa: E402
from lock_and_score_r78 import norm_boxes_to_tile_px  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")

R87_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213")
CORPUS_DIR = R87_CACHE / "corpus"
INPUTS_DIR = R87_CACHE / "inputs"
RAW_DIR = R87_CACHE / "raw"
NL_V2_ADAPTER = R87_CACHE / "adapters" / "qwen3_r87_nl_s1_v2"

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


def _trim_at_first_eos(toks: List[int], eos_set: set, max_new: int) -> tuple[List[int], bool, bool]:
    for idx, tid in enumerate(toks):
        if tid in eos_set:
            return toks[: idx + 1], True, False
    return toks, False, len(toks) >= max_new


def _infer_stage2_views(
    *,
    tag: str,
    adapter_dir: Path,
    expected_lora_sha: str,
    inputs_json: Path,
    out_jsonl: Path,
    meta_p: Path,
    pixel_edge: int = 200704,
    init_batch_size: int = 8,
    is_fpic: bool = False,
) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == expected_lora_sha
    doc = json.loads(inputs_json.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]

    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == len(views) and sha256_file(out_jsonl) == m.get("calls_sha256"):
            print(f"[{tag}] Already completed & SHA-verified ({len(views)} views), skipping.", flush=True)
            return

    if not views:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {
            "arm": tag, "pixel_edge": pixel_edge, "load_s": 0.0, "total_infer_s": 0.0,
            "calls": 0, "effective_batch_size": init_batch_size, "oom_fallbacks": 0,
            "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl), "gt_read_during_inference": False,
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    remaining = [v for v in views if v["view_id"] not in existing]
    load_s, bs, oom_fb, peak_vram = 0.0, init_batch_size, 0, 0.0
    if remaining:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": pixel_edge, "longest_edge": pixel_edge})
        processor.tokenizer.padding_side = "left"
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = None
        for attempt in range(2):
            try:
                base_model = AutoModelForImageTextToText.from_pretrained(
                    QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
                )
                break
            except OSError:
                gc.collect()
                if attempt == 1:
                    raise
                time.sleep(2.0)

        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False).eval()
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
            while idx < len(remaining):
                chunk = remaining[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for v in chunk:
                        if is_fpic:
                            assert v["family"] not in FORBIDDEN_SEALED_BOARDS
                        else:
                            assert_not_sealed_board(v["board_id"])
                        ip = Path(v["image_path"])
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
                            "call_id": f"{tag}__{v['view_id']}",
                            "arm": tag,
                            "view_id": v["view_id"],
                            "crop_id": v["crop_id"],
                            "view": v["view"],
                            "batch_size": len(chunk),
                            "gpu_s_amortized": per_s,
                            "raw_clean_text": raw_clean,
                            **parsed,
                            **conf,
                        }
                        for extra_k in ("side_id", "board_id", "family", "window_id", "query_id"):
                            if extra_k in v:
                                row[extra_k] = v[extra_k]
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[v["view_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 400 < bs or len(existing) == len(views):
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[{tag}] {len(existing)}/{len(views)} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    if bs > 4:
                        bs = 4
                    elif bs > 2:
                        bs = 2
                    elif bs > 1:
                        bs = 1
                    else:
                        raise
                    print(f"[{tag}] OOM -> reducing batch_size to {bs}", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": tag, "pixel_edge": pixel_edge, "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl), "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_{tag.upper()}_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def do_s2_v4_seed(seed_tag: str) -> None:
    tr_meta = json.loads((R80_CACHE / "raw" / f"r80_crop7v4_{seed_tag}_train_meta.json").read_text(encoding="utf-8"))
    _infer_stage2_views(
        tag=f"qwen3_r87_v4_{seed_tag}_rot4",
        adapter_dir=R80_CACHE / "adapters" / f"qwen3_crop7_v4_{seed_tag}",
        expected_lora_sha=tr_meta["lora_sha256"],
        inputs_json=R84_V4_ROT4_IN,
        out_jsonl=RAW_DIR / f"r87_v4_{seed_tag}_rot4_calls.jsonl",
        meta_p=RAW_DIR / f"r87_v4_{seed_tag}_rot4_meta.json",
        pixel_edge=200704,
        init_batch_size=8,
        is_fpic=False,
    )


def do_fpic12_bf16_rot4() -> None:
    tr_meta = json.loads((R80_CACHE / "raw" / "r80_crop7v4_s101_train_meta.json").read_text(encoding="utf-8"))
    _infer_stage2_views(
        tag="qwen3_r87_fpic12_bf16_v4_rot4",
        adapter_dir=R80_CACHE / "adapters" / "qwen3_crop7_v4_s101",
        expected_lora_sha=tr_meta["lora_sha256"],
        inputs_json=INPUTS_DIR / "r87_fpic12_bf16_rot4_inputs_only.json",
        out_jsonl=RAW_DIR / "r87_fpic12_bf16_v4_rot4_calls.jsonl",
        meta_p=RAW_DIR / "r87_fpic12_bf16_v4_rot4_meta.json",
        pixel_edge=200704,
        init_batch_size=8,
        is_fpic=True,
    )


def do_train_nl_v2() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57")
    meta_p = RAW_DIR / "r87_nl_s1_v2_train_meta.json"
    if meta_p.is_file() and (NL_V2_ADAPTER / "adapter_model.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(NL_V2_ADAPTER / "adapter_model.safetensors") == m.get("lora_sha256"):
            print("[qwen3_r87_nl_s1_v2] Train already completed & SHA-verified, skipping.", flush=True)
            return

    r75_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == r75_meta["lora_sha256"]
    NL_V2_ADAPTER.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = json.loads((CORPUS_DIR / "q3_nl_train_v2_960.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 960
    seed = 87
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": "cuda:0"},
    )
    assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n), "Visual tower must stay unquantized!"
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(R75_ADAPTER), is_trainable=True)
    model.enable_input_require_grads()
    model.train()

    merger_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("merger" in n)]
    assert len(merger_lora_params) >= 8, f"Expected >=8 trainable visual merger LoRA tensors, got {len(merger_lora_params)}"
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > len(merger_lora_params)
    print(f"[qwen3_r87_nl_s1_v2] Warm-start from R75 verified | trainable={len(trainable)} merger={len(merger_lora_params)}", flush=True)

    init_sd = get_peft_model_state_dict(model)
    init_sha = sha256_state_dict(init_sd)
    init_merger_sha = sha256_state_dict({k: v for k, v in init_sd.items() if "merger" in k})

    lr_max, lr_min = 8e-5, 1e-5
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=lr_max, weight_decay=0.0)
    epochs = 2
    grad_accum = 8
    steps_per_ep = math.ceil(len(rows) / grad_accum)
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
        order = list(rows)
        rng.shuffle(order)
        for bi in range(steps_per_ep):
            u += 1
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
            m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_lora_params if p.grad is not None))
            if m_gn > 0.0:
                merger_nonzero += 1
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            assert math.isfinite(gn) and gn > 0.0
            optimizer.step()
            step_logs.append({"u": u, "epoch": ep + 1, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4), "lr": round(lr_now, 7)})
            if u == 5:
                pk = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                print(f"[qwen3_r87_nl_s1_v2] step 5 peak_vram_mib={pk:.1f} loss={step_logs[-1]['loss']}", flush=True)
            if u % 30 == 0 or u == total_updates:
                print(f"[qwen3_r87_nl_s1_v2] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    end_sd = get_peft_model_state_dict(model)
    assert sha256_state_dict(end_sd) != init_sha
    assert sha256_state_dict({k: v for k, v in end_sd.items() if "merger" in k}) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(NL_V2_ADAPTER))
    meta = {
        "arm": "qwen3_r87_nl_s1_v2",
        "warmstart_from": str(R75_ADAPTER),
        "epochs": epochs, "steps": total_updates,
        "lr_max": lr_max, "lr_min": lr_min,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unquantized": True,
        "merger_lora_tensors": len(merger_lora_params),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(NL_V2_ADAPTER / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3], "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_NL_V2_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer_nl_s1_v2() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    s1_out = RAW_DIR / "r87_nl60_s1_v2_calls.jsonl"
    s1_meta_p = RAW_DIR / "r87_nl60_s1_v2_meta.json"
    s2_in_p = INPUTS_DIR / "r87_nl60_v2_rot4_inputs_only.json"

    tr_meta = json.loads((RAW_DIR / "r87_nl_s1_v2_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(NL_V2_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    nl_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert nl_doc.get("gt_included") is False and len(nl_doc["queries"]) == 60
    queries = nl_doc["queries"]

    existing: Dict[str, Dict[str, Any]] = {}
    if s1_out.is_file():
        for ln in s1_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["query_id"]] = r

    load_s, oom_fb, peak_vram, bs = 0.0, 0, 0.0, 4
    rem = [q for q in queries if q["query_id"] not in existing]
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
        processor.tokenizer.padding_side = "left"
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": "cuda:0"},
        )
        assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n)
        model = PeftModel.from_pretrained(base_model, str(NL_V2_ADAPTER), is_trainable=False).eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
            eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        idx = 0
        mode = "a" if existing else "w"
        with s1_out.open(mode, encoding="utf-8") as f:
            while idx < len(rem):
                chunk = rem[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for q in chunk:
                        assert_not_sealed_board(q["board_id"])
                        ip = Path(q["image_path"])
                        assert_not_sealed_path(ip)
                        assert sha256_file(ip) == q["image_sha256"]
                        with Image.open(ip) as im:
                            rgb = im.convert("RGB")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": q["prompt"]}]}]
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                        rgbs.append(rgb)
                    inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
                    prompt_len = int(inputs["input_ids"].shape[1])
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    with torch.inference_mode():
                        out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
                    torch.cuda.synchronize()
                    per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 3)
                    for bi, q in enumerate(chunk):
                        toks, eos_hit, trunc = _trim_at_first_eos(out_ids[bi, prompt_len:].tolist(), eos_set, 768)
                        raw_clean = processor.decode(toks, skip_special_tokens=True)
                        parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
                        row = {
                            "call_id": f"r87_nl60_s1_v2__{q['query_id']}",
                            "arm": "qwen3_r87_nl_s1_v2",
                            "query_id": q["query_id"],
                            "query_type": q["query_type"],
                            "tile_key": q["tile_key"],
                            "board_id": q["board_id"],
                            "batch_size": len(chunk),
                            "gen_tokens": len(toks),
                            "eos_hit": eos_hit,
                            "truncated": trunc,
                            "gpu_s_amortized": per_s,
                            "raw_clean_text": raw_clean,
                            "parsed": parsed,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[q["query_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 16 < bs or len(existing) == len(queries):
                        print(f"[nl_s1_v2] {len(existing)}/60 bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    if bs > 2:
                        bs = 2
                    elif bs > 1:
                        bs = 1
                    else:
                        raise
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[q["query_id"]] for q in queries]
    crop_dir = INPUTS_DIR / "nl60_v2_rot4"
    crop_dir.mkdir(parents=True, exist_ok=True)
    nl_props: List[Dict[str, Any]] = []
    nl_views: List[Dict[str, Any]] = []
    for q in queries:
        qid = q["query_id"]
        tspec = TileSpec(**q["tile_spec"])
        px_boxes = norm_boxes_to_tile_px(existing[qid]["parsed"]["items"], tspec)
        if not px_boxes:
            continue
        with Image.open(q["image_path"]) as im:
            rgb = im.convert("RGB")
            for bi, b in enumerate(px_boxes):
                cid = f"nl87_{qid}_p{bi:03d}"
                nl_props.append(
                    {
                        "crop_id": cid, "query_id": qid, "tile_key": q["tile_key"],
                        "board_id": q["board_id"], "orig_label": b["label"], "bbox": b["bbox"], "score": b.get("score", 1.0),
                    }
                )
                for view_tag in ("orig", "rot90", "rot180", "rot270"):
                    cp = crop_dir / f"{cid}__{view_tag}.png"
                    if not cp.is_file():
                        render_redbox_crop_v5(
                            rgb, b["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=view_tag, box_expand=0.0, box_width=3
                        ).save(cp, format="PNG")
                    nl_views.append(
                        {
                            "view_id": f"{cid}__{view_tag}", "crop_id": cid, "view": view_tag,
                            "query_id": qid, "board_id": q["board_id"], "orig_label": b["label"],
                            "bbox": b["bbox"], "image_path": str(cp), "image_sha256": sha256_file(cp),
                        }
                    )

    s2_in_p.write_text(
        json.dumps(
            {
                "schema_version": "r87_nl60_v2_rot4_v1", "gt_included": False,
                "proposals_count": len(nl_props), "views_count": len(nl_views),
                "proposals": nl_props, "views": nl_views,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen3_r87_nl_s1_v2", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s_amortized"] for r in all_rows), 3),
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb,
        "peak_vram_mib": peak_vram, "proposals_emitted": len(nl_props), "views_emitted": len(nl_views),
        "calls_sha256": sha256_file(s1_out), "gt_read_during_inference": False,
    }
    s1_meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_NL_S1_V2_OK calls=60 props={len(nl_props)} views={len(nl_views)} infer_s={meta['total_infer_s']}s", flush=True)


def do_infer_nl_s2_v2() -> None:
    tr_meta = json.loads((R80_CACHE / "raw" / "r80_crop7v4_s101_train_meta.json").read_text(encoding="utf-8"))
    _infer_stage2_views(
        tag="qwen3_r87_nl_s2_v2_rot4",
        adapter_dir=R80_CACHE / "adapters" / "qwen3_crop7_v4_s101",
        expected_lora_sha=tr_meta["lora_sha256"],
        inputs_json=INPUTS_DIR / "r87_nl60_v2_rot4_inputs_only.json",
        out_jsonl=RAW_DIR / "r87_nl60_s2_v2_rot4_calls.jsonl",
        meta_p=RAW_DIR / "r87_nl60_s2_v2_rot4_meta.json",
        pixel_edge=200704,
        init_batch_size=8,
        is_fpic=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("s2_v4_s202", "s2_v4_s303", "fpic12_bf16_rot4", "train_nl_v2", "infer_nl_s1_v2", "infer_nl_s2_v2", "all"),
        required=True,
    )
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("s2_v4_s202", "s2_v4_s303", "fpic12_bf16_rot4", "train_nl_v2", "infer_nl_s1_v2", "infer_nl_s2_v2"):
            print(f"=== Subprocess R87 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("RUN_R87_GPU_PHASES_ALL_OK", flush=True)
    elif args.phase == "s2_v4_s202":
        do_s2_v4_seed("s202")
    elif args.phase == "s2_v4_s303":
        do_s2_v4_seed("s303")
    elif args.phase == "fpic12_bf16_rot4":
        do_fpic12_bf16_rot4()
    elif args.phase == "train_nl_v2":
        do_train_nl_v2()
    elif args.phase == "infer_nl_s1_v2":
        do_infer_nl_s1_v2()
    elif args.phase == "infer_nl_s2_v2":
        do_infer_nl_s2_v2()


if __name__ == "__main__":
    main()
