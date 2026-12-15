"""Qwen3-VL-2B-Instruct Round 84:
Track A (--phase infer_v4_rot4): Frozen qwen3_r80_crop7v4_s101 on 2,428 views (607 x 4 rotations, 448px).
Track B (--phase train_v5 -> --phase infer_v5_rot4): 504px Pin/Silkscreen-unoccluded Crop7-v5 (280 updates, BF16 vision)
and 2,428-view batched inference (1v & 4-view Rotation-TTA).
Each phase runs in its own isolated subprocess. Resumable JSONL checkpoints per chunk.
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
for p in (OVERLAY, R68_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R80_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101")
R80_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_train_meta.json")

R84_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213")
CORPUS_DIR = R84_CACHE / "corpus"
INPUTS_DIR = R84_CACHE / "inputs"
ADAPTER_V5 = R84_CACHE / "adapters" / "qwen3_crop7_v5"
RAW_DIR = R84_CACHE / "raw"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
MERGER_LORA_REGEX = r".*(language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2))$"

CROP7_V4_PROMPT = (
    "Classify the electronic component inside the red box in this zoomed PCB crop. "
    "Use package and pin cues: capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often dark with printed digits), "
    "inductor (wire coil, ferrite bead, or chunky shielded core), "
    "diode (2-terminal body with cathode stripe/band), "
    "transistor (3-terminal SOT-23/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip), or "
    "background (empty PCB/via/pad/misaligned). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
CROP7_V5_PROMPT = (
    "Classify the electronic component inside the red frame in this high-resolution zoomed PCB crop. "
    "Carefully inspect leads/pins (do NOT confuse 3-lead SOT-23/TO transistors with >=4-lead SOIC/QFP/BGA ICs, or 2-lead diodes with resistors) "
    "and nearby silkscreen markings if visible (C=capacitor, R=resistor, L/FB=inductor, D=diode, Q=transistor, U=ic): "
    "capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often with digits or black film), "
    "inductor (wire coil, ferrite bead, or chunky shielded/toroid core), "
    "diode (2-terminal body with polarity band/cathode stripe), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/TSSOP/QFP/BGA chip), or "
    "background (empty PCB/via/trace/misaligned). "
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


def _infer_rot4_views(
    *,
    tag: str,
    adapter_dir: Path,
    expected_lora_sha: str,
    inputs_json: Path,
    prompt_text: str,
    pixel_edge: int,
    out_jsonl: Path,
    meta_p: Path,
    init_batch_size: int = 8,
) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 2428 and sha256_file(out_jsonl) == m.get("calls_sha256"):
            print(f"[{tag}] Already completed & SHA-verified (2428 views), skipping.", flush=True)
            return

    assert sha256_file(adapter_dir / "adapter_model.safetensors") == expected_lora_sha
    doc = json.loads(inputs_json.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]
    assert len(views) == 2428

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    remaining = [v for v in views if v["view_id"] not in existing]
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
        bs = init_batch_size
        oom_fb = 0
        idx = 0
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            while idx < len(remaining):
                chunk = remaining[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for v in chunk:
                        ip = Path(v["image_path"])
                        assert_not_sealed_board(v["board_id"])
                        assert_not_sealed_path(ip)
                        assert sha256_file(ip) == v["image_sha256"]
                        with Image.open(ip) as im:
                            rgb = im.convert("RGB")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": prompt_text}]}]
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                        rgbs.append(rgb)
                    inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
                    prompt_len = int(inputs["input_ids"].shape[1])
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    with torch.inference_mode():
                        gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True, use_model_defaults=False)
                    torch.cuda.synchronize()
                    batch_s = time.perf_counter() - ts
                    per_s = round(batch_s / max(1, len(chunk)), 4)
                    step0_all = gen_out.scores[0]
                    for bi, v in enumerate(chunk):
                        toks = gen_out.sequences[bi, prompt_len:].tolist()
                        raw_clean = processor.decode(toks, skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        conf = extract_7class_confidence(step0_all[bi], first_tok_ids, parsed["pred_label"])
                        row = {
                            "call_id": f"{tag}__{v['view_id']}",
                            "arm": tag,
                            "view_id": v["view_id"],
                            "crop_id": v["crop_id"],
                            "view": v["view"],
                            "side_id": v["side_id"],
                            "board_id": v["board_id"],
                            "batch_size": len(chunk),
                            "gpu_s_amortized": per_s,
                            "raw_clean_text": raw_clean,
                            **parsed,
                            **conf,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[v["view_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 400 < bs or idx >= len(remaining):
                        tot_so_far = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[{tag}] {len(existing)}/2428 gpu_s={tot_so_far:.1f}s bs={bs}", flush=True)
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
    else:
        load_s, bs, oom_fb, peak_vram = 0.0, init_batch_size, 0, 0.0

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": tag,
        "pixel_edge": pixel_edge,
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
    print(f"INFER_{tag.upper()}_OK calls=2428 infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def do_infer_v4_rot4() -> None:
    tr_meta = json.loads(R80_META.read_text(encoding="utf-8"))
    _infer_rot4_views(
        tag="qwen3_r84_v4_rot4_tta",
        adapter_dir=R80_ADAPTER,
        expected_lora_sha=tr_meta["lora_sha256"],
        inputs_json=INPUTS_DIR / "r84_607_v4_rot4_inputs_only.json",
        prompt_text=CROP7_V4_PROMPT,
        pixel_edge=200704,
        out_jsonl=RAW_DIR / "r84_v4_rot4_calls.jsonl",
        meta_p=RAW_DIR / "r84_v4_rot4_meta.json",
        init_batch_size=8,
    )


def do_train_v5() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57")
    meta_p = RAW_DIR / "r84_crop7v5_train_meta.json"
    if meta_p.is_file() and (ADAPTER_V5 / "adapter_model.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(ADAPTER_V5 / "adapter_model.safetensors") == m.get("lora_sha256"):
            print("[crop7_v5] Train already completed & SHA-verified, skipping.", flush=True)
            return

    ADAPTER_V5.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads((CORPUS_DIR / "crop7_v5_train_1680.json").read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1680
    seed = 84
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 254016, "longest_edge": 254016})
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n), "Vision must stay unquantized BF16"
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=MERGER_LORA_REGEX))
    model.enable_input_require_grads()
    model.train()

    merger_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("merger" in n)]
    assert len(merger_lora_params) >= 8
    init_sd = get_peft_model_state_dict(model)
    init_sha = sha256_state_dict(init_sd)
    init_merger_sha = sha256_state_dict({k: v for k, v in init_sd.items() if "merger" in k})

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=2e-4, weight_decay=0.0)

    total_updates = 280
    grad_accum = 8
    warmup = 28
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    step_logs: List[Dict[str, Any]] = []
    merger_nonzero = 0
    u = 0
    ep = 0

    while u < total_updates:
        ep += 1
        order = list(crops)
        rng.shuffle(order)
        n_batches = math.ceil(len(order) / grad_accum)
        for bi in range(n_batches):
            if u >= total_updates:
                break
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
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == ex["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V5_PROMPT}]}]
                f_msgs = [
                    {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V5_PROMPT}]},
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
            step_logs.append({"u": u, "epoch": ep, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
            if u % 70 == 0 or u == total_updates:
                print(f"[crop7_v5] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']} elapsed={round(time.perf_counter()-t0, 1)}s", flush=True)

    end_sd = get_peft_model_state_dict(model)
    assert sha256_state_dict(end_sd) != init_sha
    assert sha256_state_dict({k: v for k, v in end_sd.items() if "merger" in k}) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(ADAPTER_V5))
    meta = {
        "arm": "qwen3_r84_crop7v5",
        "seed": seed,
        "steps": total_updates,
        "pixel_edge": 254016,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unquantized": True,
        "merger_lora_tensors": len(merger_lora_params),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_V5 / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_CROP7V5_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']} MiB", flush=True)


def do_infer_v5_rot4() -> None:
    tr_meta = json.loads((RAW_DIR / "r84_crop7v5_train_meta.json").read_text(encoding="utf-8"))
    _infer_rot4_views(
        tag="qwen3_r84_crop7v5_rot4_tta",
        adapter_dir=ADAPTER_V5,
        expected_lora_sha=tr_meta["lora_sha256"],
        inputs_json=INPUTS_DIR / "r84_607_v5_rot4_inputs_only.json",
        prompt_text=CROP7_V5_PROMPT,
        pixel_edge=254016,
        out_jsonl=RAW_DIR / "r84_v5_rot4_calls.jsonl",
        meta_p=RAW_DIR / "r84_v5_rot4_meta.json",
        init_batch_size=8,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("infer_v4_rot4", "train_v5", "infer_v5_rot4", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("infer_v4_rot4", "train_v5", "infer_v5_rot4"):
            print(f"=== Subprocess R84 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("CROP7V5_AND_ROT4TTA_R84_OK", flush=True)
    elif args.phase == "infer_v4_rot4":
        do_infer_v4_rot4()
    elif args.phase == "train_v5":
        do_train_v5()
    else:
        do_infer_v5_rot4()


if __name__ == "__main__":
    main()
