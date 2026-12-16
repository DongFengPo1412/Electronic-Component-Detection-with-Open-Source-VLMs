"""Qwen3-VL-2B-Instruct Round 100 3-Seed Reproducibility for Crop7-v8 Wide (s202 & s303):
- --phase prep_protocol: Verify R92 warmstart, R97 corpus/eval/s97 SHAs, freeze pre-registered protocol.json.
- --seed {202,303} --phase train: Warm-start from R92 qwen3_r92_crop7v7 on frozen R97 1,680 wide-context crops
  (140 updates, grad_accum=12, LR 6e-5->1e-5 cosine, BF16 unquantized vision, pixel_edge=254016).
- --seed {202,303} --phase infer_rot4: Evaluate on frozen R97 2,428 wide-context Rot4 views (bs=8, use_model_defaults=False).
CRITICAL ENV ISOLATION: Insert dependency-overlay FIRST; must run on transformers 4.57.x.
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
for p in (OVERLAY, R68_SCRIPTS, R80_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R92_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\adapters\qwen3_r92_crop7v7")
R92_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\raw\r92_crop7v7_train_meta.json")

R97_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213")
CORPUS_P = R97_CACHE / "corpus" / "crop7_v8_wide_504_1680.json"
EVAL_IN_P = R97_CACHE / "inputs" / "r97_607_v8_wide_rot4_inputs_only.json"
R97_S97_CALLS = R97_CACHE / "raw" / "r97_v8_wide_rot4_calls.jsonl"

R100_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round100-20261213")
R100_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round100-20261213")
RAW_DIR = R100_CACHE / "raw"

PIXEL_EDGE = 254016
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
CROP7_V8_WIDE_PROMPT = (
    "Classify the electronic component inside the red box in this wide-context PCB crop. "
    "Inspect BOTH the component body/leads AND nearby PCB silkscreen reference designators "
    "(C=capacitor, R=resistor, L/FB=inductor, D/CR=diode, Q=transistor, U/IC=ic): "
    "capacitor (tan/brown ceramic block, cylindrical electrolytic, or C-labeled part), "
    "resistor (flat rectangular chip with digits/bands, or R-labeled part), "
    "inductor (wire coil, ferrite bead, chunky square shielded power inductor with digits like 4R7/100/220, or L/FB-labeled part), "
    "diode (2-terminal cylindrical/SMA/SMB/SOD package with cathode stripe, 3-pin dual diode, or D/CR-labeled part), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO-252/TO-220 or Q-labeled power MOSFET/SO-8 transistor), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip with U/IC label, excluding Q-labeled MOSFETs and D-labeled diodes), "
    "or background (empty PCB, trace, via, pad, or severely misaligned box). "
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


def do_prep_protocol() -> None:
    for sub in ("adapters", "raw"):
        (R100_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R100_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    r92_m = json.loads(R92_META.read_text(encoding="utf-8"))
    assert sha256_file(R92_ADAPTER / "adapter_model.safetensors") == r92_m["lora_sha256"]
    ev = json.loads(EVAL_IN_P.read_text(encoding="utf-8"))
    assert ev.get("gt_included") is False and len(ev["views"]) == 2428
    cr = json.loads(CORPUS_P.read_text(encoding="utf-8"))
    assert len(cr["crops"]) == 1680

    protocol = {
        "schema_version": "r100_protocol_v1",
        "round": "phase1_round100",
        "status": "PRE_REGISTERED",
        "goal": (
            "Establish 3-seed reproducibility (s97/s202/s303) & 24-view dual-context saturation audit for Qwen3-VL-2B "
            "Crop7-v8 Wide (504px ctx=2.6) and matched Crop7-v6+v8 ensembles on DSLR_DEV_6FAM (583 GT)."
        ),
        "warmstart_from": "R92 qwen3_r92_crop7v7",
        "warmstart_lora_sha256": r92_m["lora_sha256"],
        "corpus_path": str(CORPUS_P),
        "corpus_sha256": sha256_file(CORPUS_P),
        "eval_inputs_path": str(EVAL_IN_P),
        "eval_inputs_sha256": sha256_file(EVAL_IN_P),
        "r97_s97_calls_sha256": sha256_file(R97_S97_CALLS),
        "seeds": [97, 202, 303],
        "hypotheses": {
            "H1_3seed_stability": "3-seed standalone v8_wide maintains mean Macro-F1 >= 0.565, and matched v6+v8 pairs beat v6 alone on 3/3 seeds in Micro-F1 & Macro-F1.",
            "H2_24view_saturation": "v6_3seed + v8_3seed 24-view ensemble beats R90 v6_3seed 12v (0.7974 / Macro 0.5607) and R92 16v (0.7963 / Macro 0.5633) and holds >= 0.810 Micro / >= 0.600 Macro.",
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
    }
    (R100_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PREP_PROTOCOL_R100_OK")


def do_train(seed: int) -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert transformers.__version__.startswith("4.57")
    ad_dir = R100_CACHE / "adapters" / f"qwen3_r100_crop7v8_s{seed}"
    meta_p = RAW_DIR / f"r100_crop7v8_s{seed}_train_meta.json"
    if meta_p.is_file() and (ad_dir / "adapter_model.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(ad_dir / "adapter_model.safetensors") == m.get("lora_sha256"):
            print(f"[v8_s{seed}] Already completed & SHA-verified, skipping.", flush=True)
            print(f"TRAIN_V8_S{seed}_R100_OK wall={m['train_wall_s']}s loss_end={m['loss_last3'][-1]['loss']} peak={m['peak_vram_mib']}", flush=True)
            return

    r92_meta = json.loads(R92_META.read_text(encoding="utf-8"))
    assert sha256_file(R92_ADAPTER / "adapter_model.safetensors") == r92_meta["lora_sha256"]
    ad_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads(CORPUS_P.read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1680
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": PIXEL_EDGE, "longest_edge": PIXEL_EDGE})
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
    model = PeftModel.from_pretrained(model, str(R92_ADAPTER), is_trainable=True)
    model.enable_input_require_grads()
    model.train()

    merger_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("merger" in n)]
    assert len(merger_lora_params) >= 8
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[v8_s{seed}] Warm-start R92 v7 verified | trainable={len(trainable)} merger={len(merger_lora_params)}", flush=True)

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
            assert_not_sealed_path(ip)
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
            print(f"[v8_s{seed}] step 5 peak_vram_mib={pk:.1f} loss={step_logs[-1]['loss']}", flush=True)
        if u % 20 == 0 or u == total_updates:
            print(f"[v8_s{seed}] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    end_sd = get_peft_model_state_dict(model)
    assert sha256_state_dict(end_sd) != init_sha
    assert sha256_state_dict({k: v for k, v in end_sd.items() if "merger" in k}) != init_merger_sha and merger_nonzero > 0

    model.save_pretrained(str(ad_dir))
    meta = {
        "arm": f"qwen3_r100_v8_s{seed}", "seed": seed, "warmstart_from": str(R92_ADAPTER),
        "pixel_edge": PIXEL_EDGE, "steps": total_updates,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "vision_unquantized": True, "merger_lora_tensors": len(merger_lora_params),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ad_dir / "adapter_model.safetensors"),
        "loss_first3": step_logs[:3], "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"TRAIN_V8_S{seed}_R100_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer_rot4(seed: int) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    ad_dir = R100_CACHE / "adapters" / f"qwen3_r100_crop7v8_s{seed}"
    tr_meta = json.loads((RAW_DIR / f"r100_crop7v8_s{seed}_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ad_dir / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads(EVAL_IN_P.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["views"]) == 2428
    views = doc["views"]

    out_jsonl = RAW_DIR / f"r100_v8_s{seed}_rot4_calls.jsonl"
    meta_p = RAW_DIR / f"r100_v8_s{seed}_rot4_meta.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    rem = [v for v in views if v["view_id"] not in existing]
    load_s, bs, oom_fb, parse_fb, peak_vram = 0.0, 8, 0, 0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": PIXEL_EDGE, "longest_edge": PIXEL_EDGE})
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

        model = PeftModel.from_pretrained(base_model, str(ad_dir), is_trainable=False).eval()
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
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V8_WIDE_PROMPT}]}]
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

                    batch_rows = []
                    batch_pf = 0
                    for bi, v in enumerate(chunk):
                        raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        if parsed["parse_status"] == "parse_fail":
                            batch_pf += 1
                        conf = extract_7class_confidence(gen_out.scores[0][bi], first_tok_ids, parsed["pred_label"])
                        batch_rows.append({
                            "call_id": f"qwen3_r100_v8_s{seed}__{v['view_id']}", "arm": f"qwen3_r100_v8_s{seed}_rot4",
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
                    if len(existing) % 400 < bs or len(existing) == 2428:
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[v8_s{seed}_rot4] {len(existing)}/2428 gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 4 if bs > 4 else (2 if bs > 2 else 1)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen3_r100_v8_s{seed}_rot4", "pixel_edge": PIXEL_EDGE, "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb, "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl), "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_V8_S{seed}_R100_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prep_protocol", "train", "infer_rot4"), required=True)
    parser.add_argument("--seed", type=int, choices=(202, 303), default=202)
    args = parser.parse_args()
    if args.phase == "prep_protocol":
        do_prep_protocol()
    elif args.phase == "train":
        do_train(args.seed)
    else:
        do_infer_rot4(args.seed)


if __name__ == "__main__":
    main()
