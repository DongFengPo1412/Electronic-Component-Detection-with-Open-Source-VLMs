"""Qwen2-VL-2B-Instruct Round 81 Track C:
Symmetric jittered package-cue Crop7-v4 training (220 updates on crop7_v4_train_1260.json, 320px, FP32 visual.merger)
and calibrated 7-class softmax confidence inference on all 550 ctx18 6-board Qwen2 proposals.
Strict env isolation: NEVER add dependency-overlay; must run on base transformers 4.46.x.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from vision_float_dtype import guard_float_input_dtype  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R80_TRAIN_CORPUS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\corpus\crop7_v4_train_1260.json")
R81_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213")
ADAPTER_DIR = R81_CACHE / "adapters" / "qwen2_r81_crop7v4"
INPUTS_DIR = R81_CACHE / "inputs"
RAW_DIR = R81_CACHE / "raw"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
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
    margin_top2 = float(sorted_p[0] - sorted_p[1])
    p_bg = p7["background"]
    p_fg = 1.0 - p_bg
    p_pred = p7.get(pred_label, 0.0)
    p_pred_full = float(probs_full[first_tok_ids[pred_label]]) if pred_label in first_tok_ids else 0.0
    return {
        "p_pred_7": round(p_pred, 6),
        "p_fg_7": round(p_fg, 6),
        "p_bg_7": round(p_bg, 6),
        "p_pred_full": round(p_pred_full, 6),
        "margin_top2": round(margin_top2, 6),
        "probs_7": {k: round(v, 6) for k, v in p7.items()},
    }


def do_train() -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import save_file
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    meta_p = RAW_DIR / "r81_q2_crop7v4_train_meta.json"
    if meta_p.is_file() and (ADAPTER_DIR / "adapter_model.safetensors").is_file() and (ADAPTER_DIR / "visual_merger_bf16.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == m.get("lora_sha256")
            and sha256_file(ADAPTER_DIR / "visual_merger_bf16.safetensors") == m.get("merger_sha256")
        ):
            print("[qwen2_r81_crop7v4] Train already completed & SHA-verified, skipping.", flush=True)
            return

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads(R80_TRAIN_CORPUS.read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1260
    seed = 81
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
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

    optimizer = bnb.optim.PagedAdamW8bit(
        [{"params": llm_params, "lr": 2e-4, "base_lr": 2e-4}, {"params": merger_params, "lr": 5e-5, "base_lr": 5e-5}],
        weight_decay=0.0,
    )

    total_updates = 220
    grad_accum = 8
    warmup = 22
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)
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
                mult = (u / warmup) if u <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (u - warmup) / max(1, total_updates - warmup))))
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * mult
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
                    p_msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
                    f_msgs = [
                        {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]},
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
                m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_params if p.grad is not None))
                if m_gn > 0.0:
                    merger_nonzero += 1
                gn = float(torch.nn.utils.clip_grad_norm_(llm_params + merger_params, 1.0).item())
                assert math.isfinite(gn) and gn > 0.0
                optimizer.step()
                step_logs.append({"u": u, "epoch": ep, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
                if u % 55 == 0 or u == total_updates:
                    print(f"[qwen2_r81_crop7v4] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']} elapsed={round(time.perf_counter() - t0, 1)}s", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha
    assert sha256_state_dict(merger_bf16) != init_merger_sha and merger_nonzero > 0
    model.save_pretrained(str(ADAPTER_DIR))
    m_path = ADAPTER_DIR / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(m_path))

    meta = {
        "arm": "qwen2_r81_crop7v4",
        "seed": seed,
        "steps": total_updates,
        "min_max_pixels": 102400,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(ADAPTER_DIR / "adapter_model.safetensors"),
        "merger_sha256": sha256_file(m_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TRAIN_QWEN2_CROP7V4_R81_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_meta = json.loads((RAW_DIR / "r81_q2_crop7v4_train_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ADAPTER_DIR / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(ADAPTER_DIR / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    out_jsonl = RAW_DIR / "r81_q2_550_crop7v4_conf_calls.jsonl"
    meta_p = RAW_DIR / "r81_q2_550_crop7v4_conf_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        im_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if im_meta.get("calls") == 550 and sha256_file(out_jsonl) == im_meta.get("calls_sha256"):
            print("[qwen2_r81_crop7v4_infer] Already completed & SHA-verified (550 calls), skipping.", flush=True)
            return

    ev_doc = json.loads((INPUTS_DIR / "r81_q2_6board_550_ctx18_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    props = ev_doc["proposals"]
    assert len(props) == 550

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["crop_id"]] = r

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
    assert len(set(first_tok_ids.values())) == 7, f"Token collision: {first_tok_ids}"

    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(ADAPTER_DIR / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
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

    torch.cuda.reset_peak_memory_stats(0)
    mode = "a" if existing else "w"
    with out_jsonl.open(mode, encoding="utf-8") as f:
        for i, p in enumerate(props):
            if p["crop_id"] in existing:
                continue
            ip = Path(p["image_path"])
            assert_not_sealed_board(p["board_id"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True)
            torch.cuda.synchronize()
            lat_s = round(time.perf_counter() - ts, 3)
            raw_clean = processor.decode(gen_out.sequences[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            conf = extract_7class_confidence(gen_out.scores[0][0], first_tok_ids, parsed["pred_label"])
            row = {
                "call_id": f"qwen2_r81_crop7v4__{p['crop_id']}",
                "arm": "qwen2_r81_crop7v4",
                "side_id": p["side_id"],
                "board_id": p["board_id"],
                "crop_id": p["crop_id"],
                "lat_s": lat_s,
                "raw_clean_text": raw_clean,
                **parsed,
                **conf,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            existing[p["crop_id"]] = row
            if (i + 1) % 150 == 0 or i + 1 == len(props):
                print(f"[qwen2_r81_crop7v4_infer] {i + 1}/550 last={parsed['pred_label']}({conf['p_pred_7']:.3f})", flush=True)

    all_rows = [existing[p["crop_id"]] for p in props]
    tot_infer_s = round(sum(r["lat_s"] for r in all_rows), 3)
    meta = {
        "arm": "qwen2_r81_crop7v4",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": tot_infer_s,
        "calls": len(all_rows),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_QWEN2_CROP7V4_R81_OK calls={len(all_rows)} infer_s={meta['total_infer_s']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "infer_conf_550", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("train", "infer_conf_550"):
            print(f"=== Subprocess R81 Qwen2 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN2_CROP7V4_R81_OK", flush=True)
    elif args.phase == "train":
        do_train()
    else:
        do_infer()


if __name__ == "__main__":
    main()
