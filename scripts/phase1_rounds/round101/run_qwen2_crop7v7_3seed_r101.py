"""Qwen2-VL-2B-Instruct Round 101 3-Seed Reproducibility for Multi-Scale Crop7-v7 (s202 & s303):
- --phase prep_protocol: Verify R81 warmstart, R96 corpus/eval/s101 SHAs, freeze pre-registered protocol.json.
- --seed {202,303} --phase train: Warm-start from R81 qwen2_r81_crop7v4 on frozen R96 1,680 multi-scale crops
  (140 updates, grad_accum=12, FP32 visual.merger, guard_float_input_dtype, LR 6e-5/2e-5 -> 1e-5/3e-6).
- --seed {202,303} --phase infer_t768: Evaluate on 2,200 T768 Rot4 views (bs=4 left-padded + bs=2/1 fallback).
- --seed {202,303} --phase infer_sub448: Evaluate on 2,412 Sub-448 Rot4 views (bs=4 left-padded + bs=2/1 fallback).
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; must run on base transformers 4.46.x.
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
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R80_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402
from vision_float_dtype import guard_float_input_dtype  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R81_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")

R96_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213")
CORPUS_P = R96_CACHE / "corpus" / "q2_crop7_v7_multiscale_1680.json"
T768_IN_P = R96_CACHE / "inputs" / "r96_q2_t768_2200_rot4_inputs_only.json"
SUB448_IN_P = R96_CACHE / "inputs" / "r96_q2_sub448_2412_rot4_inputs_only.json"
R96_S101_T768_CALLS = R96_CACHE / "raw" / "r96_q2_t768_v7_rot4_calls.jsonl"
R96_S101_SUB448_CALLS = R96_CACHE / "raw" / "r96_q2_sub448_v7_rot4_calls.jsonl"

R101_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round101-20261213")
R101_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round101-20261213")
RAW_DIR = R101_CACHE / "raw"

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
    return {
        "p_pred_7": round(p7.get(pred_label, 0.0), 6),
        "p_fg_7": round(1.0 - p7["background"], 6),
        "p_bg_7": round(p7["background"], 6),
        "p_pred_full": round(float(probs_full[first_tok_ids[pred_label]]) if pred_label in first_tok_ids else 0.0, 6),
        "margin_top2": round(float(sorted_p[0] - sorted_p[1]), 6),
        "probs_7": {k: round(v, 6) for k, v in p7.items()},
    }


def adapter_dir_for(seed: int) -> Path:
    return R101_CACHE / "adapters" / f"qwen2_r101_crop7v7_s{seed}"


def train_meta_for(seed: int) -> Path:
    return RAW_DIR / f"r101_q2_crop7v7_s{seed}_train_meta.json"


def do_prep_protocol() -> None:
    for sub in ("adapters", "raw", "scripts"):
        (R101_CACHE / sub).mkdir(parents=True, exist_ok=True)
    (R101_ARTIFACTS / "preds").mkdir(parents=True, exist_ok=True)

    r81_m = json.loads(R81_META.read_text(encoding="utf-8"))
    assert sha256_file(R81_ADAPTER / "adapter_model.safetensors") == r81_m["lora_sha256"]
    assert sha256_file(R81_ADAPTER / "visual_merger_bf16.safetensors") == r81_m["merger_sha256"]

    cr = json.loads(CORPUS_P.read_text(encoding="utf-8"))
    crops = cr["crops"]
    assert len(crops) == 1680
    for ex in crops:
        assert_not_sealed_board(ex["board_id"])
        assert ex["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_path(Path(ex["image_path"]))

    ev_t768 = json.loads(T768_IN_P.read_text(encoding="utf-8"))
    ev_sub = json.loads(SUB448_IN_P.read_text(encoding="utf-8"))
    assert ev_t768.get("gt_included") is False and len(ev_t768["views"]) == 2200
    assert ev_sub.get("gt_included") is False and len(ev_sub["views"]) == 2412
    assert R96_S101_T768_CALLS.is_file() and R96_S101_SUB448_CALLS.is_file()

    protocol = {
        "schema_version": "r101_protocol_v1",
        "round": "phase1_round101",
        "status": "PRE_REGISTERED",
        "goal": (
            "Establish 3-seed reproducibility (s101/s202/s303) & multi-seed saturation audit (12v/16v/20v) for "
            "Qwen2-VL-2B Multi-Scale Union + Crop7-v7 on DSLR_DEV_6FAM (583 GT) and 5-fresh (472 GT)."
        ),
        "warmstart_from": "R81 qwen2_r81_crop7v4",
        "warmstart_lora_sha256": r81_m["lora_sha256"],
        "warmstart_merger_sha256": r81_m["merger_sha256"],
        "corpus_path": str(CORPUS_P),
        "corpus_sha256": sha256_file(CORPUS_P),
        "t768_inputs_path": str(T768_IN_P),
        "t768_inputs_sha256": sha256_file(T768_IN_P),
        "sub448_inputs_path": str(SUB448_IN_P),
        "sub448_inputs_sha256": sha256_file(SUB448_IN_P),
        "r96_s101_t768_calls_sha256": sha256_file(R96_S101_T768_CALLS),
        "r96_s101_sub448_calls_sha256": sha256_file(R96_S101_SUB448_CALLS),
        "seeds": [101, 202, 303],
        "hypotheses": {
            "H1_3seed_stability": (
                "Standalone Union + Crop7-v7 Rot4 across s101/s202/s303 achieves mean Micro-F1 >= 0.545, "
                "mean Macro-F1 >= 0.395, mean ECE <= 0.150, and beats R85 Native T768+v4 (0.4117) on 3/3 seeds."
            ),
            "H2_multiseed_saturation": (
                "Evaluate 12-view Union + v7_3seed, 16-view Union + v6 + v7_3seed, and 20-view Union + v4+v6+v7_3seed "
                "via 10k paired family bootstrap vs R95 Union+v6, R85 T768+v4, and R96 s101 Union+v7."
            ),
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
    }
    (R101_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PREP_PROTOCOL_R101_OK")


def do_train(seed: int) -> None:
    import bitsandbytes as bnb
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import load_file, save_file
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    adapter_dir = adapter_dir_for(seed)
    meta_p = train_meta_for(seed)
    if meta_p.is_file() and (adapter_dir / "adapter_model.safetensors").is_file() and (adapter_dir / "visual_merger_bf16.safetensors").is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            sha256_file(adapter_dir / "adapter_model.safetensors") == m.get("lora_sha256")
            and sha256_file(adapter_dir / "visual_merger_bf16.safetensors") == m.get("merger_sha256")
        ):
            print(f"[qwen2_r101_crop7v7_s{seed}] Already completed & SHA-verified, skipping.", flush=True)
            print(f"TRAIN_QWEN2_CROP7V7_S{seed}_R101_OK wall={m['train_wall_s']}s loss_end={m['loss_last3'][-1]['loss']} peak={m['peak_vram_mib']}", flush=True)
            return

    r81_meta = json.loads(R81_META.read_text(encoding="utf-8"))
    assert sha256_file(R81_ADAPTER / "adapter_model.safetensors") == r81_meta["lora_sha256"]
    assert sha256_file(R81_ADAPTER / "visual_merger_bf16.safetensors") == r81_meta["merger_sha256"]
    adapter_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    crops = json.loads(CORPUS_P.read_text(encoding="utf-8"))["crops"]
    assert len(crops) == 1680
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(R81_ADAPTER), is_trainable=True)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(R81_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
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
    print(f"[qwen2_r101_crop7v7_s{seed}] Warm-start R81 verified | llm={len(llm_params)} merger={len(merger_params)}", flush=True)

    optimizer = bnb.optim.PagedAdamW8bit(
        [{"params": llm_params, "lr": 6e-5, "base_lr": 6e-5, "min_lr": 1e-5}, {"params": merger_params, "lr": 2e-5, "base_lr": 2e-5, "min_lr": 3e-6}],
        weight_decay=0.0,
    )

    grad_accum = 12
    total_updates = math.ceil(len(crops) / grad_accum)
    warmup = max(1, int(round(total_updates * 0.1)))
    eos_id = processor.tokenizer.eos_token_id
    rng = random.Random(seed)
    order = list(crops)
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
            m_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in merger_params if p.grad is not None))
            if m_gn > 0.0:
                merger_nonzero += 1
            gn = float(torch.nn.utils.clip_grad_norm_(llm_params + merger_params, 1.0).item())
            assert math.isfinite(gn) and gn > 0.0
            optimizer.step()
            step_logs.append({"u": u, "loss": round(sum(losses) / len(losses), 4), "gn": round(gn, 4), "m_gn": round(m_gn, 4)})
            if u == 5:
                pk = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                print(f"[qwen2_r101_crop7v7_s{seed}] step 5 peak_vram_mib={pk:.1f} loss={step_logs[-1]['loss']}", flush=True)
            if u % 20 == 0 or u == total_updates:
                print(f"[qwen2_r101_crop7v7_s{seed}] step {u}/{total_updates} loss={step_logs[-1]['loss']} m_gn={step_logs[-1]['m_gn']}", flush=True)

    merger_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.base_model.model.visual.merger.state_dict().items()}
    assert sha256_state_dict(get_peft_model_state_dict(model)) != init_lora_sha
    assert sha256_state_dict(merger_bf16) != init_merger_sha and merger_nonzero == total_updates
    model.save_pretrained(str(adapter_dir))
    m_path = adapter_dir / "visual_merger_bf16.safetensors"
    save_file(merger_bf16, str(m_path))

    meta = {
        "arm": f"qwen2_r101_crop7v7_s{seed}",
        "seed": seed,
        "warmstart_from": str(R81_ADAPTER),
        "steps": total_updates,
        "min_max_pixels": 102400,
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "patch_embed_float_dtypes": sorted(pe_dtypes),
        "merger_nonzero_steps": merger_nonzero,
        "lora_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
        "merger_sha256": sha256_file(m_path),
        "loss_first3": step_logs[:3],
        "loss_last3": step_logs[-3:],
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TRAIN_QWEN2_CROP7V7_S{seed}_R101_OK wall={meta['train_wall_s']}s loss_end={step_logs[-1]['loss']} peak={meta['peak_vram_mib']}", flush=True)


def do_infer(seed: int, in_p: Path, expected_n: int, out_name: str, meta_name: str, arm_tag: str, ok_prefix: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    adapter_dir = adapter_dir_for(seed)
    tr_meta = json.loads(train_meta_for(seed).read_text(encoding="utf-8"))
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(adapter_dir / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    doc = json.loads(in_p.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["views"]) == expected_n
    views = doc["views"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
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
                            "call_id": f"{arm_tag}__{v['view_id']}", "arm": arm_tag,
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
                    if len(existing) % 400 < bs or len(existing) == expected_n:
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[{arm_tag}] {len(existing)}/{expected_n} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 2 if bs > 2 else 1
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    parse_fails = sum(1 for r in all_rows if r.get("parse_status") == "parse_fail")
    meta = {
        "arm": arm_tag,
        "seed": seed,
        "min_max_pixels": 102400,
        "load_s": load_s,
        "total_infer_s": tot_gpu_s,
        "calls": len(all_rows),
        "parse_fail_count": parse_fails,
        "effective_batch_size": bs,
        "oom_fallbacks": oom_fb,
        "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram,
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{ok_prefix} calls={len(all_rows)} parse_fail={parse_fails} infer_s={tot_gpu_s}s peak={peak_vram} MiB bs={bs}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prep_protocol", "train", "infer_t768", "infer_sub448"), required=True)
    parser.add_argument("--seed", type=int, choices=(202, 303), default=None)
    args = parser.parse_args()
    if args.phase == "prep_protocol":
        do_prep_protocol()
        return
    if args.seed is None:
        raise ValueError(f"--seed is required for phase={args.phase}")
    if args.phase == "train":
        do_train(args.seed)
    elif args.phase == "infer_t768":
        do_infer(
            args.seed,
            T768_IN_P,
            2200,
            f"r101_q2_t768_v7_s{args.seed}_rot4_calls.jsonl",
            f"r101_q2_t768_v7_s{args.seed}_meta.json",
            f"qwen2_r101_t768_v7_s{args.seed}_rot4",
            f"INFER_Q2_T768_V7_S{args.seed}_R101_OK",
        )
    else:
        do_infer(
            args.seed,
            SUB448_IN_P,
            2412,
            f"r101_q2_sub448_v7_s{args.seed}_rot4_calls.jsonl",
            f"r101_q2_sub448_v7_s{args.seed}_meta.json",
            f"qwen2_r101_sub448_v7_s{args.seed}_rot4",
            f"INFER_Q2_SUB448_V7_S{args.seed}_R101_OK",
        )


if __name__ == "__main__":
    main()
