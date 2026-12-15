"""Qwen3-VL-2B-Instruct Round 82:
Track A: Full-res 768px batched Stage-1 (BF16 b4 vs 4-bit NF4-LLM+BF16-Vision b4) + Stage-2 batch=8 on s20_front (35 tiles).
Track B1: Pure FICS-DSLR -> FPIC12 zero-shot cross-domain (12 windows) with Stage-2 batch=8 confidence.
Each phase runs in its own isolated subprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R76_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen3_json_output, reconstruct_board_from_tile_preds, same_class_nms  # noqa: E402
from prepare_r76_corpora import render_redbox_crop_aug  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R80_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101")
R80_TR_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_train_meta.json")
S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")

R82_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213")
INPUTS_DIR = R82_CACHE / "inputs"
RAW_DIR = R82_CACHE / "raw"
CROPS_DIR = R82_CACHE / "stage2_crops"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)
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


def _run_batched_crop7_conf(props: List[Dict[str, Any]], out_jsonl: Path, arm_id: str, case_key: str, batch_size: int = 8) -> Dict[str, Any]:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    tr_meta = json.loads(R80_TR_META.read_text(encoding="utf-8"))
    assert sha256_file(R80_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        return {"arm": arm_id, "load_s": 0.0, "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl)}

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    processor.tokenizer.padding_side = "left"
    first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
    assert len(set(first_tok_ids.values())) == 7

    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R80_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for start in range(0, len(props), batch_size):
            chunk = props[start : start + batch_size]
            texts, rgbs = [], []
            for p in chunk:
                ip = Path(p["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == p["image_sha256"]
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
            batch_s = time.perf_counter() - ts
            tot_gpu_s += batch_s
            per_item_s = round(batch_s / max(1, len(chunk)), 4)
            step0_all = gen_out.scores[0]
            for bi, p in enumerate(chunk):
                toks = gen_out.sequences[bi, prompt_len:].tolist()
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_crop7_label(raw_clean)
                conf = extract_7class_confidence(step0_all[bi], first_tok_ids, parsed["pred_label"])
                row = {
                    "call_id": f"{arm_id}_s2__{p['crop_id']}",
                    "arm": arm_id,
                    case_key: p[case_key],
                    "crop_id": p["crop_id"],
                    "batch_size": len(chunk),
                    "gpu_s_amortized": per_item_s,
                    "raw_clean_text": raw_clean,
                    **parsed,
                    **conf,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return {
        "arm": arm_id,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "batch_size": batch_size,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }


def _trim_at_first_eos(toks: List[int], eos_set: set, max_new: int) -> tuple[List[int], bool, bool]:
    for idx, tid in enumerate(toks):
        if tid in eos_set:
            return toks[: idx + 1], True, False
    return toks, False, len(toks) >= max_new


def do_s20_batched_s1(mode_tag: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    s1_jsonl = RAW_DIR / f"r82_s20_{mode_tag}_s1_calls.jsonl"
    s1_meta_p = RAW_DIR / f"r82_s20_{mode_tag}_s1_meta.json"
    s2_in_p = INPUTS_DIR / f"r82_s20_{mode_tag}_s2_inputs_only.json"
    if s1_meta_p.is_file() and s2_in_p.is_file() and s1_jsonl.is_file():
        m = json.loads(s1_meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 35 and sha256_file(s1_jsonl) == m.get("calls_sha256"):
            print(f"[s20_{mode_tag}_s1] Already completed & SHA-verified, skipping.", flush=True)
            return

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads((INPUTS_DIR / "r82_s20_35tiles_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    tiles = doc["tiles"]
    assert len(tiles) == 35

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

    if mode_tag == "nf4_b4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            quantization_config=bnb_cfg, device_map={"": "cuda:0"},
        )
        assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n), "Vision must stay unquantized BF16"
    else:
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        )

    model = PeftModel.from_pretrained(base_model, str(R75_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    batch_size = 4
    rows_all: List[Dict[str, Any]] = []
    oom_fallbacks = 0

    def _run_chunk(sub_tiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        texts, rgbs = [], []
        for t in sub_tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_board(t["board_id"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            rgbs.append(rgb)
        inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
        prompt_len = int(inputs["input_ids"].shape[1])
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - ts
        per_s = round(elapsed / max(1, len(sub_tiles)), 3)
        out_rows = []
        for bi, t in enumerate(sub_tiles):
            raw_toks = out_ids[bi, prompt_len:].tolist()
            toks, eos_hit, trunc = _trim_at_first_eos(raw_toks, eos_set, 768)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            tidx = int(t["tile_index"])
            out_rows.append(
                {
                    "call_id": f"s20_{mode_tag}_s1__T{tidx:03d}",
                    "arm": f"qwen3_r82_s1_{mode_tag}",
                    "side_id": "s20_front",
                    "board_id": "s20",
                    "tile_index": tidx,
                    "batch_size": len(sub_tiles),
                    "gen_tokens": len(toks),
                    "eos_hit": eos_hit,
                    "truncated": trunc,
                    "gpu_s_amortized": per_s,
                    "batch_wall_s": round(elapsed, 3) if bi == 0 else 0.0,
                    "raw_clean_text": raw_clean,
                    "parsed": parsed,
                }
            )
        return out_rows

    tot_wall_s = 0.0
    for start in range(0, len(tiles), batch_size):
        chunk = tiles[start : start + batch_size]
        try:
            sub_rows = _run_chunk(chunk)
            rows_all.extend(sub_rows)
            tot_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
        except torch.cuda.OutOfMemoryError:
            oom_fallbacks += 1
            torch.cuda.empty_cache()
            print(f"[s20_{mode_tag}_s1] OOM at start={start}, falling back to bs=2/1", flush=True)
            for j in range(0, len(chunk), 2):
                sub2 = chunk[j : j + 2]
                try:
                    sub_rows = _run_chunk(sub2)
                    rows_all.extend(sub_rows)
                    tot_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
                except torch.cuda.OutOfMemoryError:
                    oom_fallbacks += 1
                    torch.cuda.empty_cache()
                    for one in sub2:
                        sub_rows = _run_chunk([one])
                        rows_all.extend(sub_rows)
                        tot_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
        print(f"[s20_{mode_tag}_s1] {min(start + len(chunk), 35)}/35 wall={tot_wall_s:.2f}s", flush=True)

    with s1_jsonl.open("w", encoding="utf-8") as f:
        for r in rows_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tile_specs = [TileSpec(**t["tile_spec"]) for t in tiles]
    tile_parsed = {r["tile_index"]: r["parsed"]["items"] for r in rows_all}
    recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed, iou_thresh=0.50)

    out_dir = CROPS_DIR / f"s20_{mode_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    s2_props: List[Dict[str, Any]] = []
    with Image.open(S20_TIF) as im:
        board_rgb = im.convert("RGB")
        for idx, box in enumerate(recon["post_nms_boxes"]):
            cid = f"s20_{mode_tag}_p{idx:04d}"
            cp = out_dir / f"{cid}.png"
            render_redbox_crop_aug(board_rgb, box["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(cp, format="PNG")
            s2_props.append(
                {
                    "crop_id": cid,
                    "side_id": "s20_front",
                    "board_id": "s20",
                    "orig_label": box["label"],
                    "bbox": box["bbox"],
                    "score": box["score"],
                    "image_path": str(cp),
                    "image_sha256": sha256_file(cp),
                }
            )

    s2_in_p.write_text(json.dumps({"gt_included": False, "side_id": "s20_front", "total": len(s2_props), "proposals": s2_props}, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": f"qwen3_r82_s1_{mode_tag}_s1",
        "mode_tag": mode_tag,
        "load_s": load_s,
        "total_infer_s": round(tot_wall_s, 3),
        "calls": len(rows_all),
        "oom_fallbacks": oom_fallbacks,
        "truncated_calls": sum(1 for r in rows_all if r["truncated"]),
        "reconstructed_counts": recon["counts"],
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(s1_jsonl),
        "gt_read_during_inference": False,
    }
    s1_meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"S20_{mode_tag.upper()}_S1_OK calls=35 props={len(s2_props)} infer_s={meta['total_infer_s']}s peak={meta['peak_vram_mib']} MiB oom={oom_fallbacks}", flush=True)


def do_s20_batched_s2(mode_tag: str) -> None:
    out_jsonl = RAW_DIR / f"r82_s20_{mode_tag}_s2_calls.jsonl"
    meta_p = RAW_DIR / f"r82_s20_{mode_tag}_s2_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(out_jsonl) == m.get("calls_sha256"):
            print(f"[s20_{mode_tag}_s2] Already completed, skipping.", flush=True)
            return
    doc = json.loads((INPUTS_DIR / f"r82_s20_{mode_tag}_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    res = _run_batched_crop7_conf(doc["proposals"], out_jsonl, f"qwen3_r82_s1_{mode_tag}", "side_id", batch_size=8)
    meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"S20_{mode_tag.upper()}_S2_OK calls={res['calls']} infer_s={res['total_infer_s']}s", flush=True)


def do_fpic12_s1() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    s1_jsonl = RAW_DIR / "r82_fpic12_q3_s1_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_q3_s1_meta.json"
    s2_in_p = INPUTS_DIR / "r82_fpic12_q3_s2_inputs_only.json"
    if meta_p.is_file() and s2_in_p.is_file() and s1_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 12 and sha256_file(s1_jsonl) == m.get("calls_sha256"):
            print("[fpic12_q3_s1] Already completed, skipping.", flush=True)
            return

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    doc = json.loads((INPUTS_DIR / "r82_fpic12_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    windows = doc["windows"]
    assert len(windows) == 12

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R75_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_count = 0
    s2_props: List[Dict[str, Any]] = []
    out_dir = CROPS_DIR / "fpic12_q3"
    out_dir.mkdir(parents=True, exist_ok=True)

    with s1_jsonl.open("w", encoding="utf-8") as f:
        for i, w in enumerate(windows):
            ip = Path(w["image_path"])
            assert_not_sealed_board(w["family"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == w["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= 768)
            if trunc:
                trunc_count += 1
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            f.write(
                json.dumps(
                    {
                        "call_id": f"fpic12_q3_s1__{w['case_id']}",
                        "arm": "qwen3_r82_fpic12_cross",
                        "case_id": w["case_id"],
                        "window_id": w["window_id"],
                        "family": w["family"],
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
            f.flush()
            mapped = []
            for it in parsed["items"]:
                nx1, ny1, nx2, ny2 = [max(0.0, min(1000.0, float(v))) for v in it["norm_box"]]
                px1, py1, px2, py2 = [round(v * 768.0 / 1000.0, 2) for v in (nx1, ny1, nx2, ny2)]
                if px2 > px1 + 1.0 and py2 > py1 + 1.0:
                    mapped.append({"label": it["label"], "bbox": [px1, py1, px2, py2], "score": 1.0})
            post_nms = same_class_nms(mapped, iou_thresh=0.50)
            for idx, box in enumerate(post_nms):
                cid = f"q3_fpic_{w['window_id']}_p{idx:04d}"
                cp = out_dir / f"{cid}.png"
                render_redbox_crop_aug(rgb, box["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(cp, format="PNG")
                s2_props.append(
                    {
                        "crop_id": cid,
                        "case_id": w["case_id"],
                        "window_id": w["window_id"],
                        "family": w["family"],
                        "orig_label": box["label"],
                        "bbox": box["bbox"],
                        "score": box["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )
            print(f"[fpic12_q3_s1] {i + 1}/12 {w['window_id']} n_nms={len(post_nms)} {gpu_s}s", flush=True)

    s2_in_p.write_text(json.dumps({"gt_included": False, "total": len(s2_props), "proposals": s2_props}, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": "qwen3_r82_fpic12_cross_s1",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": 12,
        "truncated_calls": trunc_count,
        "total_stage2_proposals": len(s2_props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(s1_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_Q3_S1_OK calls=12 props={len(s2_props)} infer_s={meta['total_infer_s']}s", flush=True)


def do_fpic12_s2() -> None:
    out_jsonl = RAW_DIR / "r82_fpic12_q3_s2_calls.jsonl"
    meta_p = RAW_DIR / "r82_fpic12_q3_s2_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[fpic12_q3_s2] Already completed, skipping.", flush=True)
            return
    doc = json.loads((INPUTS_DIR / "r82_fpic12_q3_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    res = _run_batched_crop7_conf(doc["proposals"], out_jsonl, "qwen3_r82_fpic12_cross", "case_id", batch_size=8)
    meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FPIC12_Q3_S2_OK calls={res['calls']} infer_s={res['total_infer_s']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=(
            "s20_bf16_b4_s1", "s20_bf16_b4_s2",
            "s20_nf4_b4_s1", "s20_nf4_b4_s2",
            "fpic12_q3_s1", "fpic12_q3_s2",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("s20_bf16_b4_s1", "s20_bf16_b4_s2", "s20_nf4_b4_s1", "s20_nf4_b4_s2", "fpic12_q3_s1", "fpic12_q3_s2"):
            print(f"=== Subprocess R82 Qwen3 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN3_R82_ALL_OK", flush=True)
    elif args.phase == "s20_bf16_b4_s1":
        do_s20_batched_s1("bf16_b4")
    elif args.phase == "s20_bf16_b4_s2":
        do_s20_batched_s2("bf16_b4")
    elif args.phase == "s20_nf4_b4_s1":
        do_s20_batched_s1("nf4_b4")
    elif args.phase == "s20_nf4_b4_s2":
        do_s20_batched_s2("nf4_b4")
    elif args.phase == "fpic12_q3_s1":
        do_fpic12_s1()
    elif args.phase == "fpic12_q3_s2":
        do_fpic12_s2()


if __name__ == "__main__":
    main()
