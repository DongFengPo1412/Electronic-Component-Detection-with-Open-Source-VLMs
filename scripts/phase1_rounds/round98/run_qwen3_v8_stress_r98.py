"""Round 98 Step 3: Run frozen Qwen3-VL-2B R97 Crop7-v8 Wide (504px ctx=2.6, PIXEL_EDGE=254016, bs=8)
across the 3 external/stress suites (strictly 1 GPU subprocess per suite):
  --suite fpic12 (644 views)
  --suite nl60   (884 views)
  --suite rob90  (2,992 views)
CRITICAL ENV ISOLATION: Insert dependency-overlay FIRST; must run on transformers 4.57.x with use_model_defaults=False.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R97_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213\adapters\qwen3_r97_crop7v8_wide")
R97_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213\raw\r97_crop7v8_wide_train_meta.json")

R98_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round98-20261213")
INPUTS_DIR = R98_CACHE / "inputs"
RAW_DIR = R98_CACHE / "raw"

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

SUITE_CFG = {
    "fpic12": ("r98_fpic12_v8_wide_rot4_inputs_only.json", "r98_v8_fpic12_rot4_calls.jsonl", "r98_v8_fpic12_meta.json", True, "INFER_R98_V8_FPIC12_OK"),
    "nl60": ("r98_nl60_v8_wide_rot4_inputs_only.json", "r98_v8_nl60_rot4_calls.jsonl", "r98_v8_nl60_meta.json", False, "INFER_R98_V8_NL60_OK"),
    "rob90": ("r98_rob90_v8_wide_rot4_inputs_only.json", "r98_v8_rob90_rot4_calls.jsonl", "r98_v8_rob90_meta.json", False, "INFER_R98_V8_ROB90_OK"),
}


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


def main() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=tuple(SUITE_CFG.keys()), required=True)
    args = parser.parse_args()

    assert transformers.__version__.startswith("4.57"), f"Qwen3 requires transformers 4.57.x, got {transformers.__version__}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tr_meta = json.loads(R97_META.read_text(encoding="utf-8"))
    assert sha256_file(R97_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    in_name, out_name, meta_name, is_fpic, ok_prefix = SUITE_CFG[args.suite]
    doc = json.loads((INPUTS_DIR / in_name).read_text(encoding="utf-8"))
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

        model = PeftModel.from_pretrained(base_model, str(R97_ADAPTER), is_trainable=False).eval()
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
                        if is_fpic:
                            assert v["family"] not in FORBIDDEN_SEALED_BOARDS
                        else:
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
                            "call_id": f"qwen3_r98_v8_{args.suite}__{v['view_id']}",
                            "arm": f"qwen3_r98_v8_{args.suite}_rot4",
                            "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                            **({k: v[k] for k in ("case_id", "window_id", "family", "query_id", "board_id") if k in v}),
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
                    if len(existing) % 400 < bs or len(existing) == len(views):
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[r98_v8_{args.suite}] {len(existing)}/{len(views)} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 4 if bs > 4 else (2 if bs > 2 else 1)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen3_r98_v8_{args.suite}_rot4", "pixel_edge": PIXEL_EDGE, "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb, "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl), "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{ok_prefix} calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


if __name__ == "__main__":
    main()
