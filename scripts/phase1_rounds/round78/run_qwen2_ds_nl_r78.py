"""Round 78 Qwen2 & DeepSeek True NL Re-Inference on Unseen 60-Query Benchmark.
Run --model qwen2 and --model deepseek in separate isolated subprocesses (no dependency-overlay!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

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

from guard_r68 import assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import parse_deepseek_json_output, parse_qwen2_native_output  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"

Q2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
Q2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
DS_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\ds_sub384_s1")
DS_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_ds_sub384_s1_train_meta.json")

R78_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213")
RAW_DIR = R78_CACHE / "raw"
CORPUS_DIR = R78_CACHE / "corpus"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def run_qwen2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tr_meta = json.loads(Q2_META.read_text(encoding="utf-8"))
    assert sha256_file(Q2_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(Q2_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    ev_doc = json.loads((CORPUS_DIR / "r78_nl_eval_60_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    queries = ev_doc["queries"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=451584)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(Q2_ADAPTER), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(Q2_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    out_jsonl = RAW_DIR / "r78_qwen2_r76_s1_calls.jsonl"
    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_c = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, q in enumerate(queries):
            ip = Path(q["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == q["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": q["qwen2_prompt"]}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= 768)
            if trunc:
                trunc_c += 1
            raw_special = processor.decode(toks, skip_special_tokens=False)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
            f.write(
                json.dumps(
                    {
                        "call_id": f"qwen2_r76_s1_600_nl__{q['query_id']}",
                        "arm": "qwen2_r76_s1_600_nl",
                        "model_key": "qwen2",
                        "query_id": q["query_id"],
                        "query_type": q["query_type"],
                        "side_id": q["side_id"],
                        "gen_tokens": len(toks),
                        "eos_hit": eos_hit,
                        "truncated": trunc,
                        "gpu_s": gpu_s,
                        "raw_special_text": raw_special,
                        "raw_clean_text": raw_clean,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if (i + 1) % 15 == 0 or i + 1 == len(queries):
                print(f"[qwen2_r76_nl] {i + 1}/60 ({q['query_type']}) st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    meta = {
        "arm": "qwen2_r76_s1_600_nl",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(queries),
        "truncated_calls": trunc_c,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r78_qwen2_r76_s1_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_NL_OK calls={len(queries)} infer_s={meta['total_infer_s']} peak={meta['peak_vram_mib']}", flush=True)


def run_deepseek() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tr_meta = json.loads(DS_META.read_text(encoding="utf-8"))
    assert sha256_file(DS_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(DS_ADAPTER / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    ev_doc = json.loads((CORPUS_DIR / "r78_nl_eval_60_inputs_only.json").read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    queries = ev_doc["queries"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(DS_ADAPTER), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(DS_ADAPTER / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    out_jsonl = RAW_DIR / "r78_deepseek_r75_calls.jsonl"
    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_c = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, q in enumerate(queries):
            ip = Path(q["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == q["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{q['prompt']}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=eos_id, bos_token_id=tok.bos_token_id, eos_token_id=eos_id,
                    max_new_tokens=256, do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = gen_out[0].cpu().tolist()
            eos_hit = bool(toks and toks[-1] == eos_id)
            trunc = bool((not eos_hit) and len(toks) >= 256)
            if trunc:
                trunc_c += 1
            raw_clean = tok.decode(toks, skip_special_tokens=True)
            parsed = parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)
            f.write(
                json.dumps(
                    {
                        "call_id": f"deepseek_r75_sub384_nl__{q['query_id']}",
                        "arm": "deepseek_r75_sub384_nl",
                        "model_key": "deepseek",
                        "query_id": q["query_id"],
                        "query_type": q["query_type"],
                        "side_id": q["side_id"],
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
            if (i + 1) % 15 == 0 or i + 1 == len(queries):
                print(f"[ds_r75_nl] {i + 1}/60 ({q['query_type']}) st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    meta = {
        "arm": "deepseek_r75_sub384_nl",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(queries),
        "truncated_calls": trunc_c,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r78_deepseek_r75_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_DEEPSEEK_NL_OK calls={len(queries)} infer_s={meta['total_infer_s']} peak={meta['peak_vram_mib']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen2", "deepseek", "all"), default="all")
    args = parser.parse_args()
    if args.model == "all":
        for m in ("qwen2", "deepseek"):
            print(f"=== Subprocess R78 NL [{m}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", m], check=True)
        print("QWEN2_DS_NL_R78_OK", flush=True)
    elif args.model == "qwen2":
        run_qwen2()
    else:
        run_deepseek()


if __name__ == "__main__":
    main()
