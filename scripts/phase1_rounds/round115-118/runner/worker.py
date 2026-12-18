import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""Subprocess-isolated 3-model W/T DSLR smoke runner for Round 69 (GT-free)."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from dslr_tiling_r69 import (
    parse_deepseek_json_output,
    parse_qwen2_native_output,
    parse_qwen3_json_output,
)

MODEL_KEY_TO_NAME = {
    "qwen3": "Qwen3-VL-2B-Instruct",
    "qwen2": "Qwen2-VL-2B-Instruct",
    "deepseek": "DeepSeek-VL-1.3B-Chat",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def query_nvidia_smi() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,pstate,clocks.sm,temperature.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            timeout=10,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "pstate": parts[1],
            "clock_sm_mhz": float(parts[2]),
            "temp_c": float(parts[3]),
            "mem_used_mib": float(parts[4]),
            "mem_free_mib": float(parts[5]),
            "mem_total_mib": float(parts[6]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def build_call_plan(inputs_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for board in inputs_doc["boards"]:
        assert_not_sealed_board(board["board_id"])
        assert_not_sealed_path(board["whole_roi_png"])
        plan.append(
            {
                "call_id": f"{board['side_id']}__W",
                "board_id": board["board_id"],
                "side_id": board["side_id"],
                "family_id": board["family_id"],
                "mode": "W",
                "tile_index": None,
                "image_path": board["whole_roi_png"],
                "image_sha256": board["whole_roi_sha256"],
                "roi_w": board["roi_w"],
                "roi_h": board["roi_h"],
            }
        )
        for t in board["tiles"]:
            assert_not_sealed_path(t["image_path"])
            plan.append(
                {
                    "call_id": f"{board['side_id']}__T_{t['tile_index']:03d}",
                    "board_id": board["board_id"],
                    "side_id": board["side_id"],
                    "family_id": board["family_id"],
                    "mode": "T",
                    "tile_index": int(t["tile_index"]),
                    "image_path": t["image_path"],
                    "image_sha256": t["image_sha256"],
                    "roi_w": t["valid_w"],
                    "roi_h": t["valid_h"],
                }
            )
    return plan


def run_worker(model_key: str, plan_path: Path, config_path: Path, raw_dir: Path, resume: bool = False) -> None:
    from PIL import Image
    import torch

    torch.manual_seed(69)
    raw_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    inputs_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    assert inputs_doc.get("gt_included") is False, "Inputs JSON must not contain GT"

    model_name = MODEL_KEY_TO_NAME[model_key]
    m_cfg = protocol["models"][model_name]
    model_dir = m_cfg["snapshot_dir"]
    prompt_text = m_cfg["prompt"]
    prompt_sha = sha256_text(prompt_text)
    max_new_tokens = int(protocol["generation_config"]["max_new_tokens"])

    from shared import allow, ROOT
    calls = inputs_doc["requests"]
    for call in calls:
        allow(call["image_path"], call["approved_image_root"])
    deadline = float(os.environ["B2_PROCESS_DEADLINE"])
    checkpoint = os.environ.get("B2_CHECKPOINT")
    allowed = set(inputs_doc["call_ids"])
    calls = [call for call in calls if call["call_id"] in allowed]
    assert len(allowed) == len(calls)
    out_jsonl = raw_dir / f"smoke_{model_key}_calls.jsonl"
    meta_json = raw_dir / f"smoke_{model_key}_meta.json"

    completed: Dict[str, Dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            completed[row["call_id"]] = row
        print(f"[{model_key}] Resuming with {len(completed)}/{len(calls)} completed calls", flush=True)

    smi_start = query_nvidia_smi()
    t_proc_start = time.perf_counter()

    # Load only the selected model in isolated environment
    pe_hook_handle = None
    pe_logs: List[Dict[str, Any]] = []

    if model_key == "qwen3":
        overlay = m_cfg["overlay"]
        if overlay and str(overlay) not in sys.path:
            sys.path.insert(0, str(overlay))
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

        t_load0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            model_dir,
            local_files_only=True,
            size={"shortest_edge": 65536, "longest_edge": 589824},
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        ).eval()
        load_s = round(time.perf_counter() - t_load0, 3)
        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=eos_raw,
            pad_token_id=base_gen.pad_token_id,
            bos_token_id=base_gen.bos_token_id,
        )
    elif model_key == "qwen2":
        import transformers
        from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

        t_load0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            model_dir,
            local_files_only=True,
            min_pixels=65536,
            max_pixels=589824,
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        ).eval()
        load_s = round(time.perf_counter() - t_load0, 3)
        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=eos_raw,
            pad_token_id=base_gen.pad_token_id,
            bos_token_id=base_gen.bos_token_id,
        )

        def pe_hook(_m, hook_args):
            v = hook_args[0]
            assert v.is_floating_point(), f"Invalid patch_embed dtype: {v.dtype}"
            pe_logs.append(
                {
                    "dtype": str(v.dtype),
                    "shape": list(v.shape),
                    "min": round(float(v.min().item()), 4),
                    "max": round(float(v.max().item()), 4),
                }
            )

        pe_hook_handle = model.visual.patch_embed.register_forward_pre_hook(pe_hook)
    elif model_key == "deepseek":
        repo_src = Path(m_cfg["overlay"]).parent
        if str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))
        import transformers
        from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

        t_load0 = time.perf_counter()
        processor = VLChatProcessor.from_pretrained(model_dir, local_files_only=True)
        model = MultiModalityCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
        ).eval()
        load_s = round(time.perf_counter() - t_load0, 3)
        tok = processor.tokenizer
        eos_set = {int(tok.eos_token_id)}
    else:
        raise ValueError(f"Unknown model_key={model_key}")

    if checkpoint:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        from train import digest_state
        from shared import ROOT, read, sha, write
        path = ROOT / "adapters" / model_key / checkpoint
        state = read(path / "state.json")
        assert sha(path / "adapter_model.safetensors") == state["weight_file_sha"]
        saved = load_file(str(path / "adapter_model.safetensors"))
        assert digest_state(saved) == state["adapter_sha"]
        language = model.language_model if model_key == "deepseek" else model
        tuned = PeftModel.from_pretrained(language, path, is_trainable=False).eval()
        actual = get_peft_model_state_dict(tuned)
        assert set(actual) == set(saved)
        assert all(actual[k].shape == saved[k].shape and actual[k].dtype == saved[k].dtype
                   and torch.equal(actual[k].detach().cpu(), saved[k]) for k in saved)
        if model_key == "deepseek":
            model.language_model = tuned
        else:
            model = tuned
        write(raw_dir / "reload_proof.json", dict(weight_file_sha=state["weight_file_sha"],
              checkpoint=checkpoint, tensors=len(saved), exact=True, reloaded_sha=digest_state(actual)))
    torch.cuda.reset_peak_memory_stats(0)
    tf_ver = str(transformers.__version__)
    assert tf_ver == m_cfg["runtime_transformers"], tf_ver
    print(f"[{model_key}] Loaded {model_name} (transformers={tf_ver}) in {load_s}s; smi={smi_start}", flush=True)

    mode_flag = "a" if (resume and out_jsonl.exists() and len(completed) > 0) else "w"
    total_infer_s = sum(float(r.get("gpu_s", 0.0)) for r in completed.values())
    new_rows = 0

    try:
        with out_jsonl.open(mode_flag, encoding="utf-8") as f_out:
            for c in calls:
                cid = c["call_id"]
                if cid in completed:
                    continue
                if time.time() > deadline - 30:
                    raise TimeoutError("Process budget exhausted")
                request_start = time.perf_counter()
                img_p = Path(c["image_path"])
                assert sha256_file(img_p) == c["image_sha256"], f"SHA mismatch for {cid}"
                (raw_dir / "active.txt").write_text(cid, encoding="ascii")
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                img_w, img_h = rgb.size
                extra_diag: Dict[str, Any] = {"input_wh": [img_w, img_h]}

                if model_key in ("qwen3", "qwen2"):
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": rgb},
                                {"type": "text", "text": prompt_text},
                            ],
                        }
                    ]
                    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    extra_diag["template_sha256"] = sha256_text(txt)
                    inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                    if "image_grid_thw" in inputs:
                        thw = inputs["image_grid_thw"][0]
                        extra_diag["image_grid_thw"] = thw.tolist()
                        vis_tokens = int(thw[1].item() * thw[2].item() // 4)
                    else:
                        vis_tokens = int(inputs["pixel_values"].shape[0] // 4)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        if model_key == "qwen3":
                            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
                        else:
                            out_ids = model.generate(**inputs, generation_config=gen_cfg)
                    torch.cuda.synchronize()
                    gpu_s = round(time.perf_counter() - t0, 3)
                    toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                    eos_hit = bool(toks and toks[-1] in eos_set)
                    trunc = bool((not eos_hit) and len(toks) >= max_new_tokens)
                    raw_special = processor.decode(toks, skip_special_tokens=False)
                    raw_clean = processor.decode(toks, skip_special_tokens=True)
                    if model_key == "qwen3":
                        parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
                    else:
                        parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                        if pe_logs:
                            extra_diag["patch_embed_in"] = pe_logs[-1]
                else:
                    # DeepSeek expand2square diagnostic geometry
                    sq = max(img_w, img_h)
                    pad_x = (sq - img_w) / 2.0
                    pad_y = (sq - img_h) / 2.0
                    extra_diag["expand2square"] = {
                        "sq_size": sq,
                        "pad_left": pad_x,
                        "pad_top": pad_y,
                        "aspect_ratio": round(img_w / max(1, img_h), 4),
                    }
                    conv = [
                        {"role": "User", "content": f"<image_placeholder>{prompt_text}", "images": ["img"]},
                        {"role": "Assistant", "content": ""},
                    ]
                    prep = processor(conversations=conv, images=[rgb], force_batchify=True).to(
                        "cuda:0", dtype=torch.bfloat16
                    )
                    vis_tokens = int(prep["images_seq_mask"].sum().item())
                    tok = processor.tokenizer
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        inputs_embeds = model.prepare_inputs_embeds(**prep)
                        gen_out = model.language_model.generate(
                            inputs_embeds=inputs_embeds,
                            attention_mask=prep.attention_mask,
                            pad_token_id=tok.eos_token_id,
                            bos_token_id=tok.bos_token_id,
                            eos_token_id=tok.eos_token_id,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                        )
                    torch.cuda.synchronize()
                    gpu_s = round(time.perf_counter() - t0, 3)
                    toks = gen_out[0].cpu().tolist()
                    eos_hit = bool(toks and toks[-1] in eos_set)
                    trunc = bool((not eos_hit) and len(toks) >= max_new_tokens)
                    raw_special = tok.decode(toks, skip_special_tokens=False)
                    raw_clean = tok.decode(toks, skip_special_tokens=True)
                    parsed = parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)

                total_infer_s += gpu_s
                peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                row = {
                    "call_id": cid,
                    "model_key": model_key,
                    "model_name": model_name,
                    "board_id": c["board_id"],
                    "side_id": c["side_id"],
                    "family_id": c["family_id"],
                    "mode": c["mode"],
                    "tile_index": c["tile_index"],
                    "image_path": c["image_path"],
                    "image_sha256": c["image_sha256"],
                    "prompt_sha256": prompt_sha,
                    "vis_tokens": vis_tokens,
                    "gen_tokens": len(toks),
                    "token_ids": toks,
                    "request_wall_s": round(time.perf_counter() - request_start, 4),
                    "attempt": inputs_doc["attempt"],
                    "config_id": f"{model_key}_{c['mode']}{max_new_tokens}",
                    "eos_hit": eos_hit,
                    "truncated_512": trunc,
                    "gpu_s": gpu_s,
                    "peak_vram_mib": peak_mib,
                    "raw_text": raw_special,
                    "raw_clean_text": raw_clean,
                    "raw_text_sha256": sha256_text(raw_special),
                    "parsed_items": parsed["items"],
                    "parse_status": parsed["parse_status"],
                    "explicit_empty": parsed["explicit_empty"],
                    "format_used": parsed["format_used"],
                    "dropped_invalid": parsed["dropped_invalid"],
                    "diag": extra_diag,
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()
                completed[cid] = row
                new_rows += 1
                (raw_dir / "active.txt").write_text("", encoding="ascii")
                if new_rows % 10 == 0 or c["mode"] == "W":
                    print(
                        f"[{model_key}] {cid}: vis={vis_tokens} tok={len(toks)} eos={eos_hit} "
                        f"trunc={trunc} status={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s",
                        flush=True,
                    )
    finally:
        if pe_hook_handle is not None:
            pe_hook_handle.remove()

    smi_end = query_nvidia_smi()
    all_rows = [completed[c["call_id"]] for c in calls]
    trunc_n = sum(1 for r in all_rows if r["truncated_512"])
    meta = {
        "schema_version": "r69_worker_meta_v1",
        "model_key": model_key,
        "model_name": model_name,
        "gt_read_during_inference": False,
        "transformers_version": tf_ver,
        "torch_version": str(torch.__version__),
        "load_s": load_s,
        "total_infer_s": round(total_infer_s, 3),
        "wall_s": round(time.perf_counter() - t_proc_start, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "total_calls": len(all_rows),
        "w_calls": sum(1 for r in all_rows if r["mode"] == "W"),
        "t_calls": sum(1 for r in all_rows if r["mode"] == "T"),
        "trunc_512_count": trunc_n,
        "trunc_512_rate": round(trunc_n / max(1, len(all_rows)), 4),
        "nvidia_smi_start": smi_start,
        "nvidia_smi_end": smi_end,
        "calls_jsonl_path": str(out_jsonl),
        "calls_jsonl_sha256": sha256_file(out_jsonl),
    }
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"WORKER_OK {model_key}: calls={len(all_rows)} trunc={trunc_n}/{len(all_rows)} "
        f"infer_s={meta['total_infer_s']} wall_s={meta['wall_s']} peak_mib={meta['peak_vram_mib']}",
        flush=True,
    )


if __name__ == "__main__":
    run_worker(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), resume=True)
