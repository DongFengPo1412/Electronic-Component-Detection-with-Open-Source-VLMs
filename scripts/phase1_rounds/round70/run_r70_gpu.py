"""Subprocess-isolated 3-model GPU runner for Round 70 (Table A W_roi, s20_front T_768 calib, DeepSeek L1/L2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
R70_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path
from dslr_lib_r70 import (
    parse_deepseek_json_output,
    parse_qwen2_native_output,
    parse_qwen3_json_output,
    parse_quadrant_r70,
    parse_yes_no_r70,
)

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
RAW_DIR = R70_CACHE / "raw"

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


def build_calls_for_model(
    model_key: str,
    inputs_doc: Dict[str, Any],
    protocol: Dict[str, Any],
) -> List[Dict[str, Any]]:
    prompts = protocol["prompts"]
    model_name = MODEL_KEY_TO_NAME[model_key]
    w_prompt = prompts["w_roi_prompts"][model_name]
    calls: List[Dict[str, Any]] = []

    # 1. All 3 models run Workstream B: DSLR_DEV_6FAM W_roi (6 boards)
    for b in inputs_doc["w_roi_6board"]:
        assert_not_sealed_board(b["board_id"])
        assert_not_sealed_path(b["whole_roi_png"])
        calls.append(
            {
                "call_id": f"{model_key}__W_roi__{b['side_id']}",
                "workstream": "tableA_w_roi_6board",
                "arm": f"{model_key}__W_roi_1024",
                "mode": "W",
                "parser_kind": "box_detect",
                "board_id": b["board_id"],
                "side_id": b["side_id"],
                "family_id": b["family_id"],
                "tile_index": None,
                "target_class": None,
                "image_path": b["whole_roi_png"],
                "image_sha256": b["whole_roi_sha256"],
                "prompt": w_prompt,
                "max_new_tokens": 1024,
            }
        )

    s20 = inputs_doc["s20_front_t768"]
    tiles_by_idx = {int(t["tile_index"]): t for t in s20["tiles"]}

    if model_key in ("qwen3", "qwen2"):
        arm_name = "qwen3__T768_compact1024" if model_key == "qwen3" else "qwen2__T768_576tok_json"
        max_tok = 1024 if model_key == "qwen3" else 512
        for t in s20["tiles"]:
            assert_not_sealed_path(t["image_path"])
            calls.append(
                {
                    "call_id": f"{model_key}__T768__s20_front_T{t['tile_index']:03d}",
                    "workstream": "s20_t768_calibration",
                    "arm": arm_name,
                    "mode": "T",
                    "parser_kind": "box_detect",
                    "board_id": "s20",
                    "side_id": "s20_front",
                    "family_id": s20["family_id"],
                    "tile_index": int(t["tile_index"]),
                    "target_class": None,
                    "image_path": t["image_path"],
                    "image_sha256": t["image_sha256"],
                    "prompt": prompts["compact_t768_prompt"],
                    "max_new_tokens": max_tok,
                }
            )
    elif model_key == "deepseek":
        # Workstream C: 10 dense tiles x 2 prompts
        for tidx in s20["dense10_tile_indices"]:
            t = tiles_by_idx[int(tidx)]
            assert_not_sealed_path(t["image_path"])
            for arm_key, p_key in (("deepseek__dense10_1shot_json", "deepseek_1shot_json"), ("deepseek__dense10_ref_det", "deepseek_ref_det")):
                calls.append(
                    {
                        "call_id": f"{arm_key}__s20_front_T{tidx:03d}",
                        "workstream": "deepseek_dense10_prompt_probe",
                        "arm": arm_key,
                        "mode": "T_dense10",
                        "parser_kind": "box_detect",
                        "board_id": "s20",
                        "side_id": "s20_front",
                        "family_id": s20["family_id"],
                        "tile_index": int(tidx),
                        "target_class": None,
                        "image_path": t["image_path"],
                        "image_sha256": t["image_sha256"],
                        "prompt": prompts[p_key],
                        "max_new_tokens": 256,
                    }
                )
        # Workstream D: L1 presence
        l1_tpl = prompts["l1_presence_template"]
        for q in inputs_doc["deepseek_l1_presence"]:
            calls.append(
                {
                    "call_id": q["query_id"],
                    "workstream": "deepseek_l1_presence",
                    "arm": "deepseek__L1_presence",
                    "mode": "L1",
                    "parser_kind": "yes_no",
                    "board_id": "probe",
                    "side_id": q["control_type"],
                    "family_id": "probe",
                    "tile_index": None,
                    "target_class": q["target_class"],
                    "image_path": q["image_path"],
                    "image_sha256": q["image_sha256"],
                    "prompt": l1_tpl.format(cls=q["target_class"]),
                    "max_new_tokens": 16,
                }
            )
        # Workstream D: L2 quadrant flip/shift
        l2_tpl = prompts["l2_quadrant_template"]
        for q in inputs_doc["deepseek_l2_quadrant"]:
            calls.append(
                {
                    "call_id": q["query_id"],
                    "workstream": "deepseek_l2_quadrant",
                    "arm": "deepseek__L2_quadrant",
                    "mode": "L2",
                    "parser_kind": "quadrant",
                    "board_id": "probe",
                    "side_id": q["pair_id"],
                    "family_id": q["variant"],
                    "tile_index": None,
                    "target_class": q["target_class"],
                    "image_path": q["image_path"],
                    "image_sha256": q["image_sha256"],
                    "prompt": l2_tpl.format(cls=q["target_class"]),
                    "max_new_tokens": 24,
                }
            )
    return calls


def run_worker(model_key: str, resume: bool = False) -> None:
    from PIL import Image
    import torch

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((R70_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    inputs_doc = json.loads((R70_CACHE / "r70_inputs_only.json").read_text(encoding="utf-8"))
    assert inputs_doc.get("gt_included") is False

    model_name = MODEL_KEY_TO_NAME[model_key]
    m_cfg = protocol["models"][model_name]
    model_dir = m_cfg["snapshot_dir"]
    calls = build_calls_for_model(model_key, inputs_doc, protocol)

    out_jsonl = RAW_DIR / f"r70_{model_key}_calls.jsonl"
    meta_json = RAW_DIR / f"r70_{model_key}_meta.json"
    completed: Dict[str, Dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                completed[row["call_id"]] = row
        print(f"[{model_key}] Resuming {len(completed)}/{len(calls)}", flush=True)

    smi_start = query_nvidia_smi()
    t_proc0 = time.perf_counter()
    pe_hook_handle = None
    pe_logs: List[Dict[str, Any]] = []

    if model_key == "qwen3":
        ov = m_cfg["overlay"]
        if ov and str(ov) not in sys.path:
            sys.path.insert(0, str(ov))
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

        t_l0 = time.perf_counter()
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
        load_s = round(time.perf_counter() - t_l0, 3)
        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    elif model_key == "qwen2":
        import transformers
        from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

        t_l0 = time.perf_counter()
        # 451584 = 576 * 28 * 28 -> exact 576 merged visual tokens matching Qwen3 & DeepSeek
        processor = AutoProcessor.from_pretrained(
            model_dir,
            local_files_only=True,
            min_pixels=65536,
            max_pixels=451584,
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        ).eval()
        load_s = round(time.perf_counter() - t_l0, 3)
        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])

        def pe_hook(_m, hook_args):
            v = hook_args[0]
            assert v.is_floating_point(), f"Invalid patch_embed dtype: {v.dtype}"
            pe_logs.append({"dtype": str(v.dtype), "shape": list(v.shape)})

        pe_hook_handle = model.visual.patch_embed.register_forward_pre_hook(pe_hook)
    else:
        repo_src = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
        if str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))
        import transformers
        from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

        t_l0 = time.perf_counter()
        processor = VLChatProcessor.from_pretrained(model_dir, local_files_only=True)
        model = MultiModalityCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
        ).eval()
        load_s = round(time.perf_counter() - t_l0, 3)
        tok = processor.tokenizer
        eos_set = {int(tok.eos_token_id)}

    torch.cuda.reset_peak_memory_stats(0)
    tf_ver = str(transformers.__version__)
    print(f"[{model_key}] Loaded {model_name} (tf={tf_ver}) in {load_s}s; calls={len(calls)}; smi={smi_start}", flush=True)

    mode_flag = "a" if (resume and out_jsonl.exists() and len(completed) > 0) else "w"
    total_infer_s = sum(float(r.get("gpu_s", 0.0)) for r in completed.values())
    new_rows = 0

    try:
        with out_jsonl.open(mode_flag, encoding="utf-8") as f_out:
            for c in calls:
                cid = c["call_id"]
                if cid in completed:
                    continue
                img_p = Path(c["image_path"])
                assert sha256_file(img_p) == c["image_sha256"], f"SHA mismatch for {cid}"
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                img_w, img_h = rgb.size
                max_tok = int(c["max_new_tokens"])
                prompt_text = c["prompt"]
                prompt_sha = sha256_text(prompt_text)
                extra_diag: Dict[str, Any] = {"input_wh": [img_w, img_h]}

                if model_key in ("qwen3", "qwen2"):
                    gen_cfg = GenerationConfig(
                        max_new_tokens=max_tok,
                        do_sample=False,
                        repetition_penalty=1.0,
                        eos_token_id=base_gen.eos_token_id,
                        pad_token_id=base_gen.pad_token_id,
                        bos_token_id=base_gen.bos_token_id,
                    )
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
                    inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                    if "image_grid_thw" in inputs:
                        thw = inputs["image_grid_thw"][0]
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
                    trunc = bool((not eos_hit) and len(toks) >= max_tok)
                    raw_special = processor.decode(toks, skip_special_tokens=False)
                    raw_clean = processor.decode(toks, skip_special_tokens=True)
                    if model_key == "qwen3":
                        parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
                    else:
                        parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                        if pe_logs:
                            extra_diag["patch_embed_in"] = pe_logs[-1]
                else:
                    sq = max(img_w, img_h)
                    extra_diag["expand2square"] = {
                        "sq_size": sq,
                        "pad_left": (sq - img_w) / 2.0,
                        "pad_top": (sq - img_h) / 2.0,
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
                            max_new_tokens=max_tok,
                            do_sample=False,
                            use_cache=True,
                        )
                    torch.cuda.synchronize()
                    gpu_s = round(time.perf_counter() - t0, 3)
                    toks = gen_out[0].cpu().tolist()
                    eos_hit = bool(toks and toks[-1] in eos_set)
                    trunc = bool((not eos_hit) and len(toks) >= max_tok)
                    raw_special = tok.decode(toks, skip_special_tokens=False)
                    raw_clean = tok.decode(toks, skip_special_tokens=True)
                    if c["parser_kind"] == "yes_no":
                        parsed = parse_yes_no_r70(raw_clean)
                    elif c["parser_kind"] == "quadrant":
                        parsed = parse_quadrant_r70(raw_clean)
                    else:
                        parsed = parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)

                total_infer_s += gpu_s
                peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                row = {
                    "call_id": cid,
                    "workstream": c["workstream"],
                    "arm": c["arm"],
                    "model_key": model_key,
                    "model_name": model_name,
                    "board_id": c["board_id"],
                    "side_id": c["side_id"],
                    "family_id": c["family_id"],
                    "mode": c["mode"],
                    "tile_index": c["tile_index"],
                    "target_class": c["target_class"],
                    "parser_kind": c["parser_kind"],
                    "image_path": c["image_path"],
                    "image_sha256": c["image_sha256"],
                    "prompt_sha256": prompt_sha,
                    "max_new_tokens": max_tok,
                    "vis_tokens": vis_tokens,
                    "gen_tokens": len(toks),
                    "eos_hit": eos_hit,
                    "truncated": trunc,
                    "gpu_s": gpu_s,
                    "peak_vram_mib": peak_mib,
                    "raw_text": raw_special,
                    "raw_clean_text": raw_clean,
                    "raw_text_sha256": sha256_text(raw_special),
                    "parsed": parsed,
                    "diag": extra_diag,
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()
                completed[cid] = row
                new_rows += 1
                if new_rows % 10 == 0 or c["mode"] == "W":
                    extra_s = parsed.get("answer") if "answer" in parsed else f"n={len(parsed.get('items', []))}"
                    print(
                        f"[{model_key}] {cid}: vis={vis_tokens} tok={len(toks)}/{max_tok} "
                        f"eos={eos_hit} trunc={trunc} st={parsed.get('parse_status')} {extra_s} {gpu_s}s",
                        flush=True,
                    )
    finally:
        if pe_hook_handle is not None:
            pe_hook_handle.remove()

    smi_end = query_nvidia_smi()
    all_rows = [completed[c["call_id"]] for c in calls]
    meta = {
        "schema_version": "r70_worker_meta_v1",
        "model_key": model_key,
        "model_name": model_name,
        "gt_read_during_inference": False,
        "transformers_version": tf_ver,
        "load_s": load_s,
        "total_infer_s": round(total_infer_s, 3),
        "wall_s": round(time.perf_counter() - t_proc0, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "total_calls": len(all_rows),
        "nvidia_smi_start": smi_start,
        "nvidia_smi_end": smi_end,
        "calls_jsonl_path": str(out_jsonl),
        "calls_jsonl_sha256": sha256_file(out_jsonl),
    }
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"WORKER_R70_OK {model_key}: calls={len(all_rows)} infer_s={meta['total_infer_s']} "
        f"wall_s={meta['wall_s']} peak_mib={meta['peak_vram_mib']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("all", "qwen3", "qwen2", "deepseek"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.model == "all":
        for mk in ("qwen3", "qwen2", "deepseek"):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--model", mk]
            if args.resume:
                cmd.append("--resume")
            print(f"=== Launching isolated R70 subprocess for {mk} ===", flush=True)
            subprocess.run(cmd, check=True)
        print("ALL_3_WORKERS_R70_OK", flush=True)
    else:
        run_worker(args.model, resume=args.resume)


if __name__ == "__main__":
    main()
