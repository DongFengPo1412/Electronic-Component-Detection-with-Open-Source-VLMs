"""Qwen2-VL-2B-Instruct Round 85 Track A:
1,650-view (rot90, rot180, rot270) confidence inference over frozen R81 qwen2_r81_crop7v4 adapter.
Resumable per view; strict base transformers 4.46.x (NEVER dependency-overlay).
"""
from __future__ import annotations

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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R81_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")

R85_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213")
INPUTS_DIR = R85_CACHE / "inputs"
RAW_DIR = R85_CACHE / "raw"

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
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Expected transformers 4.46, got {transformers.__version__}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = RAW_DIR / "r85_q2_rot3_calls.jsonl"
    meta_p = RAW_DIR / "r85_q2_rot3_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 1650 and sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[r85_q2_rot3] Already completed & SHA-verified (1650 views), skipping.", flush=True)
            return

    tr_meta = json.loads(R81_META.read_text(encoding="utf-8"))
    assert sha256_file(R81_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(R81_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r85_q2_550_rot3_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]
    assert len(views) == 1650

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    remaining = [v for v in views if v["view_id"] not in existing]
    if remaining:
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(R81_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R81_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        gen_cfg = GenerationConfig(
            max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
            eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )

        torch.cuda.reset_peak_memory_stats(0)
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            for v in remaining:
                ip = Path(v["image_path"])
                assert_not_sealed_board(v["board_id"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == v["image_sha256"]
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
                    "call_id": f"q2_r85_rot3__{v['view_id']}",
                    "arm": "qwen2_r85_rot4_tta",
                    "view_id": v["view_id"],
                    "crop_id": v["crop_id"],
                    "view": v["view"],
                    "side_id": v["side_id"],
                    "board_id": v["board_id"],
                    "lat_s": lat_s,
                    "raw_clean_text": raw_clean,
                    **parsed,
                    **conf,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing[v["view_id"]] = row
                if len(existing) % 300 == 0 or len(existing) == 1650:
                    f.flush()
                    tot_s = sum(r["lat_s"] for r in existing.values())
                    print(f"[r85_q2_rot3] {len(existing)}/1650 gpu_s={tot_s:.1f}s last={parsed['pred_label']}({conf['p_pred_7']:.3f})", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    else:
        load_s, peak_vram = 0.0, 0.0

    all_rows = [existing[v["view_id"]] for v in views]
    meta = {
        "arm": "qwen2_r85_rot4_tta_rot3",
        "load_s": load_s,
        "total_infer_s": round(sum(r["lat_s"] for r in all_rows), 3),
        "calls": len(all_rows),
        "peak_vram_mib": peak_vram,
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_QWEN2_ROT3_R85_OK calls=1650 infer_s={meta['total_infer_s']}s peak={peak_vram} MiB", flush=True)


if __name__ == "__main__":
    main()
