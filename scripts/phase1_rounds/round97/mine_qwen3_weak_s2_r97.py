"""Round 97 Step 2a: Self-Hard-Mine frozen Qwen3-VL-2B R92 Crop7-v7 on all 355 pure-train
(inductor, diode, transistor, ic) GT components from the 19 train_pool sides.
Strictly pure-train only (board_id not in FORBIDDEN_IN_TRAIN, assert_not_sealed_board).
CRITICAL ENV ISOLATION: Insert dependency-overlay FIRST; must run on transformers 4.57.x with use_model_defaults=False.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R80_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from PIL import Image  # noqa: E402
from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from prepare_r74_corpora import load_fics_gt  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402
from prepare_r84_corpora import CROP7_V5_PROMPT, render_redbox_crop_v5  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R92_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\adapters\qwen3_r92_crop7v7")
R92_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\raw\r92_crop7v7_train_meta.json")

R97_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213")
RAW_DIR = R97_CACHE / "raw"
CORPUS_DIR = R97_CACHE / "corpus"
CROPS_DIR = CORPUS_DIR / "q3_s2_mine_crops"

PIXEL_EDGE = 254016
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
TARGET_CLASSES = ("inductor", "diode", "transistor", "ic")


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
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57"), f"Qwen3 requires transformers 4.57.x, got {transformers.__version__}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    r92_m = json.loads(R92_META.read_text(encoding="utf-8"))
    assert file_sha256(R92_ADAPTER / "adapter_model.safetensors") == r92_m["lora_sha256"]

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    train_entries = sorted(
        [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e.get("r68_role") == "train_pool"],
        key=lambda x: x["side_id"],
    )
    assert len(train_entries) == 19

    items: List[Dict[str, Any]] = []
    for e in train_entries:
        sid, bid, fid = e["side_id"], e["board_id"], e["family_id"]
        assert_not_sealed_board(bid)
        assert bid not in FORBIDDEN_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        assert_not_sealed_path(tif_p)
        anns = [a for a in load_fics_gt(tif_p, csv_p) if a["label"] in TARGET_CLASSES]
        if not anns:
            continue
        with Image.open(tif_p) as im:
            rgb = im.convert("RGB")
            for idx, a in enumerate(anns):
                mid = f"{sid}_w{idx:03d}_{a['label']}"
                cp = CROPS_DIR / f"{mid}.png"
                if not cp.is_file():
                    render_redbox_crop_v5(
                        rgb, a["bbox"], out_size=504, context_scale=2.0, min_side=112.0, aug="orig", box_expand=0.05, box_width=2
                    ).save(cp, format="PNG")
                items.append({
                    "mine_id": mid, "side_id": sid, "board_id": bid, "family_id": fid,
                    "tif_path": str(tif_p), "gt_label": a["label"], "bbox": a["bbox"],
                    "crop_path": str(cp), "crop_sha256": file_sha256(cp),
                })

    assert len(items) == 355, f"Expected 355 target weak+IC items, got {len(items)}"
    calls_p = RAW_DIR / "r97_q3_s2_weak_mine_calls.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if calls_p.is_file():
        for ln in calls_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["mine_id"]] = r

    rem = [it for it in items if it["mine_id"] not in existing]
    load_s, bs, peak_vram = 0.0, 8, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": PIXEL_EDGE, "longest_edge": PIXEL_EDGE})
        processor.tokenizer.padding_side = "left"
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(R92_ADAPTER), is_trainable=False).eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        gen_cfg = GenerationConfig(
            max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
            eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        idx = 0
        mode = "a" if existing else "w"
        with calls_p.open(mode, encoding="utf-8") as f:
            while idx < len(rem):
                chunk = rem[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for it in chunk:
                        assert_not_sealed_board(it["board_id"])
                        assert it["board_id"] not in FORBIDDEN_IN_TRAIN
                        cp = Path(it["crop_path"])
                        assert_not_sealed_path(cp)
                        assert file_sha256(cp) == it["crop_sha256"]
                        with Image.open(cp) as im:
                            rgb = im.convert("RGB")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V5_PROMPT}]}]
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
                    for bi, it in enumerate(chunk):
                        raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        conf = extract_7class_confidence(gen_out.scores[0][bi], first_tok_ids, parsed["pred_label"])
                        row = {
                            "mine_id": it["mine_id"], "side_id": it["side_id"], "board_id": it["board_id"],
                            "family_id": it["family_id"], "gt_label": it["gt_label"],
                            "batch_size": len(chunk), "gpu_s_amortized": per_s, "raw_clean_text": raw_clean,
                            **parsed, **conf,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[it["mine_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 100 < bs or len(existing) == len(items):
                        print(f"[q3_r97_s2_mine] {len(existing)}/{len(items)} bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = 4 if bs > 4 else (2 if bs > 2 else 1)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    hard_confusions: List[Dict[str, Any]] = []
    wrong_cnt = low_conf_cnt = 0
    by_gt_hard: Counter = Counter()
    confusion_pairs: Counter = Counter()

    for it in items:
        r = existing[it["mine_id"]]
        gl = it["gt_label"]
        pl = r["pred_label"]
        p_true = float(r["probs_7"].get(gl, 0.0))
        is_wrong = (pl != gl)
        is_low_conf = (p_true < 0.70)
        if is_wrong:
            wrong_cnt += 1
            confusion_pairs[(gl, pl)] += 1
        elif is_low_conf:
            low_conf_cnt += 1
        if is_wrong or is_low_conf:
            by_gt_hard[gl] += 1
            hard_confusions.append({
                **it,
                "s2_v7_pred_label": pl,
                "s2_v7_p_true": round(p_true, 4),
                "is_wrong": is_wrong,
            })

    out_p = CORPUS_DIR / "r97_q3_s2_mined_weak_confusions.json"
    out_doc = {
        "schema_version": "r97_q3_s2_mined_weak_v1",
        "total_inspected": len(items),
        "wrong": wrong_cnt,
        "low_conf": low_conf_cnt,
        "hard_total": len(hard_confusions),
        "hard_by_gt_label": dict(sorted(by_gt_hard.items())),
        "confusion_pairs": {f"{k[0]}->{k[1]}": v for k, v in confusion_pairs.most_common()},
        "hard_confusions": hard_confusions,
    }
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    tot_gpu_s = round(sum(existing[it["mine_id"]]["gpu_s_amortized"] for it in items), 3)
    meta = {
        "arm": "qwen3_r97_s2_weak_miner", "total": len(items), "load_s": load_s, "total_infer_s": tot_gpu_s,
        "peak_vram_mib": peak_vram, "wrong": wrong_cnt, "low_conf": low_conf_cnt, "hard_total": len(hard_confusions),
        "hard_by_gt_label": dict(sorted(by_gt_hard.items())), "calls_sha256": file_sha256(calls_p),
    }
    (RAW_DIR / "r97_q3_s2_weak_mine_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"MINE_Q3_WEAK_S2_R97_OK total=355 wrong={wrong_cnt} low_conf={low_conf_cnt} hard_total={len(hard_confusions)} by_cls={dict(by_gt_hard)} peak={peak_vram} MiB", flush=True)


if __name__ == "__main__":
    main()
