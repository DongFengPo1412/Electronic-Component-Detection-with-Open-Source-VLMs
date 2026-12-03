"""Phase 1 Round 42: Calibrated Semantic Weighting (fro~0.75) + 4-Suite Verification of r35B128 & ens3_unm_cons2."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
R36_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round36-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R39_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R28_SCRIPTS, R36_SCRIPTS, R37_SCRIPTS, R39_SCRIPTS, R40_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    count_duplicates,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r20 import compute_adapter_fro, load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import fuse_distinct_views  # noqa: E402
import run_stage1_qwen3_r40 as r40_mod  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R42_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round42-20261129\phase1_round42_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round42-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def do_train(arm: str) -> None:
    assert arm in ("armA_r42_sem20_ew125", "armB_r42_sem20_ew15")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    proto_full = json.loads(R42_PROTO.read_text(encoding="utf-8"))
    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    arm_cfg = proto_full["arms"][arm]
    empty_loss_weight = float(arm_cfg["empty_loss_weight"])
    label_w = float(arm_cfg["label_weight"])
    coord_w = float(arm_cfg["coord_weight"])
    syntax_w = float(arm_cfg["syntax_weight"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])
    drop, wd = 0.05, 0.0

    check_dual_vram_gate()
    random.seed(20261122); np.random.seed(20261122); torch.manual_seed(20261122); torch.cuda.manual_seed_all(20261122)
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=drop, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    ))
    model.enable_input_require_grads()
    model.train()

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_updates = len(steps)
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=wd)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    saved_ckpts: Dict[str, Any] = {}
    step_logs = []
    empty_weighted_count = pos_weighted_count = coord_tokens_weighted = label_tokens_weighted = total_pos_tokens = 0

    for st in steps:
        u = int(st["update_step"])
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        n_ms = float(len(st["micro_steps"]))
        for ms in st["micro_steps"]:
            enc = encode_qwen3_sft_sample(processor, ms["tile_png_path"], ms["prompt_text"], ms["target_text"])
            assert enc["merged_visual_tokens"] == 576 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            labels = enc["labels"].to("cuda:0")

            if ms["category"] == "empty":
                sample_w = empty_loss_weight
                empty_weighted_count += 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev)
                    shift_logits = out.logits[:, :-1, :]
                    del out
                    shift_labels = labels[:, 1:]
                    valid = shift_labels.ne(-100)
                    sel_logits = shift_logits[valid].float()
                    del shift_logits
                    sel_labels = shift_labels[valid]
                    raw_loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
                    del sel_logits, sel_labels, shift_labels, valid
            else:
                sample_w = 1.0
                pos_weighted_count += 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**dev)
                    shift_logits = out.logits[:, :-1, :]
                    del out
                    shift_labels = labels[:, 1:]
                    valid = shift_labels.ne(-100)
                    sel_logits = shift_logits[valid].float()
                    del shift_logits
                    sel_labels = shift_labels[valid]
                    sel_ids = sel_labels.tolist()

                    state = "syntax"
                    w_list = []
                    c_cnt = l_cnt = 0
                    for idx, tid in enumerate(sel_ids):
                        if tid == 508:
                            state = "box"; w_list.append(syntax_w); continue
                        elif tid == 1125:
                            state = "syntax"; w_list.append(syntax_w); continue
                        elif state == "syntax" and tid == 330 and idx >= 2 and sel_ids[idx - 1] == 788 and sel_ids[idx - 2] == 1502:
                            state = "label"; w_list.append(syntax_w); continue
                        elif state == "label" and tid in (7115, 16707):
                            state = "syntax"; w_list.append(syntax_w); continue
                        if state == "box" and 15 <= tid <= 24:
                            w_list.append(coord_w); c_cnt += 1
                        elif state == "label":
                            w_list.append(label_w); l_cnt += 1
                        else:
                            w_list.append(syntax_w)
                    assert c_cnt > 0 and l_cnt > 0
                    coord_tokens_weighted += c_cnt
                    label_tokens_weighted += l_cnt
                    total_pos_tokens += len(sel_ids)

                    sel_w = torch.tensor(w_list, dtype=torch.float32, device=sel_logits.device)
                    per_tok = F.cross_entropy(sel_logits, sel_labels, reduction="none")
                    del sel_logits
                    raw_loss = (per_tok * sel_w).sum() / sel_w.sum()
                    del per_tok, sel_w, sel_labels, shift_labels, valid

            lv = float(raw_loss.detach().item())
            assert math.isfinite(lv)
            loss = (raw_loss * sample_w) / n_ms
            del raw_loss
            loss.backward()
            mlosses.append(lv)
            del loss, dev, labels, enc
            torch.cuda.empty_cache()

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (32, 64):
            print(f"[QWEN3_R42_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f}", flush=True)
        if u in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r42_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro,
            }
            print(f"[QWEN3_R42_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f} fro={fro}", flush=True)

    assert empty_weighted_count == 64 and pos_weighted_count == 192
    assert coord_tokens_weighted == 19799 and label_tokens_weighted == 4057
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "merged_visual_tokens": 576, "empty_loss_weight": empty_loss_weight,
        "label_weight": label_w, "coord_weight": coord_w, "syntax_weight": syntax_w,
        "empty_weighted_count": empty_weighted_count, "pos_weighted_count": pos_weighted_count,
        "coord_tokens_weighted": coord_tokens_weighted, "label_tokens_weighted": label_tokens_weighted,
        "total_pos_tokens": total_pos_tokens, "lora_dropout": drop, "weight_decay": wd,
        "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup, "total_updates": total_updates,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r42_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R42_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} coord_tok={coord_tokens_weighted} lbl_tok={label_tokens_weighted}", flush=True)


def do_infer(bundle: str) -> None:
    proto = json.loads(R42_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    if bundle == "armA_unm":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r42_armA_r42_sem20_ew125_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "armA_unm", "track1"
    elif bundle == "armB_unm":
        rec = json.loads((RAW_DIR / "stage1_qwen3_r42_armB_r42_sem20_ew15_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "armB_unm", "track1"
    elif bundle == "r35B128_ext_fastcons85":
        ckpt = proto["r35B128_ckpt"]
        ckpt_dir, w_file, w_sha = ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"]
        prefix, mode = "r35B128_unm", "ext"
    else:
        raise ValueError(f"Unknown bundle: {bundle}")

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(model, ckpt_dir, w_file, w_sha)
    assert isinstance(model, PeftModel), "NEVER call merge_and_unload() in bfloat16!"
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(
        max_new_tokens=int(fparams["max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
        no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
        eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    r40_mod.RAW_DIR = RAW_DIR
    if mode == "track1":
        fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        r40_mod.run_suite_unmerged(model, processor, fics_cases, prefix, True, "fics_dev6", eos_set, gen_cfg, fparams, require_576=True)
        r40_mod.run_suite_unmerged(model, processor, nat6_cases, prefix, True, "nat6", eos_set, gen_cfg, fparams, require_576=True)
        for t in (f"{prefix}_ng24", f"{prefix}_fastcons85"):
            for suite in ("fics_dev6", "nat6"):
                src = RAW_DIR / f"stage1_qwen3_r40_{t}_{suite}.jsonl"
                dst = RAW_DIR / f"stage1_qwen3_r42_{t}_{suite}.jsonl"
                if src.exists():
                    src.replace(dst)
    else:
        extra6 = json.loads((R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
        phone2 = json.loads((R18_CACHE / "qwen3_r18_phone2_inputs_only.json").read_text(encoding="utf-8"))["cases"]
        r40_mod.run_suite_unmerged(model, processor, extra6, prefix, False, "fpic_extra6", eos_set, gen_cfg, fparams, require_576=True)
        r40_mod.run_suite_unmerged(model, processor, phone2, prefix, False, "phone2", eos_set, gen_cfg, fparams, require_576=False)
        for suite in ("fpic_extra6", "phone2"):
            src = RAW_DIR / f"stage1_qwen3_r40_{prefix}_fastcons85_{suite}.jsonl"
            dst = RAW_DIR / f"stage1_qwen3_r42_{prefix}_fastcons85_{suite}.jsonl"
            if src.exists():
                src.replace(dst)


def do_ensemble_ext() -> None:
    proto = json.loads(R42_PROTO.read_text(encoding="utf-8"))
    ecfg = proto["ens3_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for suite in ("fpic_extra6", "phone2"):
        p_r22 = pathlib.Path(proto["r40_ext_inputs"][f"r22_unm_fastcons85_{suite}"]["path"])
        p_r27 = pathlib.Path(proto["r40_ext_inputs"][f"r27_unm_fastcons85_{suite}"]["path"])
        p_r35 = RAW_DIR / f"stage1_qwen3_r42_r35B128_unm_fastcons85_{suite}.jsonl"
        assert sha256_file(p_r22) == proto["r40_ext_inputs"][f"r22_unm_fastcons85_{suite}"]["sha256"]
        assert sha256_file(p_r27) == proto["r40_ext_inputs"][f"r27_unm_fastcons85_{suite}"]["sha256"]
        member_rows = [[json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] for p in (p_r22, p_r27, p_r35)]
        out_p = RAW_DIR / f"stage1_qwen3_r42_ens3_unm_cons2_{suite}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for row_idx in range(len(member_rows[0])):
                base_r = copy.deepcopy(member_rows[0][row_idx])
                views = []
                for vid, m_list in enumerate(member_rows):
                    r = m_list[row_idx]
                    assert r["case_id"] == base_r["case_id"]
                    for b in r["predictions_in_scope"]:
                        views.append({"view_id": vid, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})
                fused = fuse_distinct_views(
                    views, float(ecfg["cluster_iou"]), min_votes=int(ecfg["min_votes"]),
                    prefer_tiles=False, nms_same_iou=float(ecfg["nms_same_iou"]), nms_cross_iou=float(ecfg["nms_cross_iou"])
                )
                base_r["target"] = "ens3_unm_cons2"
                base_r["predictions_in_scope"] = fused
                base_r["duplicate_count"] = count_duplicates(fused)
                base_r["explicit_empty"] = bool(len(fused) == 0)
                f.write(json.dumps(base_r, ensure_ascii=False, allow_nan=False) + "\n")
    print("R42_ENSEMBLE_EXT_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "infer", "ensemble_ext"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "infer":
        do_infer(args.arg)
    else:
        do_ensemble_ext()


if __name__ == "__main__":
    main()
