"""Phase 1 Round 20: Qwen3 Trust-Region Controls (WiSE-FT 0.75, 50/50 Soup, LR=1e-5 Sorted 384)."""
from __future__ import annotations

import argparse
import hashlib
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

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R28_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R19_SCRIPTS, R28_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig  # noqa: E402
from run_stage1_qwen3_r14 import (  # noqa: E402
    QWEN3_DIR,
    base_weight_fingerprint,
    check_dual_vram_gate,
    encode_qwen3_sft_sample,
    sha256_file,
    sha256_state_dict,
)
from run_stage1_qwen3_r19 import infer_suite_r19  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R17_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw")
R19_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\raw")
R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")
R20_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129\phase1_round20_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def compute_adapter_fro(w_file: pathlib.Path) -> float:
    sd = load_file(str(w_file))
    sq = 0.0
    for k in sd:
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            dw = (sd[kb].float() @ sd[k].float()) * 2.0
            sq += float(dw.pow(2).sum().item())
    return round(math.sqrt(sq), 5)


def merged_weight_fingerprint(model: Any) -> Dict[str, str]:
    fp: Dict[str, str] = {}
    for name, p in model.named_parameters():
        if name.endswith(".weight") and ("q_proj" in name or "v_proj" in name):
            t = p.detach().cpu().contiguous()
            assert torch.isfinite(t).all(), f"Non-finite merged weight: {name}"
            fp[name] = hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
    assert len(fp) > 0
    return fp


def do_train(arm: str) -> None:
    assert arm == "r20_mix384_sorted_lr1e5"
    peak_lr, min_lr = 1.0e-5, 1.5e-6
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    proto = json.loads(R20_PROTO.read_text(encoding="utf-8"))
    assert sha256_file(R19_SCHED) == proto["track2_lr1e5"]["schedule_sha256"]
    steps = json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 192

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
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    ))
    model.enable_input_require_grads()
    model.train()

    init_adapter_sha256 = sha256_state_dict(get_peft_model_state_dict(model))
    base_fp_before = base_weight_fingerprint(model)
    trainable = [p for p in model.parameters() if p.requires_grad]

    warmup, total_updates = 10, len(steps)
    opt = bnb.optim.PagedAdamW8bit(trainable, lr=peak_lr, weight_decay=0.0)

    def lr_for_step(u: int) -> float:
        if u <= warmup:
            return peak_lr * (u / float(warmup))
        prog = (u - warmup) / float(max(1, total_updates - warmup))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    saved_ckpts: Dict[str, Any] = {}
    step_logs = []

    for st in steps:
        u = int(st["update_step"])
        lr_now = lr_for_step(u)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        mlosses = []
        for ms in st["micro_steps"]:
            enc = encode_qwen3_sft_sample(processor, ms["tile_png_path"], ms["prompt_text"], ms["target_text"])
            assert enc["merged_visual_tokens"] == 576 and enc["eos_supervised"] is True
            dev = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in enc["model_inputs"].items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**dev, labels=enc["labels"].to("cuda:0"))
            lv = float(out.loss.detach().item())
            assert math.isfinite(lv)
            (out.loss / float(len(st["micro_steps"]))).backward()
            mlosses.append(lv)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (128, 160, 192):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro,
            }
            print(f"[QWEN3_R20] step={u}/192 loss={mean_l} gn={gn:.3f} fro={fro}", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup, "total_updates": total_updates,
        "init_adapter_sha256": init_adapter_sha256, "base_quantized_weights_unchanged": base_unchanged,
        "wall_seconds": wall_s, "peak_cuda_allocated_mib": peak_mib,
        "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"QWEN3_R20_TRAIN_OK wall_s={wall_s} peak_mib={peak_mib}", flush=True)


def load_verified_peft(model: Any, ckpt_dir: str, weights_file: str, expected_sha256: str) -> Any:
    w_file = pathlib.Path(weights_file)
    assert sha256_file(w_file) == expected_sha256
    peft_m = PeftModel.from_pretrained(model, ckpt_dir).eval()
    actual = get_peft_model_state_dict(peft_m)
    wanted = load_file(str(w_file))
    assert actual.keys() == wanted.keys() and all(torch.equal(wanted[k], actual[k].detach().cpu()) for k in wanted)
    return peft_m


def do_infer(target: str) -> None:
    assert target in ("r19_s160_wiseft_075", "soup_r17_r19_50_50", "r20_lr1e5_step160", "r20_lr1e5_step192")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()

    if target == "r19_s160_wiseft_075":
        proto = json.loads(R20_PROTO.read_text(encoding="utf-8"))["track1_weight_space"]["r19_s160_wiseft_075"]
        model = load_verified_peft(model, proto["dir"], proto["weights_file"], proto["weights_sha256"])
    elif target == "soup_r17_r19_50_50":
        r17_ckpt = json.loads((R17_RAW / "stage1_qwen3_r17_armB_native_fmt_lr15e5_train_receipt.json").read_text(encoding="utf-8"))["saved_checkpoints"]["step_128"]
        r19_ckpt = json.loads((R19_RAW / "stage1_qwen3_r19_mix384_sorted_lr15e5_train_receipt.json").read_text(encoding="utf-8"))["saved_checkpoints"]["step_160"]
        base_fp = merged_weight_fingerprint(model)

        model = load_verified_peft(model, r17_ckpt["dir"], r17_ckpt["weights_file"], r17_ckpt["weights_sha256"])
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.mul_(0.5)
        model = model.merge_and_unload()

        model = load_verified_peft(model, r19_ckpt["dir"], r19_ckpt["weights_file"], r19_ckpt["weights_sha256"])
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.mul_(0.5)
        model = model.merge_and_unload().eval()
        merged_fp = merged_weight_fingerprint(model)
        assert merged_fp != base_fp
        (RAW_DIR / "stage1_qwen3_soup_r17_r19_50_50_merge_receipt.json").write_text(
            json.dumps({"target": target, "w_r17": 0.5, "w_r19": 0.5, "base_fp": base_fp, "merged_fp": merged_fp}, indent=2),
            encoding="utf-8",
        )
    else:
        step_num = target.replace("r20_lr1e5_step", "")
        receipt = json.loads((RAW_DIR / "stage1_qwen3_r20_mix384_sorted_lr1e5_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = receipt["saved_checkpoints"][f"step_{step_num}"]
        model = load_verified_peft(model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])

    base_gen = model.generation_config
    e = base_gen.eos_token_id
    eos_set = set(e if isinstance(e, list) else [e])
    gen_cfg = GenerationConfig(max_new_tokens=512, do_sample=False, repetition_penalty=1.0, eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id)

    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    infer_suite_r19(model, processor, fics_cases, target, "fics_dev6", RAW_DIR / f"stage1_qwen3_{target}_fics_dev6.jsonl", eos_set, gen_cfg)
    infer_suite_r19(model, processor, nat6_cases, target, "nat6", RAW_DIR / f"stage1_qwen3_{target}_nat6.jsonl", eos_set, gen_cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "infer"))
    ap.add_argument("arg")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    else:
        do_infer(args.arg)


if __name__ == "__main__":
    main()
