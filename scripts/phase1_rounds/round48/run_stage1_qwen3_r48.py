"""Phase 1 Round 48: Multimodal Vision + DeepStack-Merger + LLM LoRA Adaptation."""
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
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R39_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\scripts"
R40_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round40-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R39_SCRIPTS, R40_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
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
from run_stage1_qwen3_r37 import _make_row, fuse_distinct_views  # noqa: E402
from run_stage1_qwen3_r39 import dedup_same_label  # noqa: E402
from run_stage1_qwen3_r40 import _valid_box_wh, run_vlm_pass_any_res  # noqa: E402

R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R48_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round48-20261129\phase1_round48_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round48-20261129")
RAW_DIR = CACHE_DIR / "raw"
ADAPTERS_DIR = CACHE_DIR / "adapters"


def _split_adapter_fro(w_p: pathlib.Path, scale: float = 2.0) -> Tuple[float, float]:
    sd = safetensors_load_file(str(w_p))
    vis_sq = llm_sq = 0.0
    for k, t_a in sd.items():
        if not k.endswith(".lora_A.weight"):
            continue
        k_b = k[:-len(".lora_A.weight")] + ".lora_B.weight"
        dw = (sd[k_b].float() @ t_a.float()) * scale
        sq = float((dw * dw).sum().item())
        if "visual" in k:
            vis_sq += sq
        else:
            llm_sq += sq
    return round(math.sqrt(vis_sq), 5), round(math.sqrt(llm_sq), 5)


def do_train(arm: str) -> None:
    proto_full = json.loads(R48_PROTO.read_text(encoding="utf-8"))
    assert arm in proto_full["arms"], f"Unknown arm: {arm}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    sched_info = proto_full["schedule"]
    sched_p = pathlib.Path(sched_info["path"])
    assert sha256_file(sched_p) == sched_info["sha256"]
    steps = json.loads(sched_p.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128

    arm_cfg = proto_full["arms"][arm]
    seed = int(arm_cfg["seed"])
    exp_vis_mod = int(arm_cfg["expected_vis_modules"])
    empty_loss_weight = float(arm_cfg["empty_loss_weight"])
    peak_lr = float(arm_cfg["peak_lr"])
    min_lr = float(arm_cfg["min_lr"])
    warmup = int(arm_cfg["warmup"])
    drop, wd = 0.05, 0.0

    check_dual_vram_gate()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, attn_implementation="sdpa", quantization_config=bnb_cfg, device_map={"": "cuda:0"}
    )
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=drop, bias="none", task_type="CAUSAL_LM",
        target_modules=arm_cfg["target_modules"],
    ))
    model.enable_input_require_grads()

    # Ensure visual gradient checkpointing receives requires_grad=True on patch_embed output
    def _vis_req_grad(m, inp, out):
        if m.training and isinstance(out, torch.Tensor) and not out.requires_grad:
            return out.requires_grad_(True)
        return out

    model.base_model.model.model.visual.patch_embed.register_forward_hook(_vis_req_grad)
    model.train()

    vis_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert len(vis_lora_params) == 2 * exp_vis_mod, f"Expected {2*exp_vis_mod} visual LoRA params, got {len(vis_lora_params)}"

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
    empty_weighted_count = pos_weighted_count = 0
    vis_nonzero_grads_step1 = 0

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
                raw_loss = F.cross_entropy(sel_logits, sel_labels, reduction="mean")
                del sel_logits, sel_labels, shift_labels, valid

            lv = float(raw_loss.detach().item())
            assert math.isfinite(lv)
            loss = (raw_loss * sample_w) / n_ms
            del raw_loss
            loss.backward()
            mlosses.append(lv)
            del loss, dev, labels, enc
            torch.cuda.empty_cache()

        if u == 1:
            vis_nonzero_grads_step1 = sum(
                1 for _, p in vis_lora_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
            )
            assert vis_nonzero_grads_step1 >= exp_vis_mod, f"Visual grads too low on step 1: {vis_nonzero_grads_step1} < {exp_vis_mod}"

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn) and gn > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        mean_l = round(sum(mlosses) / len(mlosses), 5)
        step_logs.append({"update_step": u, "lr": round(lr_now, 8), "mean_loss": mean_l, "grad_norm": round(gn, 4)})
        if u in (32, 64):
            print(f"[QWEN3_R48_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f}", flush=True)
        if u in (96, 128):
            ckpt_dir = ADAPTERS_DIR / f"qwen3_r48_{arm}_step{u}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            w_p = ckpt_dir / "adapter_model.safetensors"
            fro = compute_adapter_fro(w_p)
            vis_fro, llm_fro = _split_adapter_fro(w_p, scale=2.0)
            assert vis_fro > 0.0, f"visual_deltaW_fro must be > 0, got {vis_fro}"
            saved_ckpts[f"step_{u}"] = {
                "step": u, "dir": str(ckpt_dir), "weights_file": str(w_p),
                "weights_sha256": sha256_file(w_p), "config_sha256": sha256_file(ckpt_dir / "adapter_config.json"),
                "deltaW_fro": fro, "visual_deltaW_fro": vis_fro, "llm_deltaW_fro": llm_fro,
            }
            print(f"[QWEN3_R48_{arm.upper()}] step={u}/128 loss={mean_l} gn={gn:.3f} fro={fro} vis_fro={vis_fro} llm_fro={llm_fro}", flush=True)

    assert empty_weighted_count == 64 and pos_weighted_count == 192
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    base_unchanged = (base_fp_before == base_weight_fingerprint(model)) and len(base_fp_before) > 0
    assert base_unchanged

    receipt = {
        "arm": arm, "seed": seed, "merged_visual_tokens": 576, "empty_loss_weight": empty_loss_weight,
        "expected_vis_modules": exp_vis_mod, "vis_lora_param_tensors": len(vis_lora_params),
        "vis_nonzero_grads_step1": vis_nonzero_grads_step1,
        "empty_weighted_count": empty_weighted_count, "pos_weighted_count": pos_weighted_count,
        "lora_dropout": drop, "weight_decay": wd, "peak_lr": peak_lr, "min_lr": min_lr, "warmup": warmup,
        "total_updates": total_updates, "init_adapter_sha256": init_adapter_sha256,
        "base_quantized_weights_unchanged": base_unchanged, "wall_seconds": wall_s,
        "peak_cuda_allocated_mib": peak_mib, "saved_checkpoints": saved_ckpts, "step_logs": step_logs,
    }
    (RAW_DIR / f"stage1_qwen3_r48_{arm}_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    ck128 = saved_ckpts["step_128"]
    print(f"QWEN3_R48_TRAIN_{arm.upper()}_OK wall_s={wall_s} peak_mib={peak_mib} fro128={ck128['deltaW_fro']} vis_fro128={ck128['visual_deltaW_fro']}", flush=True)


def _run_suite(
    model: Any,
    processor: Any,
    cases: List[Dict[str, Any]],
    k: str,
    sname: str,
    eos_set: set,
    gen_six: GenerationConfig,
    gen_single: GenerationConfig,
    fparams: Dict[str, Any],
) -> None:
    dedup_iou = float(fparams["six_dedup_iou"])
    cons_iou = float(fparams["single_class_cons_iou"])
    min_votes = int(fparams["single_class_min_votes"])
    nms_same = float(fparams["nms_same_iou"])
    nms_cross = float(fparams["nms_cross_iou"])

    ng_f = (RAW_DIR / f"stage1_qwen3_r48_{k}_tok768_ng24_{sname}.jsonl").open("w", encoding="utf-8")
    fc_f = (RAW_DIR / f"stage1_qwen3_r48_{k}_tok768_fc85_{sname}.jsonl").open("w", encoding="utf-8")

    try:
        for c in cases:
            img_p = pathlib.Path(c["image_path"])
            assert sha256_file(img_p) == c["image_sha256"]
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
            w_img, h_img = float(rgb.width), float(rgb.height)

            is_six = (c["task"] == "six_class")
            gcfg = gen_six if is_six else gen_single
            max_tok = int(gcfg.max_new_tokens)

            g0_boxes, g0_raw, g0_toks, g0_eos, g0_trunc, g0_vis, g0_wall, g0_pstat, g0_degen = run_vlm_pass_any_res(
                model, processor, rgb, c["prompt"], eos_set, gcfg, require_576=True
            )
            g0_in = [b for b in g0_boxes if is_six or b["label"] == c["task"]]
            unauth0 = [] if is_six else [b for b in g0_boxes if b["label"] != c["task"]]

            ng_row = _make_row(f"{k}_tok768_ng24", sname, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, g0_in, unauth0, g0_toks, g0_trunc, g0_wall)
            ng_f.write(json.dumps(ng_row, ensure_ascii=False, allow_nan=False) + "\n")
            ng_f.flush()

            if is_six:
                fast_final = dedup_same_label(g0_in, dedup_iou)
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            elif len(g0_in) == 0:
                fast_final = []
                fast_toks, fast_trunc, fast_wall, unauth_fast = g0_toks, g0_trunc, g0_wall, unauth0
            else:
                g1_boxes, _, g1_toks, _, g1_trunc, _, g1_wall, _, _ = run_vlm_pass_any_res(
                    model, processor, rgb.rotate(180), c["prompt"], eos_set, gcfg, require_576=True
                )
                g1_in = [b for b in g1_boxes if b["label"] == c["task"]]
                unauth_fast = unauth0 + [b for b in g1_boxes if b["label"] != c["task"]]
                views = [
                    {"view_id": 0, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]}
                    for b in g0_in if _valid_box_wh([float(v) for v in b["bbox_xyxy"]], w_img, h_img)
                ]
                for b in g1_in:
                    x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
                    bb = [max(0.0, min(w_img, w_img - x2)), max(0.0, min(h_img, h_img - y2)),
                          max(0.0, min(w_img, w_img - x1)), max(0.0, min(h_img, h_img - y1))]
                    if _valid_box_wh(bb, w_img, h_img):
                        views.append({"view_id": 1, "is_tile": 0, "label": b["label"], "bbox_xyxy": bb})
                fast_final = fuse_distinct_views(views, cons_iou, min_votes=min_votes, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                fast_toks, fast_trunc, fast_wall = g0_toks + g1_toks, g0_trunc or g1_trunc, g0_wall + g1_wall

            fc_row = _make_row(f"{k}_tok768_fc85", sname, c, max_tok, g0_vis, g0_raw, g0_eos, g0_pstat, g0_degen, fast_final, unauth_fast, fast_toks, fast_trunc, fast_wall)
            fc_f.write(json.dumps(fc_row, ensure_ascii=False, allow_nan=False) + "\n")
            fc_f.flush()
            print(f"QWEN3_R48_{k}_{sname} {c['case_id']} ng={len(g0_in)} fc85={len(fast_final)} {fast_wall:.1f}s", flush=True)
    finally:
        ng_f.close()
        fc_f.close()


def do_infer(targets_csv: str) -> None:
    proto = json.loads(R48_PROTO.read_text(encoding="utf-8"))
    fparams = proto["fastcons85_tok768_params"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_dual_vram_gate()

    arm_map = {"r48A": "armA_r48_llm_merger_ew15", "r48B": "armB_r48_llm_vis_all_ew15"}
    keys = [t.strip() for t in targets_csv.split(",") if t.strip()]
    for k in keys:
        assert k in arm_map, f"Unknown target: {k}"

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    fics_cases = json.loads((R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]
    nat6_cases = json.loads((R13_CACHE / "qwen3_r13_nat6_inputs_only.json").read_text(encoding="utf-8"))["cases_768"]

    for k in keys:
        rec = json.loads((RAW_DIR / f"stage1_qwen3_r48_{arm_map[k]}_train_receipt.json").read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
        assert isinstance(model, PeftModel), "NEVER call merge_and_unload() in bfloat16!"
        model.eval()
        torch.cuda.empty_cache()

        base_gen = model.generation_config
        e = base_gen.eos_token_id
        eos_set = set(e if isinstance(e, list) else [e])
        gen_six = GenerationConfig(
            max_new_tokens=int(fparams["six_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        gen_single = GenerationConfig(
            max_new_tokens=int(fparams["single_max_new_tokens"]), do_sample=False, repetition_penalty=1.0,
            no_repeat_ngram_size=int(fparams["no_repeat_ngram_size"]),
            eos_token_id=e, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )

        _run_suite(model, processor, fics_cases, k, "fics_dev6", eos_set, gen_six, gen_single, fparams)
        _run_suite(model, processor, nat6_cases, k, "nat6", eos_set, gen_six, gen_single, fparams)

        del model, base_model
        torch.cuda.empty_cache()
        print(f"QWEN3_R48_INFER_{k}_OK", flush=True)


def _load_rows(p: pathlib.Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def do_ensemble() -> None:
    proto = json.loads(R48_PROTO.read_text(encoding="utf-8"))
    ep = proto["ensemble_params"]
    cl_iou = float(ep["cluster_iou"])
    nms_same = float(ep["nms_same_iou"])
    nms_cross = float(ep["nms_cross_iou"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for sname in ("fics_dev6", "nat6"):
        sources: Dict[str, List[Dict[str, Any]]] = {}
        for k in ("r22", "r27", "r43A"):
            info = proto["r43_inputs"][f"{k}_{sname}"]
            p = pathlib.Path(info["path"])
            assert sha256_file(p) == info["sha256"]
            sources[k] = _load_rows(p)
        for k in ("r48A", "r48B"):
            sources[k] = _load_rows(RAW_DIR / f"stage1_qwen3_r48_{k}_tok768_fc85_{sname}.jsonl")

        for ename, ecfg in proto["ensembles"].items():
            out_p = RAW_DIR / f"stage1_qwen3_r48_{ename}_{sname}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for idx in range(len(sources["r22"])):
                    base_r = copy.deepcopy(sources["r22"][idx])
                    is_six = (base_r["task"] == "six_class")
                    mv = int(ecfg["min_votes"]) if is_six else int(ecfg["single_min_votes"])

                    views = []
                    for vid, mk in enumerate(ecfg["members"]):
                        r = sources[mk][idx]
                        assert r["case_id"] == base_r["case_id"]
                        for b in r["predictions_in_scope"]:
                            views.append({"view_id": vid, "is_tile": 0, "label": b["label"], "bbox_xyxy": [float(v) for v in b["bbox_xyxy"]]})

                    fused = fuse_distinct_views(views, cl_iou, min_votes=mv, prefer_tiles=False, nms_same_iou=nms_same, nms_cross_iou=nms_cross)
                    base_r["target"] = ename
                    base_r["predictions_in_scope"] = fused
                    base_r["duplicate_count"] = count_duplicates(fused)
                    base_r["explicit_empty"] = bool(len(fused) == 0)
                    f.write(json.dumps(base_r, ensure_ascii=False, allow_nan=False) + "\n")

    print("R48_ENSEMBLE_ALL_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "infer", "ensemble"))
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.cmd == "train":
        do_train(args.arg)
    elif args.cmd == "infer":
        do_infer(args.arg)
    else:
        do_ensemble()


if __name__ == "__main__":
    main()
