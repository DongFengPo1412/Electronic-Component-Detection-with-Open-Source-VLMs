"""Qwen3-VL-2B-Instruct Round 89 Track A: Run frozen R88 Crop7-v6 (Rot4-TTA, bs=8) across
the 3 unified stress suites (1 isolated GPU subprocess per suite):
  --suite rob90       (2,992 views across 90 mobile-degraded tiles)
  --suite fpic12_bf16 (644 views across 161 BF16 FPIC12 proposals)
  --suite nl60_v2     (884 views across 221 warm-started NL v2 proposals)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R87_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R87_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_r87_gpu_phases import _infer_stage2_views  # noqa: E402

ADAPTER_V6 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\adapters\qwen3_r88_crop7v6")
V6_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\raw\r88_crop7v6_train_meta.json")

R86_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213\inputs\r86_rob90_rot4_inputs_only.json")
R87_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_fpic12_bf16_rot4_inputs_only.json")
R87_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\inputs\r87_nl60_v2_rot4_inputs_only.json")

R89_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213")
RAW_DIR = R89_CACHE / "raw"

SUITE_CFG = {
    "rob90": (R86_ROB_IN, "r89_v6_rob90_rot4_calls.jsonl", "r89_v6_rob90_rot4_meta.json", False),
    "fpic12_bf16": (R87_FPIC_IN, "r89_v6_fpic12_bf16_rot4_calls.jsonl", "r89_v6_fpic12_bf16_rot4_meta.json", True),
    "nl60_v2": (R87_NL_IN, "r89_v6_nl60_v2_rot4_calls.jsonl", "r89_v6_nl60_v2_rot4_meta.json", False),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=tuple(SUITE_CFG.keys()), required=True)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    v6_meta = json.loads(V6_META.read_text(encoding="utf-8"))
    in_json, out_name, meta_name, is_fpic = SUITE_CFG[args.suite]
    _infer_stage2_views(
        tag=f"qwen3_r89_v6_{args.suite}_rot4",
        adapter_dir=ADAPTER_V6,
        expected_lora_sha=v6_meta["lora_sha256"],
        inputs_json=in_json,
        out_jsonl=RAW_DIR / out_name,
        meta_p=RAW_DIR / meta_name,
        pixel_edge=200704,
        init_batch_size=8,
        is_fpic=is_fpic,
    )


if __name__ == "__main__":
    main()
