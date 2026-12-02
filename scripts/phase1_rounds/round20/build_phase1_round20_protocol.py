"""Phase 1 Round 20 CPU Data Preparation: Trust-Region WiSE-FT Adapter & Frozen Protocol."""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import sys
from typing import Dict

from safetensors.torch import load_file, save_file

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R19_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129\phase1_round19_frozen_protocol.json")
R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")
R17_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\raw\stage1_qwen3_r17_armB_native_fmt_lr15e5_train_receipt.json")
R19_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\raw\stage1_qwen3_r19_mix384_sorted_lr15e5_train_receipt.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129")


def delta_w_fro(sd: Dict[str, object]) -> float:
    sq = 0.0
    for k in sd:
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            dw = (sd[kb].float() @ sd[k].float()) * 2.0  # alpha / r = 32 / 16 = 2.0
            sq += float(dw.pow(2).sum().item())
    return math.sqrt(sq)


def soup_delta_w_fro(sd1: Dict[str, object], sd2: Dict[str, object], w1: float = 0.5, w2: float = 0.5) -> float:
    sq = 0.0
    for k in sd1:
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            dw1 = (sd1[kb].float() @ sd1[k].float()) * (2.0 * w1)
            dw2 = (sd2[kb].float() @ sd2[k].float()) * (2.0 * w2)
            sq += float((dw1 + dw2).pow(2).sum().item())
    return math.sqrt(sq)


def main() -> None:
    r19_p = json.loads(R19_PROTO.read_text(encoding="utf-8"))
    assert sha256_file(R19_SCHED) == r19_p["schedule"]["sha256"]

    r17_rec = json.loads(R17_RECEIPT.read_text(encoding="utf-8"))
    r17_ckpt = r17_rec["saved_checkpoints"]["step_128"]
    r17_w = pathlib.Path(r17_ckpt["weights_file"])
    assert sha256_file(r17_w) == r17_ckpt["weights_sha256"]

    r19_rec = json.loads(R19_RECEIPT.read_text(encoding="utf-8"))
    r19_ckpt = r19_rec["saved_checkpoints"]["step_160"]
    r19_w = pathlib.Path(r19_ckpt["weights_file"])
    assert sha256_file(r19_w) == r19_ckpt["weights_sha256"]

    sd_r17 = load_file(str(r17_w))
    sd_r19 = load_file(str(r19_w))
    fro_r17 = round(delta_w_fro(sd_r17), 5)
    fro_r19 = round(delta_w_fro(sd_r19), 5)
    fro_soup = round(soup_delta_w_fro(sd_r17, sd_r19, 0.5, 0.5), 5)

    wiseft_dir = CACHE_DIR / "adapters" / "qwen3_r20_wiseft_075_from_r19s160"
    wiseft_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = pathlib.Path(r19_ckpt["dir"]) / "adapter_config.json"
    dst_cfg = wiseft_dir / "adapter_config.json"
    shutil.copy2(src_cfg, dst_cfg)

    sd_wiseft = {}
    for k, v in sd_r19.items():
        if "lora_B" in k:
            sd_wiseft[k] = (v.float() * 0.75).to(v.dtype).contiguous()
        else:
            sd_wiseft[k] = v.clone().contiguous()
    wiseft_w = wiseft_dir / "adapter_model.safetensors"
    save_file(sd_wiseft, str(wiseft_w))

    fro_wiseft = round(delta_w_fro(load_file(str(wiseft_w))), 5)
    assert abs(fro_wiseft - 0.75 * fro_r19) < 1e-3, f"WiSE-FT norm mismatch: {fro_wiseft} vs {0.75 * fro_r19}"

    proto = {
        "schema_version": "phase1_round20_frozen_protocol_v1",
        "track1_weight_space": {
            "r17_armB_step128": {"weights_file": str(r17_w), "weights_sha256": r17_ckpt["weights_sha256"], "deltaW_fro": fro_r17},
            "r19_step160": {"weights_file": str(r19_w), "weights_sha256": r19_ckpt["weights_sha256"], "deltaW_fro": fro_r19},
            "r19_s160_wiseft_075": {
                "dir": str(wiseft_dir),
                "weights_file": str(wiseft_w),
                "weights_sha256": sha256_file(wiseft_w),
                "config_sha256": sha256_file(dst_cfg),
                "scale": 0.75,
                "deltaW_fro": fro_wiseft,
            },
            "soup_r17_r19_50_50": {"w_r17": 0.5, "w_r19": 0.5, "theoretical_deltaW_fro": fro_soup},
        },
        "track2_lr1e5": {
            "schedule_path": str(R19_SCHED),
            "schedule_sha256": r19_p["schedule"]["sha256"],
            "peak_lr": 1.0e-5,
            "min_lr": 1.5e-6,
            "warmup": 10,
            "total_updates": 192,
            "seed": 20261122,
        },
    }
    write_json(ART_DIR / "phase1_round20_frozen_protocol.json", proto)
    print(f"R20_PROTOCOL_OK fro_r17={fro_r17} fro_r19={fro_r19} fro_wiseft075={fro_wiseft} fro_soup5050={fro_soup}")


if __name__ == "__main__":
    main()
