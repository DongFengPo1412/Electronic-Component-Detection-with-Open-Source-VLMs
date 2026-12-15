"""Round 90 Pre-Registration & Input Verification (`prepare_r90_protocol.py`).
Verifies SHA-256 hashes and zero sealed-board leakage across all inputs required for
3-seed Qwen3 Crop7-v6 reproducibility (s202, s303 matched to s101 from R88) and
12/16-view ensembles + Master Ledger audit remediation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
for p in (R68_SCRIPTS, R80_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402

R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R84_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213")
R87_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213")
R87_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213")
R88_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213")
R88_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213")
R89_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213")

R90_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round90-20261213")
R90_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    R90_CACHE.mkdir(parents=True, exist_ok=True)
    (R90_CACHE / "adapters").mkdir(parents=True, exist_ok=True)
    (R90_CACHE / "raw").mkdir(parents=True, exist_ok=True)
    R90_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Verify matched R80 Stage-2 LoRA warm-start checkpoints (s202, s303)
    warmstart_checks: Dict[str, Any] = {}
    for seed_tag, prefix in (("s202", "164ae18ad775"), ("s303", "08d91cb11436")):
        meta_p = R80_CACHE / "raw" / f"r80_crop7v4_{seed_tag}_train_meta.json"
        ad_p = R80_CACHE / "adapters" / f"qwen3_crop7_v4_{seed_tag}" / "adapter_model.safetensors"
        assert meta_p.is_file() and ad_p.is_file(), f"Missing R80 adapter/meta for {seed_tag}"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        actual_sha = sha256_file(ad_p)
        assert actual_sha == meta["lora_sha256"], f"SHA mismatch on {seed_tag}"
        assert actual_sha.startswith(prefix), f"Unexpected SHA prefix for {seed_tag}: {actual_sha}"
        warmstart_checks[seed_tag] = {"adapter_path": str(ad_p.parent), "sha256": actual_sha}

    # 2. Verify frozen pure-train Crop7-v6 corpus (1440 crops) & sealed-board leakage
    corpus_p = R88_CACHE / "corpus" / "crop7_v6_hardmine_1440.json"
    corpus_doc = json.loads(corpus_p.read_text(encoding="utf-8"))
    crops = corpus_doc["crops"]
    assert len(crops) == 1440, f"Expected 1440 crops, got {len(crops)}"
    for ex in crops:
        assert_not_sealed_board(ex["board_id"])
        assert ex["board_id"] not in FORBIDDEN_IN_TRAIN, f"Leakage in train corpus: {ex['board_id']}"
        assert_not_sealed_path(Path(ex["image_path"]))

    # 3. Verify frozen GT-free inference inputs (2428 views over 607 proposals)
    inputs_p = R84_CACHE / "inputs" / "r84_607_v4_rot4_inputs_only.json"
    inputs_doc = json.loads(inputs_p.read_text(encoding="utf-8"))
    assert inputs_doc.get("gt_included") is False
    views = inputs_doc["views"]
    assert len(views) == 2428, f"Expected 2428 views, got {len(views)}"
    for v in views:
        assert_not_sealed_board(v["board_id"])
        assert_not_sealed_path(Path(v["image_path"]))

    # 4. Verify frozen baseline call logs & artifacts for paired / ensemble scoring
    required_refs = {
        "r88_s101_v6_calls": R88_CACHE / "raw" / "r88_v6_rot4_calls.jsonl",
        "r84_v4_calls": R84_CACHE / "raw" / "r84_v4_rot4_calls.jsonl",
        "r84_v5_calls": R84_CACHE / "raw" / "r84_v5_rot4_calls.jsonl",
        "r87_v4_s202_calls": R87_CACHE / "raw" / "r87_v4_s202_rot4_calls.jsonl",
        "r87_v4_s303_calls": R87_CACHE / "raw" / "r87_v4_s303_rot4_calls.jsonl",
        "r87_sat_report": R87_ARTIFACTS / "saturation_audit_r87.json",
        "r88_score_report": R88_ARTIFACTS / "phase1_round88_score_report.json",
        "r89_score_report": R89_ARTIFACTS / "phase1_round89_score_report.json",
        "r89_master_json": R89_ARTIFACTS / "master_tables_r68_r89.json",
    }
    ref_hashes = {}
    for k, rp in required_refs.items():
        assert rp.is_file(), f"Missing ref {k}: {rp}"
        ref_hashes[k] = {"path": str(rp), "sha256": sha256_file(rp)}

    protocol = {
        "schema_version": "r90_protocol_v1",
        "round": "phase1_round90",
        "status": "PRE_REGISTERED",
        "goal": (
            "Establish 3-seed reproducibility (s101/s202/s303) for Qwen3-VL-2B real Stage-1 hard-mined Crop7-v6, "
            "evaluate 12-view (3-seed v6) and 16-view (+v5) ensembles with 10k paired family bootstrap vs R87 v4 & R88 s101, "
            "and remediate Table K/C/M in the Phase 1 Master Evidence Ledger."
        ),
        "model": {
            "id": "Qwen/Qwen3-VL-2B-Instruct",
            "vision_dtype": "bf16_unquantized",
            "llm_quant": "nf4_train_4bit__bf16_infer",
            "pixel_edge": 200704,
            "generation": {"do_sample": False, "use_model_defaults": False, "max_new_tokens": 8},
        },
        "training_recipe_matched_to_r88": {
            "corpus_path": str(corpus_p),
            "corpus_sha256": sha256_file(corpus_p),
            "corpus_size": len(crops),
            "grad_accum": 12,
            "updates": 120,
            "lr_cosine": "6e-5 -> 1e-5",
            "warmup_ratio": 0.1,
            "seeds": {"s101": "done_in_R88", "s202": 202, "s303": 303},
            "warmstart_checkpoints": warmstart_checks,
        },
        "eval_inputs": {
            "inputs_path": str(inputs_p),
            "inputs_sha256": sha256_file(inputs_p),
            "view_count": len(views),
            "proposal_count": 607,
            "gt_included": False,
        },
        "hypotheses": {
            "H1_3seed_reproducibility": (
                "3/3 seeds (s101, s202, s303) of Crop7-v6 Rot4 beat their matched R80/R87 Crop7-v4 seed by > +0.015 Micro-F1 "
                "on DSLR_DEV_6FAM (583 GT), reduce pure_background_lt01 FP by >= 40%, and achieve ECE < 0.08."
            ),
            "H2_ensemble_vs_r87": (
                "12-view 3-seed Crop7-v6 Rot4 ensemble beats R87 12-view 3-seed Crop7-v4 ensemble (0.7539) "
                "across >= 5/6 physical families; also measure whether 12/16-view ensembling adds lift or saturates over s101 (0.7982)."
            ),
        },
        "stop_or_replan_conditions": [
            "Either s202 or s303 training loss_end > 0.30, NaN, or merger_nonzero_steps == 0",
            "Any v6 seed falls below its matched v4 seed baseline on DSLR_DEV_6FAM",
            "Dual independent scorer mismatch (dual_match_exact != True)",
            "Sealed/reserve board string detected in any output or git sync failure",
        ],
        "budget": {"max_gpu_subprocesses": 4, "batch_size_infer": 8},
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "ref_hashes": ref_hashes,
    }
    (R90_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R90_OK corpus_sha={protocol['training_recipe_matched_to_r88']['corpus_sha256'][:12]} inputs_sha={protocol['eval_inputs']['inputs_sha256'][:12]}")


if __name__ == "__main__":
    main()
