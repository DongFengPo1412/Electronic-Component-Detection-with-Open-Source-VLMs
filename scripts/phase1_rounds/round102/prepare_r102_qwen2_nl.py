"""Round 102 Step 1: Prepare Qwen2-VL-2B Pure-Train 960 NL Corpus & Freeze Pre-Registered protocol.json.
Converts frozen R87 q3_nl_train_v2_960.json into Qwen2 native grounding tags & schema,
runs strict round-trip verification with parse_qwen2_native_output on all 960 examples,
and verifies R76 S1, R96 Crop7-v7, R91 Crop7-v6 adapters & R78 NL60 eval manifest.
CRITICAL ENV ISOLATION: NEVER add Qwen3 dependency-overlay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R76_SCRIPTS, R78_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import parse_qwen2_native_output  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN, JSON_SCHEMA_EN, QWEN2_SCHEMA_EN  # noqa: E402
from run_qwen2_s1_600_r76 import format_qwen2_native  # noqa: E402

R87_NL_CORPUS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213\corpus\q3_nl_train_v2_960.json")
R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")

R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R96_V7_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\adapters\qwen2_r96_crop7v7")
R96_V7_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\raw\r96_q2_crop7v7_train_meta.json")
R91_V6_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\adapters\qwen2_r91_crop7v6")
R91_V6_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_crop7v6_train_meta.json")

R102_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round102-20261213")
R102_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round102-20261213")


def _verify_q2_adapter(ad_dir: Path, meta_p: Path, tag: str) -> Dict[str, str]:
    m = json.loads(meta_p.read_text(encoding="utf-8"))
    lora_sha = file_sha256(ad_dir / "adapter_model.safetensors")
    merger_sha = file_sha256(ad_dir / "visual_merger_bf16.safetensors")
    assert lora_sha == m["lora_sha256"], f"LoRA SHA mismatch on {tag}"
    assert merger_sha == m["merger_sha256"], f"Merger SHA mismatch on {tag}"
    return {"lora_sha256": lora_sha, "merger_sha256": merger_sha}


def main() -> None:
    for sub in ("scripts", "corpus", "inputs", "adapters", "raw"):
        (R102_CACHE / sub).mkdir(parents=True, exist_ok=True)
    (R102_ARTIFACTS / "preds").mkdir(parents=True, exist_ok=True)

    r76_shas = _verify_q2_adapter(R76_S1_ADAPTER, R76_S1_META, "r76_s1")
    r96_shas = _verify_q2_adapter(R96_V7_ADAPTER, R96_V7_META, "r96_v7")
    r91_shas = _verify_q2_adapter(R91_V6_ADAPTER, R91_V6_META, "r91_v6")

    ev_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False and len(ev_doc["queries"]) == 60
    for q in ev_doc["queries"]:
        assert_not_sealed_board(q["board_id"])
        assert_not_sealed_path(Path(q["image_path"]))
        assert file_sha256(Path(q["image_path"])) == q["image_sha256"]
        assert "qwen2_prompt" in q and q["qwen2_prompt"]

    src_doc = json.loads(R87_NL_CORPUS.read_text(encoding="utf-8"))
    src_rows = src_doc["rows"]
    assert len(src_rows) == 960

    out_rows: List[Dict[str, Any]] = []
    for r in src_rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        ip = Path(r["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == r["image_sha256"]
        assert JSON_SCHEMA_EN in r["prompt"], f"Missing JSON_SCHEMA_EN in row {r['id']}"

        q2_prompt = r["prompt"].replace(JSON_SCHEMA_EN, QWEN2_SCHEMA_EN)
        boxes = json.loads(r["target"])
        q2_target = format_qwen2_native(boxes)

        # Round-trip test
        rt = parse_qwen2_native_output(q2_target, stopped_cleanly=True)
        if len(boxes) == 0:
            assert rt["explicit_empty"] is True and len(rt["items"]) == 0, f"Empty round-trip failed on {r['id']}: {rt}"
        else:
            assert rt["parse_status"] == "ok" and len(rt["items"]) == len(boxes), f"Box count mismatch on {r['id']}: {rt}"
            assert [it["label"] for it in rt["items"]] == [b["label"] for b in boxes], f"Label mismatch on {r['id']}"
            assert [list(map(int, it["norm_box"])) for it in rt["items"]] == [list(map(int, b["bbox_2d"])) for b in boxes], f"Box coord mismatch on {r['id']}"

        out_rows.append({
            **r,
            "id": r["id"].replace("nl87_", "q2nl102_"),
            "prompt": q2_prompt,
            "target": q2_target,
        })

    corpus_out = R102_CACHE / "corpus" / "q2_nl_train_v2_960.json"
    corpus_out.write_text(
        json.dumps(
            {
                "schema_version": "r102_q2_nl_train_v2_960",
                "seed": 102,
                "source_corpus": str(R87_NL_CORPUS),
                "source_sha256": file_sha256(R87_NL_CORPUS),
                "stats": src_doc["stats"],
                "rows": out_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    protocol = {
        "schema_version": "r102_protocol_v1",
        "round": "phase1_round102",
        "status": "PRE_REGISTERED",
        "goal": (
            "Symmetric Qwen2-VL-2B warm-start direct NL60 re-inference (from R76 qwen2_s1_600 on 960 balanced EN/ZH NL pairs) "
            "+ Stage-2 Crop7-v7 & Crop7-v6 (pure and scoped) on R78 NL60 (60 queries / 251 in-scope GT)."
        ),
        "warmstart_from": "R76 qwen2_s1_600",
        "warmstart_shas": r76_shas,
        "s2_v7_shas": r96_shas,
        "s2_v6_shas": r91_shas,
        "corpus_path": str(corpus_out),
        "corpus_sha256": file_sha256(corpus_out),
        "nl60_inputs_path": str(R78_NL_IN),
        "nl60_inputs_sha256": file_sha256(R78_NL_IN),
        "seed": 102,
        "vram_safe_pixels": {"min_pixels": 65536, "max_pixels": 200704},
        "hypotheses": {
            "H1_direct_s1_nl": "Warm-start qwen2_r102_nl_s1_v2 cuts R78 unauthorized leaks (143) by >=50%, raises absent-null true empty from 1/12 to >=9/12, and raises NL60 Micro-F1 well above R78 (0.1479).",
            "H2_direct_2stage_scoped": "Adding frozen R96 Crop7-v7 (and v6+v7 8-view) Stage-2 with query-scope filtering substantially lifts direct true-VLM-reinfer NL60 Micro-F1 toward R98 Path F CPU-filter (0.5553) while holding leaks <= 10.",
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
    }
    (R102_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREP_R102_QWEN2_NL_OK rows={len(out_rows)}")


if __name__ == "__main__":
    main()
