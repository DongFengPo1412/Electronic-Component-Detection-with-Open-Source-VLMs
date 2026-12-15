"""Unit tests for R70 parser fixes + read-only R69 parser addendum audit."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

R70_SCRIPTS = Path(__file__).resolve().parent
if str(R70_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R70_SCRIPTS))

from dslr_lib_r70 import (
    parse_deepseek_json_output,
    parse_qwen2_native_output,
    parse_qwen3_json_output,
    parse_quadrant_r70,
    parse_yes_no_r70,
)

R69_CALLS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213\calls.jsonl")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")


def test_parsers() -> None:
    # Crucial R69 bug fix: ```python\n[]\n``` must parse as explicit_empty, NOT parse_fail
    q2_py_empty = parse_qwen2_native_output("```python\n[]\n```<|im_end|>", stopped_cleanly=True)
    assert q2_py_empty["parse_status"] == "explicit_empty", q2_py_empty
    assert q2_py_empty["explicit_empty"] is True
    assert q2_py_empty["items"] == []

    q3_fence = parse_qwen3_json_output('```json\n[{"bbox_2d":[10,20,30,40],"label":"resistor"}]\n```')
    assert len(q3_fence["items"]) == 1 and q3_fence["parse_status"] == "ok"

    ds_fence = parse_deepseek_json_output('```txt\n[]\n```', stopped_cleanly=True)
    assert ds_fence["parse_status"] == "explicit_empty"

    # L1 Yes/No tests
    assert parse_yes_no_r70("Yes<｜end▁of▁sentence｜>")["answer"] == "yes"
    assert parse_yes_no_r70("No.")["answer"] == "no"
    assert parse_yes_no_r70("Yes, there is a resistor.")["answer"] == "yes"
    assert parse_yes_no_r70("The PCB has copper traces.")["answer"] == "invalid"

    # L2 Quadrant tests
    assert parse_quadrant_r70("top-left<｜end▁of▁sentence｜>")["answer"] == "top-left"
    assert parse_quadrant_r70("The IC is in the lower right quadrant.")["answer"] == "bottom-right"
    assert parse_quadrant_r70("None")["answer"] == "none"
    assert parse_quadrant_r70("both top-left and bottom-right")["answer"] == "invalid"


def audit_r69_read_only() -> None:
    R70_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in R69_CALLS.read_text(encoding="utf-8").splitlines() if ln.strip()]

    old_by_model: dict[str, Counter] = {}
    new_by_model: dict[str, Counter] = {}
    changed_examples: list[dict] = []

    for r in rows:
        mk = r["model_key"]
        old_st = r["parse_status"]
        old_by_model.setdefault(mk, Counter())[old_st] += 1

        eos = bool(r["eos_hit"])
        if mk == "qwen3":
            new_p = parse_qwen3_json_output(r["raw_clean_text"], stopped_cleanly=eos)
        elif mk == "qwen2":
            new_p = parse_qwen2_native_output(r["raw_text"], stopped_cleanly=eos)
        else:
            new_p = parse_deepseek_json_output(r["raw_clean_text"], stopped_cleanly=eos)
        new_st = new_p["parse_status"]
        new_by_model.setdefault(mk, Counter())[new_st] += 1

        if old_st != new_st or len(new_p["items"]) != len(r["parsed_items"]):
            changed_examples.append(
                {
                    "call_id": r["call_id"],
                    "model_key": mk,
                    "old_status": old_st,
                    "new_status": new_st,
                    "old_items": len(r["parsed_items"]),
                    "new_items": len(new_p["items"]),
                    "snippet": (r.get("raw_clean_text") or "")[:120],
                }
            )

    addendum = {
        "schema_version": "r70_r69_parser_addendum_v1",
        "r69_calls_audited": len(rows),
        "r69_files_mutated": False,
        "old_status_by_model": {k: dict(v) for k, v in old_by_model.items()},
        "new_status_by_model": {k: dict(v) for k, v in new_by_model.items()},
        "changed_calls_count": len(changed_examples),
        "changed_examples_sample": changed_examples[:10],
    }
    out_p = R70_ARTIFACTS / "r69_parser_addendum.json"
    out_p.write_text(json.dumps(addendum, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"R70_LIB_TESTS_OK changed_calls={len(changed_examples)} "
        f"qwen2_old={dict(old_by_model.get('qwen2', {}))} "
        f"qwen2_new={dict(new_by_model.get('qwen2', {}))}"
    )


if __name__ == "__main__":
    test_parsers()
    audit_r69_read_only()
