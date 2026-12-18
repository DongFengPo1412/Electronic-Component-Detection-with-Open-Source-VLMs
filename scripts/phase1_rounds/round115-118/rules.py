"""Prespecified loss and decision rules for wave two."""
from fractions import Fraction
import math

def coefficients(model, batch):
    if len(batch) != 8:
        raise ValueError("One optimizer update requires eight samples")
    weights = [8 if model == "qwen3" or row["targets"] else 1 for row in batch]
    return [weight / sum(weights) for weight in weights]

def f1(row):
    denom = 2 * row["tp"] + row["fp"] + row["fn"]
    return Fraction(2 * row["tp"], denom) if denom else Fraction()

def response_kind(row):
    text = row["raw_text"].strip()
    for suffix in ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"):
        text = text.removesuffix(suffix).strip()
    parsed = row["parsed_items"]
    valid = [p for p in parsed if p["norm_box"][0]<p["norm_box"][2] and p["norm_box"][1]<p["norm_box"][3]]
    if row["truncated_512"]:
        return "truncated"
    if row["eos_hit"] and text == "[]" and not parsed and not row["dropped_invalid"]:
        return "explicit_empty"
    if parsed and not valid:
        return "degenerate"
    if row["eos_hit"] and row["parse_status"] == "ok" and valid and len(valid)==len(parsed) and not row["dropped_invalid"]:
        return "complete_nonempty"
    return "partial_format" if parsed else "no_parse"

def mechanism(model, capacitor, tp, alert, wrong_empty, complete_families, distinct_spatial):
    if model == "qwen3":
        return dict(capacitor_at_least_19=capacitor>=19, tp_at_least_54=tp>=54, no_alert=alert is None)
    result = dict(wrong_empty_limit=wrong_empty<=({"qwen2":18,"deepseek":24}[model]),
                  complete_hit_at_least_two_families=complete_families>=2)
    if model == "deepseek":
        result["two_distinct_images_and_coordinates"] = distinct_spatial
    return result

def first_step_ok(model, first, prior, meta, prior_meta, state, prior_state):
    keys = ("init_sha", "frozen_sha", "module_names", "trainable_params")
    return (all(meta[key]==prior_meta[key] for key in keys)
            and first["images"]==prior["images"]
            and all(math.isclose(first[k],prior[k],rel_tol=1e-7,abs_tol=1e-8) for k in ("loss","grad_norm"))
            and (state["adapter_sha"] != prior_state["adapter_sha"] if model=="qwen3"
                 else state["adapter_sha"] == prior_state["adapter_sha"]))

def remaining_budget(model, prior_budget, process_rows):
    return min(14400,28800-prior_budget[model])-sum(
        row["wall_s"] for row in process_rows if row["model"]==model)
