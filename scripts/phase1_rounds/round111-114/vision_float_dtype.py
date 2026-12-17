from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

__all__ = ["guard_float_input_dtype"]


def _is_integer_dtype(dtype: torch.dtype) -> bool:
    return not dtype.is_floating_point and not dtype.is_complex and dtype is not torch.bool


def _resolve_float_patch_dtype(visual: Any) -> torch.dtype:
    patch_embed = getattr(visual, "patch_embed", None)
    proj = getattr(patch_embed, "proj", None) if patch_embed is not None else None
    weight = getattr(proj, "weight", None) if proj is not None else None
    if not isinstance(weight, torch.Tensor):
        raise ValueError(
            "Cannot guard integer visual.get_dtype(): missing tensor weight at visual.patch_embed.proj.weight."
        )
    patch_dtype = weight.dtype
    if not isinstance(patch_dtype, torch.dtype) or not patch_dtype.is_floating_point:
        raise ValueError(
            f"Expected floating visual.patch_embed.proj.weight.dtype, got {patch_dtype!r}."
        )
    return patch_dtype


@contextmanager
def guard_float_input_dtype(visual: Any) -> Iterator[dict[str, Any]]:
    """Temporarily override an integer instance get_dtype() with the float patch Conv weight dtype."""
    get_dtype = getattr(visual, "get_dtype", None)
    if not callable(get_dtype):
        raise TypeError("visual must define a callable get_dtype() method.")

    old_dtype = get_dtype()
    if not isinstance(old_dtype, torch.dtype):
        raise TypeError(f"visual.get_dtype() must return torch.dtype, got {type(old_dtype).__name__}.")

    if old_dtype.is_floating_point:
        yield {
            "old_dtype": str(old_dtype),
            "new_dtype": str(old_dtype),
            "patched": False,
        }
        return

    if not _is_integer_dtype(old_dtype):
        raise ValueError(f"Unsupported non-floating visual.get_dtype(): {old_dtype!r}.")

    patch_dtype = _resolve_float_patch_dtype(visual)
    instance_dict = getattr(visual, "__dict__", None)
    if not isinstance(instance_dict, dict):
        raise TypeError("visual must expose a writable instance __dict__ to override get_dtype safely.")

    had_instance_override = "get_dtype" in instance_dict
    previous_override = instance_dict.get("get_dtype")

    def _patched_get_dtype() -> torch.dtype:
        return patch_dtype

    instance_dict["get_dtype"] = _patched_get_dtype
    try:
        if visual.get_dtype() is not patch_dtype:
            raise RuntimeError("Instance get_dtype override was shadowed by a descriptor on visual.")
        yield {
            "old_dtype": str(old_dtype),
            "new_dtype": str(patch_dtype),
            "patched": True,
        }
    finally:
        if had_instance_override:
            instance_dict["get_dtype"] = previous_override
        else:
            instance_dict.pop("get_dtype", None)
