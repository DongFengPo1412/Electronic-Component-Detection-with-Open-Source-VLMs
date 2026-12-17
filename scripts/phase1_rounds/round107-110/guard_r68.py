"""Round 68 Guardrails: Sealed-Holdout Ban & Read-Only Main Repository Protection."""
from __future__ import annotations

import pathlib
import re
from typing import Iterable

FORBIDDEN_SEALED_BOARDS = frozenset({
    "s12",
    "s24",
    "s10",
    "s16",
    "s19",
    "s31",
    "pcb_48f_cc_26",
    "pcb_64f_cc_32",
    "pcb_21f_cc_12",
})

_FORBIDDEN_STEM_TOKENS = (
    "pcb_48f_cc_26",
    "pcb_64f_cc_32",
    "pcb_21f_cc_12",
    "pcb_48b_cc_26",
    "pcb_64b_cc_32",
    "pcb_21b_cc_12",
)
_SEALED_FICS_RE = re.compile(r"(?:^|[\\/_\-\.])(s12|s24|s10|s16|s19|s31)(?:$|[\\/_\-\.])", re.IGNORECASE)
_SEALED_FPIC_RE = re.compile(r"(?:^|[\\/_\-\.])(pcb_(?:48|64|21)[fb]_cc_(?:26|32|12))(?:$|[\\/_\-\.])", re.IGNORECASE)


def is_sealed_identifier(text: str) -> bool:
    s = str(text).strip().lower()
    if s in FORBIDDEN_SEALED_BOARDS:
        return True
    for tok in _FORBIDDEN_STEM_TOKENS:
        if tok in s:
            return True
    if _SEALED_FICS_RE.search(s) or _SEALED_FPIC_RE.search(s):
        return True
    return False


def assert_not_sealed_board(board_id: str) -> None:
    if is_sealed_identifier(board_id):
        raise PermissionError(f"SEALED HOLDOUT BAN: Attempted data access on forbidden board '{board_id}'")


def assert_not_sealed_path(path: pathlib.Path | str) -> None:
    p_str = str(path)
    p = pathlib.Path(p_str).resolve()
    for part in (p.name, p.stem, p_str, str(p)):
        if _SEALED_FICS_RE.search(part.lower()) or _SEALED_FPIC_RE.search(part.lower()):
            raise PermissionError(f"SEALED HOLDOUT BAN: Attempted file open on forbidden sealed path '{p_str}'")


def safe_read_text(path: pathlib.Path | str, encoding: str = "utf-8") -> str:
    assert_not_sealed_path(path)
    return pathlib.Path(path).read_text(encoding=encoding)


def assert_no_sealed_access_in_list(board_ids: Iterable[str]) -> None:
    for bid in board_ids:
        assert_not_sealed_board(bid)
