"""Pre-compile CuTe contract checks.

These are cheap textual guards, not a parser: they catch the mistakes that
compile far from the defect (a CuTe call with no skeleton, an atom built for
another architecture, and a misspelled atom) so the first repair request
already names the real problem.
"""
from __future__ import annotations

import difflib
import re

from . import cute_api
from .execution import _strip_comments

_CUTE_CALLS = (
    "cute::gemm",
    "cute::copy",
    "cute::clear",
    "partition_fragment_",
)
_NAMESPACE = re.compile(r"\busing\s+namespace\s+cute\s*;")
_BARE_CALLS = ("gemm(", "copy(", "clear(")
_SKELETONS = ("make_tiled_mma(", "make_tensor(")
_ATOM = re.compile(r"\bSM\d+_[A-Za-z0-9_]+\b")


def check(code: str, sm: str) -> str | None:
    """Return a concrete repair reason, or None when the code passes."""
    text = _strip_comments(code or "")
    calls = list(_CUTE_CALLS)
    if _NAMESPACE.search(text):
        calls.extend(_BARE_CALLS)
    if any(call in text for call in calls) and not any(
        skeleton in text for skeleton in _SKELETONS
    ):
        return (
            "CuTe call without a TiledMMA/Tensor skeleton: build "
            "make_tiled_mma and make_tensor first."
        )
    if "SM90_" in text and sm not in ("sm_90a", "sm_90"):
        return _arch_issue("sm_90a", sm)
    if "SM100_" in text and sm != "sm_100a":
        return _arch_issue("sm_100a", sm)
    try:
        atoms = cute_api.available_atoms(sm)
    except cute_api.CuteIndexError:
        # Without installed headers there is no ground truth to compare to;
        # the card/probe path reports the missing CUTLASS separately.
        atoms = set()
    if atoms:
        for name in _ATOM.findall(text):
            if name in atoms:
                continue
            close = difflib.get_close_matches(
                name, sorted(atoms), n=1, cutoff=0.6
            )
            hint = (
                f" Did you mean {close[0]}?"
                if close
                else " No close match in the installed CUTLASS."
            )
            return f"Unknown CuTe atom {name} for {sm}.{hint}"
    return None


def _arch_issue(arch: str, sm: str) -> str:
    message = f"This atom targets {arch}; the current target is {sm}."
    replacement = cute_api.first_atom(sm)
    if replacement:
        message += f" Use {replacement}."
    return message
