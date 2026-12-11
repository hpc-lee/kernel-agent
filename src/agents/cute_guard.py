"""Pre-compile CuTe contract checks.

These are cheap textual guards, not a parser: they catch the mistakes that
compile far from the defect (a CuTe call with no skeleton, a bare class-
template atom, and an atom from another architecture) so the first repair
request already names the real problem.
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
_ARCH_LABEL = {
    "sm80": "sm_80/86/89",
    "sm90": "sm_90a",
    "sm100": "sm_100a",
    "sm120": "sm_120",
}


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
    try:
        current = {entry["name"]: entry for entry in cute_api.atom_entries(sm)}
        everything = {
            entry["name"]: entry for entry in cute_api.atom_entries()
        }
    except cute_api.CuteIndexError:
        # Without installed headers there is no ground truth to compare to;
        # the card/probe path reports the missing CUTLASS separately.
        current, everything = {}, {}
    for match in _ATOM.finditer(text):
        name = match.group(0)
        entry = current.get(name)
        if entry is not None:
            if entry.get("is_template") and not text[
                match.end() :
            ].lstrip().startswith("<"):
                form, _ = cute_api.atom_form(entry)
                return (
                    f"{name} is a class template: write {form}{{}}"
                )
            continue
        other = everything.get(name)
        if other is not None:
            label = _ARCH_LABEL.get(
                other.get("arch"), other.get("arch", "another architecture")
            )
            same = next(
                (
                    candidate
                    for candidate in current.values()
                    if candidate.get("family") == other.get("family")
                ),
                None,
            )
            if same is not None:
                form, _ = cute_api.atom_form(same)
                return (
                    f"{name} exists in the installed CUTLASS but belongs "
                    f"to {label}; on {sm} use {form}."
                )
            return (
                f"{name} exists in the installed CUTLASS but belongs to "
                f"{label}; this target has no equivalent; keep the "
                "PTX/scalar form."
            )
        close = difflib.get_close_matches(
            name, sorted(current), n=1, cutoff=0.6
        )
        hint = (
            f" Did you mean {close[0]}?"
            if close
            else " No close match in the installed CUTLASS."
        )
        return f"Unknown CuTe atom {name} for {sm}.{hint}"
    return None
