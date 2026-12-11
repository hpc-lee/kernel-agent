"""Pre-compile CuTe contract checks.

These are cheap textual guards, not a parser: they catch the two mistakes that
compile far from the defect (a CuTe call with no skeleton, and an atom built
for another architecture) so the first repair request already names the real
problem.
"""
from __future__ import annotations

from . import cute_api

_CUTE_CALLS = ("cute::gemm", "cute::copy", "cute::clear", "partition_fragment_")
_SKELETONS = ("make_tiled_mma(", "make_tensor(")


def check(code: str, sm: str) -> str | None:
    """Return a concrete repair reason, or None when the code passes."""
    text = code or ""
    if any(call in text for call in _CUTE_CALLS) and not any(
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
    return None


def _arch_issue(arch: str, sm: str) -> str:
    message = f"This atom targets {arch}; the current target is {sm}."
    replacement = cute_api.first_atom(sm)
    if replacement:
        message += f" Use {replacement}."
    return message
