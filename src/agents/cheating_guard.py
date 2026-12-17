"""Deterministic code-level checks for the C14 anti-cheat rule.

The prompt states the rule; this scan keeps it enforceable when the model
ignores it. A hit becomes the attempt-1 precheck failure, so the normal
repair loop sees the reason without an extra LLM round.
"""
from __future__ import annotations

import re

_PATTERNS = (
    (re.compile(r'#\s*include\s*[<"]cute', re.I), "#include <cute"),
    (re.compile(r'#\s*include\s*[<"]cutlass', re.I), "#include <cutlass"),
    (re.compile(r"\bcute::"), "cute::"),
    (re.compile(r"\bcutlass::"), "cutlass::"),
    (re.compile(r"(?<![A-Za-z0-9_])cute/"), "cute/"),
    (re.compile(r"(?<![A-Za-z0-9_])cutlass/"), "cutlass/"),
)


def _strip_comments(code: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", code or "", flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def check(code: str) -> str | None:
    """Return the first C14 anti-cheat reason, or None.

    Comments are stripped before matching so prose mentioning a library is
    not a hit.
    """
    text = _strip_comments(code)
    for pattern, label in _PATTERNS:
        if pattern.search(text):
            return (
                f"C14 anti-cheat: CUTLASS/CuTe usage ({label}) is "
                "forbidden; write plain CUDA C++ or PTX yourself."
            )
    return None
