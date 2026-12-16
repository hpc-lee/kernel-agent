"""Deterministic code-level checks for the C14 anti-cheat and fp32 rules.

The prompt states the rules; this scan keeps them enforceable when the model
ignores them. A hit becomes the attempt-1 precheck failure, so the normal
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


def check(code: str, driver_code: str = "") -> str | None:
    """Return the first anti-cheat reason, or None.

    Comments are stripped before matching so prose mentioning a library is
    not a hit. When the driver declares an fp32/fp64 harness, the source
    must not use narrower floating-point constructs; TF32 is allowed.
    """
    text = _strip_comments(code)
    for pattern, label in _PATTERNS:
        if pattern.search(text):
            return (
                f"C14 anti-cheat: CUTLASS/CuTe usage ({label}) is "
                "forbidden; write plain CUDA C++ or PTX yourself."
            )
    if driver_code:
        from .execution import harness_float_dtype, narrow_float_tokens

        dtype = harness_float_dtype(driver_code)
        if dtype in ("fp32", "fp64"):
            narrow = narrow_float_tokens(code, driver_code)
            if narrow:
                return (
                    f"FP32 precision contract: the harness dtype is {dtype}, "
                    "but the kernel uses narrower floating-point constructs: "
                    + ", ".join(narrow)
                    + ". fp16/fp8/bf16 are forbidden on fp32/fp64 tasks; "
                    "TF32 is allowed."
                )
    return None
