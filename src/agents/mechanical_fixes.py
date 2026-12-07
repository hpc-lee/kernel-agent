"""Deterministic repairs for front-end nvcc rejections.

``/lint`` is advisory: it only runs the CUDA front end (``nvcc -ptx``, no
ptxas, no host code) and must never cost an LLM repair call. The caller
applies the mechanical fixes below, re-lints, and keeps a fix only when the
number of undefined-identifier diagnostics strictly drops; otherwise the
candidate is rolled back and ``/compile`` reports the authoritative error.

Rules (aligned with kernel-opt):
- H: missing ``#include`` - map an undefined symbol to its CUDA header.
- R1: near-miss spellings in the tensor-map API family
  (``CU_TENSOR_MAP_*`` / ``*TensorMap*``).
- R2: duplicated cast keywords (``static_cast_cast``).
- R3: barrier primitives missing the ``__`` prefix (``mbarrier_t``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import difflib
from pathlib import Path
import re
from typing import Awaitable, Callable

from . import artifacts
from .errors import LintError

__all__ = [
    "LintOutcome",
    "apply_mechanical_fixes",
    "count_undefined_identifiers",
    "lint_with_mechanical_fixes",
]

_UNDEFINED_RE = re.compile(r'identifier "([^"]+)" is undefined')

# R2: ``static_cast_cast<T>`` and the same duplication on other casts.
_CAST_DUPLICATION_RE = re.compile(r"\b(\w+_cast)_cast\b")

# R3: ``mbarrier_t`` / ``mbarrier_arrive`` etc. need the ``__`` prefix.
_MBARRIER_RE = re.compile(
    r"^mbarrier_(?:t|init|inval|arrive|arrive_and_drop|test_wait|"
    r"try_wait\w*|token_\w+)$"
)

# R1: canonical tensor-map API symbols (CUDA 12 driver/runtime API).
_TENSOR_MAP_FAMILY_RE = re.compile(r"(?:CU_TENSOR_MAP_|TensorMap)")
_TENSOR_MAP_CANONICAL = (
    "CUtensorMap",
    "cuTensorMapEncodeTiled",
    "cuTensorMapReplaceAddress",
    "cudaTensorMapEncodeTiled",
    "cudaTensorMapReplaceAddress",
    "CU_TENSOR_MAP_NUM_QWORDS",
    "CU_TENSOR_MAP_DATA_TYPE_UINT8",
    "CU_TENSOR_MAP_DATA_TYPE_UINT16",
    "CU_TENSOR_MAP_DATA_TYPE_UINT32",
    "CU_TENSOR_MAP_DATA_TYPE_UINT64",
    "CU_TENSOR_MAP_DATA_TYPE_FLOAT16",
    "CU_TENSOR_MAP_DATA_TYPE_FLOAT32",
    "CU_TENSOR_MAP_DATA_TYPE_FLOAT64",
    "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16",
    "CU_TENSOR_MAP_DATA_TYPE_TFLOAT32",
    "CU_TENSOR_MAP_INTERLEAVE_NONE",
    "CU_TENSOR_MAP_INTERLEAVE_16B",
    "CU_TENSOR_MAP_INTERLEAVE_32B",
    "CU_TENSOR_MAP_SWIZZLE_NONE",
    "CU_TENSOR_MAP_SWIZZLE_32B",
    "CU_TENSOR_MAP_SWIZZLE_64B",
    "CU_TENSOR_MAP_SWIZZLE_128B",
    "CU_TENSOR_MAP_L2_PROMOTION_NONE",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_64B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
    "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE",
    "CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA",
)

# H: symbol families that are only visible with an explicit CUDA include.
_HEADER_RULES = (
    (re.compile(r"(?:CU_TENSOR_MAP_\w+|CUtensorMap|cuTensorMap\w*)"),
     "<cuda.h>"),
    (re.compile(r"cudaTensorMap\w*"), "<cuda_runtime_api.h>"),
    (re.compile(
        r"cuda(?:Stream|Event|Error|Memcpy|Memset|Malloc|Free|Device|Get|"
        r"Set|Launch|Graph|Host|Function|Pointer|Occupancy|Profiler|Ipc)\w*"
    ), "<cuda_runtime_api.h>"),
    (re.compile(r"__(?:mbarrier|pipeline)_\w+"), "<cuda_pipeline.h>"),
)


def count_undefined_identifiers(report: str) -> int:
    """Number of ``identifier "X" is undefined`` diagnostics in a report."""
    return len(_UNDEFINED_RE.findall(report or ""))


def _replace_word(text: str, old: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(old)}\b", lambda _m: new, text)


def _nearest_tensor_map_symbol(symbol: str) -> str | None:
    match = difflib.get_close_matches(
        symbol, _TENSOR_MAP_CANONICAL, n=1, cutoff=0.8
    )
    if match and match[0] != symbol:
        return match[0]
    return None


def _header_for(symbol: str) -> str | None:
    for pattern, header in _HEADER_RULES:
        if pattern.fullmatch(symbol):
            return header
    return None


def _has_include(code: str, header: str) -> bool:
    name = re.escape(header.strip("<>"))
    return re.search(rf'#\s*include\s*[<"]{name}[>"]', code) is not None


def apply_mechanical_fixes(code: str, report: str) -> tuple[str, list[str]]:
    """Apply H/R1/R2/R3 to ``code`` for the undefined symbols in ``report``.

    Returns the rewritten source and a list of human-readable fix labels.
    Only symbols the front end reported as undefined are touched, so a
    user-defined identifier with a similar name is never rewritten.
    """
    undefined = list(dict.fromkeys(_UNDEFINED_RE.findall(report or "")))
    fixed = code
    applied: list[str] = []
    renames: dict[str, str] = {}

    for symbol in undefined:
        cast = re.fullmatch(r"(\w+_cast)_cast", symbol)
        if cast:
            target = cast.group(1)
            new = _replace_word(fixed, symbol, target)
            if new != fixed:
                fixed = new
                applied.append(f"R2: {symbol} -> {target}")
            continue
        if _MBARRIER_RE.fullmatch(symbol):
            target = f"__{symbol}"
            new = _replace_word(fixed, symbol, target)
            if new != fixed:
                fixed = new
                renames[symbol] = target
                applied.append(f"R3: {symbol} -> {target}")
            continue
        if _TENSOR_MAP_FAMILY_RE.search(symbol):
            target = _nearest_tensor_map_symbol(symbol)
            if target:
                new = _replace_word(fixed, symbol, target)
                if new != fixed:
                    fixed = new
                    renames[symbol] = target
                    applied.append(f"R1: {symbol} -> {target}")

    headers = set()
    for symbol in undefined:
        header = _header_for(symbol)
        if header:
            headers.add(header)
    for target in renames.values():
        header = _header_for(target)
        if header:
            headers.add(header)
    missing = sorted(h for h in headers if not _has_include(fixed, h))
    if missing:
        prefix = "".join(f"#include {header}\n" for header in missing)
        fixed = prefix + fixed
        applied.extend(f"H: include {header}" for header in missing)

    return fixed, applied


@dataclass
class LintOutcome:
    """Result of the advisory lint stage after mechanical repairs."""

    code: str
    path: Path
    passed: bool
    report: str = ""
    fixes: list[str] = field(default_factory=list)


async def lint_with_mechanical_fixes(
    *,
    driver_path: Path,
    path: Path,
    code: str,
    gpu_sm: str,
    job_name: str,
    folder: Path,
    lint: Callable[..., Awaitable[None]],
    max_rounds: int = 2,
    timeout: float = 120,
) -> LintOutcome:
    """Lint, mechanically repairing up to ``max_rounds`` times.

    A round is kept only when re-linting shows strictly fewer undefined-
    identifier diagnostics; otherwise the candidate is rolled back. Network
    errors propagate (the candidate was never judged). Lint rejections never
    propagate: the caller lets ``/compile`` produce the authoritative error.
    """
    try:
        await lint(
            driver_path,
            path,
            gpu_sm,
            timeout=timeout,
            job_name=job_name,
        )
        return LintOutcome(code=code, path=path, passed=True)
    except LintError as exc:
        report = str(exc)

    fixes: list[str] = []
    for _ in range(max_rounds):
        fixed, applied = apply_mechanical_fixes(code, report)
        if not applied or fixed == code:
            break
        trial_path = artifacts.write_current(folder, fixed)
        try:
            await lint(
                driver_path,
                trial_path,
                gpu_sm,
                timeout=timeout,
                job_name=job_name,
            )
        except LintError as exc:
            trial_report = str(exc)
        else:
            return LintOutcome(
                code=fixed,
                path=trial_path,
                passed=True,
                fixes=fixes + applied,
            )
        before = count_undefined_identifiers(report)
        after = count_undefined_identifiers(trial_report)
        if after >= before:
            rolled_back = artifacts.write_current(folder, code)
            return LintOutcome(
                code=code,
                path=rolled_back,
                passed=False,
                report=report,
                fixes=fixes,
            )
        code = fixed
        path = trial_path
        report = trial_report
        fixes.extend(applied)

    return LintOutcome(
        code=code, path=path, passed=False, report=report, fixes=fixes
    )
