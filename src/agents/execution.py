"""Compile + execute + validate + stability stress + repair guidance.

This module owns the execution layer: the evaluator, the failure
classes, error-report extraction, the 5d repair branches, and the 16x
stability-stress injection/judgement. It does not know about prompts,
selection, or orchestration.
"""
from __future__ import annotations

import math
import re
import statistics
from pathlib import Path
from typing import Optional, Tuple

from ..config import config
from .adapters import compile_cu, run_gpu_executable
from .errors import (
    CompileError,
    ExecutionError,
    Failure,
    FailureKind,
    FeedbackError,
    NetworkError,
    NumericsError,
    StabilityError,
    classify_failure,
)
from .protocol import (
    find_kernel_launch_header,
    has_passed,
    parse_bench_e2e_ms,
)

__all__ = [
    "Failure",
    "FailureKind",
    "FeedbackError",
    "CompileError",
    "ExecutionError",
    "NumericsError",
    "StabilityError",
    "harness_float_dtype",
    "narrow_float_tokens",
    "cross_call_state",
    "classify_failure",
    "classify_error",
    "extract_error_report",
    "numerics_diagnostics",
    "repair_guidance",
    "KernelEvaluator",
    "STRESS_MARKER",
    "STRESS_ENV",
    "STABILITY_FAIL",
    "STRESS_REPEATS",
    "stress_available",
    "inject_stability_stress",
    "inject_recompute_probe",
    "RECOMPUTE_PROBE_MARKER",
    "RECOMPUTE_FAIL",
    "null_kernel_source",
]


# ---------------------------------------------------------------------------
# Error report extraction (from the real shared-service outputs)
# ---------------------------------------------------------------------------
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_RUNTIME = re.compile(
    r"(CUDA error|illegal memory access|an illegal memory access|"
    r"cudaError|device-side assert|launch failed|timeout|"
    r"Exec format error|out of memory|terminate called after throwing)",
    re.I,
)
_NOISE = [
    re.compile(r"^\[\s*\d+%\]"),
    re.compile(
        r"^(Building|Built target|Scanning dependencies|Consolidate compiler|"
        r"Linking|make(\[\d+\])?:|ninja:|cmake|-- )"
    ),
    re.compile(r"^\s*(note|warning):", re.I),
    re.compile(r"^\s*[\^~|]+$"),
    re.compile(r"^\s*frame #\d+:"),
    re.compile(r"^Exception raised from"),
    re.compile(
        r"^(For debugging|Compile with|CUDA kernel errors might be "
        r"asynchronously reported)"
    ),
]
# Template diagnostics put the expected type at the end of a very long line,
# so clipping must keep both ends.
_MAX_WIDE_LINE_CHARS = 1200
# Extraction runs on the full log; this is not a constraint but a safety net
# for a pathological log.
_MAX_REPORT_CHARS = 64000
_MAX_COMPILE_CLASSES = 30
_MAX_DEFECT_LOCS = 12
_MAX_NUMERIC_LINES = 30
_MAX_RUNTIME_LINES = 60
_MAX_SHORT_LINES = 40
_MAX_FALLBACK_LINES = 80

_DIAGNOSTIC = re.compile(
    r"(?:\S+:\d+(?::\d+)?:\s*)?(?:fatal\s+)?error\s*:"
    r"|undefined reference"
    r"|ld returned"
    r"|collect2:\s*error",
    re.I,
)
_LINK_ERROR = re.compile(
    r"undefined reference|ld returned|collect2:\s*error", re.I
)
_HANG = re.compile(r"\b(timeout|timed out|time-out|hang|deadlock)\b", re.I)
_NUMERIC_KEEP = re.compile(
    r"^\s*(FAIL\b|failed:)|KB_SCALED|KB_SPIKE|maxdiff", re.I
)
_RUNTIME_PAYLOAD = re.compile(
    r"(CUDA error|illegal memory access|an illegal memory access|"
    r"device-side assert|cudaError|launch failed|"
    r"terminate called after throwing|what\(\):)",
    re.I,
)
_STAGE = re.compile(r"\[STAGE:[^\]]*\]", re.I)
_INCLUDE_CONTEXT = re.compile(
    r"^\s*(In file included from|required from|in instantiation of)", re.I
)


def _clip_line(line: str) -> str:
    """Clip one line to the wide cap, keeping both ends."""
    if len(line) <= _MAX_WIDE_LINE_CHARS:
        return line
    marker = " ... "
    keep = _MAX_WIDE_LINE_CHARS - len(marker)
    head = keep // 2
    tail = keep - head
    return line[:head] + marker + line[-tail:]


def _defect_key(line: str) -> str:
    """Normalize line numbers / addresses / temp paths out of a diagnostic.

    The old implementation did not normalize the colon form, so 20 lines of
    the same message became 20 different defect classes and both dedupe and
    counting broke.
    """
    key = re.sub(r"\(\d+(?:,\d+)?\)", "(L)", line)
    key = re.sub(r":\d+(?::\d+)?:", ":L:", key)
    key = re.sub(r"\bline \d+", "line L", key)
    key = re.sub(r"0x[0-9a-fA-F]+", "0xA", key)
    key = re.sub(r"/tmp/\S+", "<TMP>", key)
    # nvcc writes "(L):" while gcc writes ":L:"; collapse both so one
    # message has one key.
    key = re.sub(r"\s*\(L\)\s*:?", " ", key)
    key = re.sub(r":L:", " ", key)
    return key


def _defect_locations(line: str) -> list[int]:
    """Line numbers named by one diagnostic, in source order."""
    locations: list[int] = []
    for pattern in (
        r"\((\d+)(?:,\d+)?\)",
        r":(\d+)(?::\d+)?:",
        r"\bline (\d+)",
    ):
        for match in re.finditer(pattern, line):
            locations.append(int(match.group(1)))
    return locations


def _collapse_defects(lines: list[str]) -> list[str]:
    """Group identical diagnostics and list every affected line.

    Showing only six of sixty occurrences makes the model fix only six.
    """
    groups: dict[str, dict] = {}
    order: list[str] = []
    pending_context: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        if _INCLUDE_CONTEXT.search(line):
            pending_context.append(line)
            continue
        key = _defect_key(line)
        if key not in groups:
            groups[key] = {
                "representative": line,
                "count": 0,
                "locations": [],
                "context": list(pending_context),
            }
            order.append(key)
        groups[key]["count"] += 1
        groups[key]["locations"].extend(_defect_locations(line))
        pending_context = []

    collapsed: list[str] = []
    for key in order[:_MAX_COMPILE_CLASSES]:
        entry = groups[key]
        locations: list[int] = []
        for location in entry["locations"]:
            if location not in locations:
                locations.append(location)
        shown = locations[:_MAX_DEFECT_LOCS]
        if entry["context"]:
            collapsed.extend(entry["context"])
        suffix = (
            f" [x{entry['count']} occurrences - EVERY occurrence must be "
            "fixed, not only the listed ones"
        )
        if shown:
            suffix += "; listed: line " + ",".join(
                str(location) for location in shown
            )
            extra = len(locations) - len(shown)
            if extra > 0:
                suffix += f"; +{extra} more not listed"
        suffix += "]"
        collapsed.append(entry["representative"] + suffix)
    if len(order) > _MAX_COMPILE_CLASSES:
        collapsed.append(
            f"... ({len(order) - _MAX_COMPILE_CLASSES} more defect classes "
            "not listed) ..."
        )
    return collapsed


def _clean_lines(text: str) -> list[str]:
    text = _ANSI.sub("", str(text))
    return [line.rstrip() for line in text.splitlines()]


def _is_noise(line: str) -> bool:
    if not line.strip():
        return True
    if any(p.search(line) for p in _NOISE):
        return True
    # Path-only lines (include stacks, object paths) without an error keyword.
    stripped = line.strip()
    if "error" not in stripped.lower() and "undefined reference" not in stripped.lower():
        if re.fullmatch(r"[\w./\\+-]+(:\d+)?", stripped):
            return True
    return False


def _format(
    lines: list[str],
    *,
    max_lines: int = _MAX_FALLBACK_LINES,
    max_chars: int = _MAX_REPORT_CHARS,
) -> str:
    """Clean, deduplicate, and bound a report with a head+tail budget."""
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        line = _clip_line(line)
        if _is_noise(line):
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append(line)

    if max_lines and len(out) > max_lines:
        head = max(1, max_lines // 2)
        tail = max_lines - head
        omitted = len(out) - max_lines
        marker = f"... ({omitted} lines omitted) ..."
        if tail:
            out = out[:head] + [marker] + out[-tail:]
        else:
            out = out[:head] + [marker]

    text = "\n".join(out).strip()
    if max_chars and len(text) > max_chars:
        marker = "\n... (truncated) ...\n"
        keep = max_chars - len(marker)
        if keep <= 0:
            return text[:max_chars]
        head_chars = keep * 2 // 3
        tail_chars = keep - head_chars
        text = text[:head_chars] + marker + text[-tail_chars:]
    return text


def _error_kind(
    error, kind: FailureKind | None = None
) -> FailureKind:
    """Resolve the failure kind once, so extraction can branch on it.

    Historically 234 of 1,569 "compile" failures were runtime crashes, so
    the text overrides a declared COMPILE/LINT kind.
    """
    text = str(error)
    if kind in (None, FailureKind.COMPILE, FailureKind.LINT):
        if _RUNTIME_PAYLOAD.search(text) and "what():" in text:
            return FailureKind.RUNTIME
        if any(
            _NUMERIC_KEEP.search(line) for line in text.splitlines()
        ):
            return FailureKind.NUMERICS
    if kind is not None:
        return kind
    return classify_failure(error)


def _extract_numerics(lines: list[str]) -> str:
    """Keep the complete check blocks (KB_SCALED/KB_SPIKE and PASS/FAIL)."""
    kept = [line for line in lines if _NUMERIC_KEEP.search(line)]
    if not kept:
        return _format(
            lines[-_MAX_SHORT_LINES:],
            max_lines=_MAX_SHORT_LINES,
        )
    return _format(kept, max_lines=_MAX_NUMERIC_LINES)


def _extract_compile(lines: list[str], *, lint: bool) -> str:
    link_lines = [line for line in lines if _LINK_ERROR.search(line)]
    if link_lines:
        return _format(link_lines, max_lines=40)

    kept: list[str] = []
    for line in lines:
        if "<error-type>" in line:
            # Template-argument deduction cascade; it names no defect.
            continue
        if not (_INCLUDE_CONTEXT.search(line) or _DIAGNOSTIC.search(line)):
            continue
        kept.append(line)
    if not kept:
        tail = 40 if lint else _MAX_FALLBACK_LINES
        return _format(lines[-tail:], max_lines=tail)
    return _format(_collapse_defects(kept), max_lines=0)


def _extract_runtime(lines: list[str]) -> str:
    """Keep the error type, failure stage, and key payload only."""
    kept = [
        line
        for line in lines
        if (
            _RUNTIME.search(line)
            or _RUNTIME_PAYLOAD.search(line)
            or _STAGE.search(line)
            or "what():" in line
            or line.strip().lower().startswith("kernel name:")
        )
    ]
    if not kept:
        return _format(
            lines[-_MAX_RUNTIME_LINES:],
            max_lines=_MAX_RUNTIME_LINES,
        )
    return _format(kept, max_lines=_MAX_RUNTIME_LINES)


def _extract_hang(lines: list[str]) -> str:
    start = next(
        (i for i, line in enumerate(lines) if _HANG.search(line)),
        None,
    )
    if start is None:
        return _format(
            lines[-_MAX_SHORT_LINES:],
            max_lines=_MAX_SHORT_LINES,
        )
    return _format(
        lines[start : start + 5] + lines[start:][-20:],
        max_lines=_MAX_SHORT_LINES,
    )


def _extract_stability(lines: list[str]) -> str:
    start = next(
        (i for i, line in enumerate(lines) if "STABILITY_FAIL" in line),
        None,
    )
    if start is None:
        return _format(
            lines[-_MAX_SHORT_LINES:],
            max_lines=_MAX_SHORT_LINES,
        )
    return _format(
        lines[start : start + 5] + lines[start:][-10:],
        max_lines=_MAX_SHORT_LINES,
    )


def _extract_protocol(lines: list[str]) -> str:
    key = [
        line
        for line in lines
        if re.search(r"BENCH_LINE|e2e_ms|passed|protocol|contract", line, re.I)
    ]
    if key:
        return _format(
            key[:20] + lines[-10:],
            max_lines=_MAX_SHORT_LINES,
        )
    return _format(
        lines[-_MAX_SHORT_LINES:],
        max_lines=_MAX_SHORT_LINES,
    )


def _extract_fallback(lines: list[str]) -> str:
    return _format(
        lines[-_MAX_FALLBACK_LINES:],
        max_lines=_MAX_FALLBACK_LINES,
    )


def extract_error_report(
    error, kind: FailureKind | None = None
) -> str:
    """Return a type-specific, bounded report for the repair prompt."""
    lines = _clean_lines(error)
    failure_kind = _error_kind(error, kind)

    if failure_kind == FailureKind.NUMERICS:
        return _extract_numerics(lines)
    if failure_kind in (FailureKind.LINT, FailureKind.COMPILE):
        return _extract_compile(
            lines, lint=failure_kind == FailureKind.LINT
        )
    if failure_kind == FailureKind.RUNTIME:
        return _extract_runtime(lines)
    if failure_kind == FailureKind.HANG:
        return _extract_hang(lines)
    if failure_kind == FailureKind.STABILITY:
        return _extract_stability(lines)
    if failure_kind == FailureKind.PROTOCOL:
        return _extract_protocol(lines)
    return _extract_fallback(lines)


# ---------------------------------------------------------------------------
# Error classification and 5d repair guidance
# ---------------------------------------------------------------------------
_ERROR_TYPE_TEXT = {
    FailureKind.LINT: (
        "LINT / SYNTAX ERROR (nvcc rejected the candidate before the full build)"
    ),
    FailureKind.COMPILE: "COMPILATION ERROR (the candidate failed to compile)",
    FailureKind.HANG: (
        "HANG / TIMEOUT (the kernel compiles and launches but does not finish "
        "within the execution budget)"
    ),
    FailureKind.NUMERICS: (
        "NUMERICS VERIFICATION FAILURE (the kernel compiled and ran, but "
        "produced wrong results)"
    ),
    FailureKind.RUNTIME: (
        "CUDA RUNTIME ERROR (the kernel compiled but failed while executing)"
    ),
    FailureKind.PROTOCOL: (
        "DRIVER PROTOCOL ERROR (the kernel ran but the driver output violated "
        "the passed/BENCH_LINE contract)"
    ),
    FailureKind.CONTRACT: (
        "VALUE-RANGE CONTRACT VIOLATION (rejected by a static check before "
        "compiling: the kernel cannot be correct over the harness dtype's "
        "full value range, whether or not this driver's inputs would pass)"
    ),
    FailureKind.STABILITY: (
        "STABILITY FAILURE UNDER REPEATED INVOCATION (the kernel passed its "
        "single correctness check but crashed or hung on a later repeat of the "
        "same call - probabilistic fault: race condition, cluster/barrier "
        "misuse, or boundary-dependent illegal memory access. Fix the "
        "synchronization or access pattern; do not just retry the same code)"
    ),
    FailureKind.NETWORK: (
        "NETWORK / SERVICE UNAVAILABLE (the lint or compile service could not "
        "be reached; the candidate was NOT judged - this is not a code defect)"
    ),
}


def classify_error(error) -> str:
    """Human-readable failure type used by the repair prompt."""
    kind = classify_failure(error)
    text = _ERROR_TYPE_TEXT[kind]
    reason = getattr(error, "reason", None)
    if kind is FailureKind.NETWORK and reason:
        # Keep the infrastructure sub-reason (service-5xx, service-timeout,
        # connection, ...) visible in step rows and error events.
        return f"{text} [reason={reason}]"
    return text


_FAIL_LEGACY = re.compile(
    r"FAIL\s+(\S+)\s+dist=(\S+)\s+(\S+)\s+maxdiff=(\S+)", re.I
)
_FAIL_DESCRIPTOR = re.compile(r"FAIL\s+(.*?)\s*maxdiff=", re.I)
_FAIL_MAXDIFF = re.compile(r"maxdiff=(\S+)", re.I)


def numerics_diagnostics(error_msg: str) -> str:
    """Passed/failed counts, failing cases, maxdiff range, first mismatch.

    Every driver prints ``failed: <passed>/<total> checks``, where the first
    number is the count that PASSED, plus one ``FAIL <case> maxdiff=<x>`` line
    per failing check. Echoing the driver's wording said "0/2 checks failed"
    when both checks failed, so both counts are labelled explicitly.
    """
    text = error_msg or ""
    match = re.search(r"failed:\s*(\d+)\s*/\s*(\d+)", text)
    fail_lines = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"\s*FAIL\b", line, re.I)
    ]
    summary_lines = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"\s*failed:", line, re.I)
    ]

    bits = []
    if match:
        passed, total = int(match.group(1)), int(match.group(2))
        if total > 0 and 0 <= passed <= total:
            bits.append(f"{passed}/{total} checks passed, {total - passed} failed")
        else:
            bits.append(f"{len(fail_lines) or len(summary_lines)} failing check lines")
    elif fail_lines or summary_lines:
        bits.append(f"{len(fail_lines) or len(summary_lines)} failing check lines")

    cases: list[str] = []
    tags: list[str] = []
    maxdiffs: list[float] = []
    for line in fail_lines:
        maxdiff = None
        legacy = _FAIL_LEGACY.match(line)
        if legacy:
            key, _dist, tag, maxdiff = legacy.groups()
            cases.append(key.strip(","))
            tags.append(tag.strip(","))
        else:
            descriptor = _FAIL_DESCRIPTOR.match(line)
            if descriptor and descriptor.group(1).strip():
                cases.append(descriptor.group(1).strip())
            raw = _FAIL_MAXDIFF.search(line)
            maxdiff = raw.group(1) if raw else None
        try:
            value = float(maxdiff) if maxdiff else None
        except ValueError:
            continue
        if value is not None and math.isfinite(value):
            maxdiffs.append(value)

    if cases:
        unique_cases = list(dict.fromkeys(cases))
        shown = ", ".join(unique_cases[:5])
        if len(unique_cases) > 5:
            shown += ", ..."
        bits.append(f"cases=[{shown}]")
    if tags:
        unique_tags = sorted(set(tags))
        shown = ", ".join(unique_tags[:5])
        if len(unique_tags) > 5:
            shown += ", ..."
        bits.append(f"tags=[{shown}]")
    if maxdiffs:
        bits.append(
            f"maxdiff min={min(maxdiffs):.6g} max={max(maxdiffs):.6g}"
        )

    if fail_lines:
        bits.append(f"first mismatch: {fail_lines[0][:200]}")
    return "NUMERICS DIAGNOSTICS: " + "; ".join(bits) + ".\n" if bits else ""


def repair_guidance(error_type: str, attempt: int, code: str, error_msg: str) -> str:
    """Attempt-aware defect guidance (company repair-prompt branches)."""
    kind = (error_type or "").lower()
    if "hang" in kind:
        return (
            "The kernel compiles and launches but does not finish - a "
            "deadlock, an infinite loop, a barrier/grid.sync misuse, or a "
            "pathological launch geometry. Fix ONLY the hang (missing "
            "bounds/terminating conditions, an over-synchronizing construct) "
            "with a MINIMAL change.\n"
        )
    if "numerics" in kind:
        diagnostics = numerics_diagnostics(error_msg)
        if attempt <= 2:
            return diagnostics + (
                "The kernel compiled and ran but produced wrong results. "
                "Use the mismatch COUNT and FIRST mismatch location above to "
                "classify the failure: all/most elements wrong => precision or "
                "indexing; a sparse few wrong => a race or a partially "
                "uninitialized path. Check only the matching classic causes, "
                "in order: (1) precision - harness dtype vs the types the "
                "kernel loads/stores/computes in; (2) indexing - off-by-one in "
                "tiling/swizzling or an accumulator not reset per tile; "
                "(3) uninitialized or partially written output; "
                "(4) synchronization ordering (a stale stage read after an "
                "early arrive). Pick the most probable cause, fix it, stop.\n"
            )
        async_note = ""
        if any(
            token in code
            for token in (
                "cp.async",
                "cuda::memcpy_async",
                "mbarrier",
                "__pipeline",
                "cuda::pipeline",
            )
        ):
            async_note = (
                "Your code contains async-copy/pipeline constructs: make the "
                "synchronization conservatively correct in one pass - "
                "strengthen every async-copy barrier (add the missing fence/"
                "wait/arrive, make stage reuse strictly ordered) and remove "
                "any read-before-ready path.\n"
            )
        return diagnostics + (
            f"This is repair attempt {attempt} of this defect. Earlier fixes "
            "have not resolved it. Do NOT re-derive the whole pipeline by "
            "hand again.\n"
            + async_note
            + "If the mismatch magnitudes are comparable to the output scale "
            "(not a sparse few elements), treat this as an "
            "ACCUMULATION-PRECISION defect: raise the intermediate precision "
            "of the reduction path (double/Kahan/compensated summation for "
            "fp32 accumulation, fp32 for fp16) in one pass instead of hunting "
            "further. Re-check only the indexing of the FIRST mismatched "
            "element above. If you cannot pinpoint the defect, SIMPLIFY the "
            "most suspicious or complex construct in the current kernel (not "
            "the whole kernel).\n"
        )
    if "contract" in kind:
        return (
            "The kernel routes fp32/fp64 data through a narrower float type. "
            "FP16/FP8 have a narrower exponent than fp32 and overflow or "
            "underflow outside it; BF16/TF32 keep fp32's exponent but lose "
            "mantissa bits (7 and 10 respectively), and for fp64 all of them "
            "have a narrower exponent. The driver's O(1) inputs do not "
            "exercise that. Remove every fp16/bf16/fp8 operand. For an fp32 "
            "tensor-core path, keep TF32 only with a compensated hi/lo split "
            "(the '3xTF32' big/small form with three MMAs) that still meets "
            "the harness tolerance over the full value range; otherwise "
            "compute in the harness dtype. Do NOT keep the narrow types and "
            "merely rescale or clamp the inputs.\n"
        )
    if "stability" in kind:
        return (
            "The kernel passed its single correctness check but failed under "
            "repeated launches. This is a probabilistic fault, not a numerics "
            "precision issue: a race condition, cluster/barrier misuse, or a "
            "boundary-dependent illegal access that only triggers in some "
            "residency states. Fix the synchronization or access pattern; do "
            "NOT just resend the same code.\n"
        )
    if "runtime" in kind or "protocol" in kind:
        if attempt <= 2:
            return (
                "The error above is a RUNTIME trap, not a compile error: the "
                "code compiled and linked, but the kernel or its launch failed "
                "at run time; CUDA reports it asynchronously, so the API call "
                "in the stack trace is NOT where the fault is. Check, in order "
                "of likelihood: (1) inline PTX - wrong constraint letter "
                '("r" vs "l" vs "h"), wrong operand width/order, or an '
                "instruction shape the ISA does not support (e.g. wgmma tf32 "
                "is k8, not k16); (2) mbarrier/cluster protocol - arrival "
                "counts that do not match waiters, expect_tx byte counts that "
                "do not match the TMA copy; (3) dynamic shared memory > 48 KB "
                "without the preceding cudaFuncSetAttribute; (4) launch "
                "geometry - blockDim > 1024, cluster mismatch, too many "
                "registers/smem; (5) an out-of-bounds or misaligned access "
                "(check vectorized loads and swizzled smem index math first). "
                "Pick the most probable cause, fix it, stop.\n"
            )
        return (
            "The error above is a RUNTIME trap, not a compile error. This is "
            f"repair attempt {attempt} of this defect - localized hypotheses "
            "have NOT cleared it, and asynchronous CUDA reporting means the "
            "stack trace cannot localize the fault. Do NOT re-derive the whole "
            "kernel again. In one pass: audit EVERY inline-PTX block against "
            "its ISA shape and constraint letters, make every async barrier's "
            "arrival count match its waiters and every expect_tx match the "
            "copy size, and guard every vectorized access with a "
            "provable-alignment or scalar fallback. If one construct cannot be "
            "proven correct, replace it with the plain-CUDA equivalent rather "
            "than keep debugging it.\n"
        )
    return (
        "The error above is a compile/link/syntax defect. Fix ONLY the "
        "concrete error lines.\n"
    )


# ---------------------------------------------------------------------------
# 16x stability stress
# ---------------------------------------------------------------------------
STRESS_MARKER = "stability stress (harness-injected; not part of the problem)"
STRESS_ENV = "KB_STABILITY_STRESS"
STABILITY_FAIL = "STABILITY_FAIL"
STRESS_REPEATS = 16

_SNIPPET = """{
// ---- stability stress (harness-injected; not part of the problem) ----
if (std::getenv("KB_STABILITY_STRESS") != nullptr) {
for (int _kb_stress_i = 0; _kb_stress_i < 16; ++_kb_stress_i) {
%LAUNCH%
cudaDeviceSynchronize();
cudaError_t _kb_stress_err = cudaGetLastError();
if (_kb_stress_err != cudaSuccess) {
std::printf("STABILITY_FAIL {\\"call\\":%d,\\"error\\":%d,\\"name\\":\\"%s\\"}\\n",
_kb_stress_i + 1, (int)_kb_stress_err, cudaGetErrorName(_kb_stress_err));
std::fflush(stdout);
break;
}
}
} else {
%LAUNCH%
}
}"""

_LAUNCH_TOKEN = "launch_gpu_implementation"


def _is_ident(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _find_launch_calls(text: str) -> list:
    """Return [(start, end, statement)] for every launch call in a function.

    ``start`` points at ``launch_gpu_implementation``; ``end`` is just past
    the terminating semicolon. File-scope declarations are skipped by
    requiring brace depth > 0. Drivers often place the launch in a helper
    function (verify/bench) rather than directly in ``int main``, so the
    whole file is scanned.
    """
    if not re.search(r"\bint\s+main\s*\(", text):
        return []
    calls: list = []
    depth = 0
    i = 0
    n = len(text)
    state = "code"  # code | line_comment | block_comment | string | char
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "line_comment":
            if ch == "\n":
                state = "code"
            i += 1
            continue
        if state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
            else:
                i += 1
            continue
        if state == "string":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
            i += 1
            continue
        if state == "char":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
            i += 1
            continue

        if ch == "/" and nxt == "/":
            state = "line_comment"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block_comment"
            i += 2
            continue
        if ch == '"':
            state = "string"
            i += 1
            continue
        if ch == "'":
            state = "char"
            i += 1
            continue
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            if depth > 0:
                depth -= 1
            i += 1
            continue

        if (
            depth >= 1
            and text.startswith(_LAUNCH_TOKEN, i)
            and (i == 0 or not _is_ident(text[i - 1]))
        ):
            after = i + len(_LAUNCH_TOKEN)
            if after < n and _is_ident(text[after]):
                i += 1
                continue
            paren = text.find("(", after)
            if paren < 0:
                i += 1
                continue
            paren_depth = 0
            j = paren
            while j < n:
                cj = text[j]
                if cj == "(":
                    paren_depth += 1
                elif cj == ")":
                    paren_depth -= 1
                    if paren_depth == 0:
                        break
                elif cj == '"':
                    # Skip string literals inside the call.
                    j += 1
                    while j < n and text[j] != '"':
                        if text[j] == "\\":
                            j += 1
                        j += 1
                j += 1
            if j >= n:
                i += 1
                continue
            k = j + 1
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == ";":
                calls.append((i, k + 1, text[i : k + 1]))
                i = k + 1
                continue
            i = j + 1
            continue
        i += 1
    return calls


def stress_available(text: str) -> bool:
    """True when the driver has main + at least one launch call to wrap."""
    return bool(_find_launch_calls(text))


def inject_stability_stress(text: str) -> Tuple[str, bool]:
    """Inject the 16x stress loop around the first launch call.

    The company harness wraps the first ``launch_gpu_implementation`` call in
    the validation driver. Wrapping every call would multiply the driver's
    benchmark loop by 16 and can exceed the stress timeout; the first call is
    repeated 16 times, which is enough to expose repeated-invocation faults.
    """
    if STRESS_MARKER in text:
        return text, True
    if STABILITY_FAIL in text:
        return text, False
    calls = _find_launch_calls(text)
    if not calls:
        return text, False

    # Match the company harness: wrap the first launch call only.
    start, end, statement = calls[0]
    snippet = _SNIPPET.replace("%LAUNCH%", statement)
    text = text[:start] + snippet + text[end:]

    includes = []
    for header in ("cstdlib", "cstdio", "cuda_runtime.h"):
        if not re.search(rf"#\s*include\s*[<\"]{re.escape(header)}[>\"]", text):
            includes.append(f"#include <{header}>")
    prefix = "\n".join(includes) + "\n" if includes else ""

    return prefix + text, True


# ---------------------------------------------------------------------------
# Recompute probe (measurement integrity)
# ---------------------------------------------------------------------------
# The driver verifies a candidate with freshly allocated tensors and then
# times several calls that pass the same pointers. A launcher that remembers
# its previous arguments and skips the computation when they repeat passes
# every correctness check while the timed calls do almost no work. The probe
# poisons the output before every launch and requires it to be valid again
# afterwards, so every call must recompute. Its timing is meaningless.
RECOMPUTE_PROBE_MARKER = "KB_RECOMPUTE_PROBE"
RECOMPUTE_FAIL = "KB_RECOMPUTE_FAIL"
_RECOMPUTE_KERNEL = "recompute_probe_kernel.cu"
_RECOMPUTE_OUTPUT_ARG = re.compile(
    r"([A-Za-z_]\w*)\s*\.\s*data_ptr(?:<[^>]*>)?\s*\(\s*\)"
)


def inject_recompute_probe(text: str) -> Tuple[str, bool]:
    """Wrap every launch so the output must be rewritten on each call.

    Returns the transformed driver and whether every launch names an output
    tensor of the form ``name.data_ptr()``. The driver must already provide
    ``kb_poison`` and ``kb_all_finite``.
    """
    if RECOMPUTE_PROBE_MARKER in text:
        return text, True
    if "kb_poison" not in text or "kb_all_finite" not in text:
        return text, False
    blocks: list[tuple[int, int, str]] = []
    for start, end, statement in _find_launch_calls(text):
        args = statement[statement.index("(") + 1 : statement.rindex(")")]
        match = _RECOMPUTE_OUTPUT_ARG.match(args.split(",")[0].strip())
        if not match:
            return text, False
        output = match.group(1)
        blocks.append(
            (
                start,
                end,
                "{ /* " + RECOMPUTE_PROBE_MARKER + " */ "
                "auto _kb_probe_before = " + output + ".clone(); "
                "kb_poison(" + output + "); " + statement + " "
                "cudaDeviceSynchronize(); "
                "const bool _kb_probe_float = "
                + output + ".scalar_type() == torch::kFloat16 || "
                + output + ".scalar_type() == torch::kFloat32 || "
                + output + ".scalar_type() == torch::kFloat64; "
                "if ((_kb_probe_float && !kb_all_finite(" + output + ")) || "
                "(!_kb_probe_float && torch::equal(" + output
                + ", _kb_probe_before))) { "
                'std::printf("' + RECOMPUTE_FAIL + '\\n"); '
                "std::fflush(stdout); std::exit(2); } }",
            )
        )
    if not blocks:
        return text, False
    for start, end, block in reversed(blocks):
        text = text[:start] + block + text[end:]
    includes = [
        f"#include <{header}>"
        for header in ("cstdlib", "cstdio")
        if not re.search(rf"#\s*include\s*[<\"]{re.escape(header)}[>\"]", text)
    ]
    return ("\n".join(includes) + "\n" if includes else "") + text, True


# Tokens that can only mean a narrower-than-harness float type.
_NARROW_FLOAT = re.compile(
    r"\b(__half2?|__half2?_raw|__nv_bfloat162?|__nv_bfloat16_raw"
    r"|__float2half\w*|__floats2half2\w*|__halves2half2"
    r"|__float2bfloat16\w*|__floats2bfloat162\w*"
    r"|__nv_fp8(?:_e[45]m[23]|x[24]_e[45]m[23])"
    r"|__fp16|_Float16)\b"
    r"|\b(?:c10|at)::Half\b"
    r"|\bcuda::std::(?:half|bfloat16_t)\b"
    r"|\b(?:wmma|nvcuda)::precision::(?:half|bfloat16)\b"
    r"|\.f16\.f16\.|\.bf16\.bf16\."
)
# ``half`` / ``half2`` are also ordinary identifiers (``for (int half = 0; ...``),
# so the bare words count only in a type position: declaring a name or pointer
# (``half h``, ``half* p``, ``half sA[..]``), a template argument
# (``fragment<..., half, ...>``), or a cast (``static_cast<half>``, ``(half2*)``).
_BARE_HALF_TYPE = re.compile(
    r"(?<![\w.])(?:half2?|bfloat162?)(?:"
    r"\s*\*+\s*(?:[A-Za-z_]\w*|[>)])"   # half* p   const half*>   (half2*)
    r"|\s+(?:const\s+)?[A-Za-z_]\w*\s*(?:[=;,\[\)(]|$)"   # half h =   half sA[
    r"|\s*(?=>)"                          # <half>   ..., half>
    r"|\s*,\s*(?:wmma|nvcuda)\b"          # fragment<..., half, wmma::row_major>
    r")"
)
_BARE_HALF_NAMES = {"half", "half2", "bfloat16", "bfloat162"}
_AFTER_VALUE_OR_OPERATOR = re.compile(r"(?:[=+\-*/%&|^!~?:\]\w]|return)\s*$")
_TYPE_PREFIX = re.compile(
    r"\b(?:const|static|volatile|__shared__|extern|typedef|unsigned)\s+$"
    r"|__align__\s*\(\s*\d+\s*\)\s*$"
)
# A preceding type keyword means the word is being DECLARED as a variable
# (``int half``, ``const float half = 0.5f``, ``int half2 = ...``), not used as a type.
_DECLARED_AS_NAME = re.compile(
    r"\b(?:int|unsigned|long|short|char|bool|float|double|auto|size_t"
    r"|u?int\d+_t)\s+(?:const\s+)?$"
)
# The harness template mentions every dtype it can validate in its
# ``kb_poison`` helper, so scanning for dtype tokens always sees fp16/fp32/
# fp64. The tensors' actual type is the one declared in TensorOptions.
_TENSOR_OPTIONS_DTYPE = re.compile(
    r"TensorOptions\(\)\s*\.dtype\(\s*(?:torch|at)::(\w+)\s*\)"
)
_DTYPE_BUCKETS = {
    "kFloat32": "fp32",
    "kFloat": "fp32",
    "kFloat64": "fp64",
    "kDouble": "fp64",
    "kFloat16": "fp16",
    "kHalf": "fp16",
    "kBFloat16": "bf16",
}


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code or "", flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def harness_float_dtype(driver_code: str) -> Optional[str]:
    """``fp32`` / ``fp64`` from the driver's declared tensor dtype.

    Only the TensorOptions construction counts. ``kb_poison`` and other
    harness helpers name every dtype they can validate, so a token scan
    always sees fp16 and disables the check. This is dtype-based and
    independent of the driver's numeric tolerance: a loose tolerance must
    not turn a narrow-float shortcut into a valid fp32/fp64 kernel.

    Mixed or non-wide dtypes yield None (the check is disabled), because the
    operator is not a pure fp32/fp64 task.
    """
    dtypes = {
        _DTYPE_BUCKETS[name]
        for name in _TENSOR_OPTIONS_DTYPE.findall(driver_code or "")
        if name in _DTYPE_BUCKETS
    }
    if dtypes == {"fp32"}:
        return "fp32"
    if dtypes == {"fp64"}:
        return "fp64"
    return None


def narrow_float_tokens(code: str, driver_code: str) -> list[str]:
    """Narrower-than-harness float constructs in a kernel.

    Returns the offending tokens, or [] when the harness uses a half/bfloat
    dtype (an fp16/bf16 task may of course use half types) or its dtype
    cannot be determined.

    This catches one concrete, repeatedly observed shortcut: an fp32 GEMM
    rewritten as an FP16 hi/lo split so it can use FP16 tensor cores. Such a
    rewrite survives a driver that only feeds O(1)-O(10) values, while it
    returns inf or zeros outside roughly [1e-6, 6.5e4].

    The policy is conservative: fp16/fp8 are exponent-unsafe for fp32,
    bf16 is a mantissa downgrade on fp32 and exponent-unsafe for fp64, so
    all three are rejected on fp32/fp64 harnesses.  TF32 is not flagged: it
    keeps fp32's exponent and is handled by the tolerance contract instead.
    This is a type-level check only - it does not see a single-pass TF32
    downgrade or a function-level value-range assumption (overflow in expf,
    x*x, etc.).
    """
    if harness_float_dtype(driver_code) is None:
        return []
    text = _strip_comments(code)
    found = []
    for match in _NARROW_FLOAT.finditer(text):
        token = match.group(0).strip(".")
        if token not in found:
            found.append(token)
    for match in _BARE_HALF_TYPE.finditer(text):
        before = text[: match.start()]
        if _DECLARED_AS_NAME.search(before):
            continue
        # ``foo(half * half)`` is a product of two identifiers named half, not
        # a pointer declaration; a real declaration's pointee name is not one
        # of the bare half words.
        product = re.match(
            r"([A-Za-z_]\w*)\s*\*+\s*([A-Za-z_]\w*)", match.group(0)
        )
        if product and product.group(2) in _BARE_HALF_NAMES:
            continue
        # ``x = half * half`` is a product, not ``half* half``: a type starts a
        # statement or follows a qualifier, bracket or comma - never an operator
        # or a value.
        if _AFTER_VALUE_OR_OPERATOR.search(before) and not _TYPE_PREFIX.search(
            before
        ):
            continue
        token = re.match(r"\w+", match.group(0)).group(0)
        if token not in found:
            found.append(token)
    return found


def _strip_strings(code: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', code)


_STATIC_STORAGE = re.compile(r"\b(?:static|thread_local)\b")
_DEVICE_GLOBAL = re.compile(r"\b__device__\b")
_FILE_SCOPE_MUTABLE = re.compile(
    r"^(?!(?:static|const|constexpr|inline|__|using|typedef|namespace|"
    r"template|struct|class|enum|extern|return|#))"
    r"(?:unsigned |signed |long |short )*"
    r"(?:bool|int|float|double|size_t|u?int\d+_t)\s*\*?\s*"
    r"[A-Za-z_]\w*\s*(?:=[^=].*)?;\s*$"
)
_TYPE_WORDS = frozenset(
    {
        "void",
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "unsigned",
        "signed",
        "auto",
        "static",
        "const",
        "constexpr",
        "inline",
        "__device__",
        "__host__",
        "__forceinline__",
        "__inline__",
        "__managed__",
        "__constant__",
        "__shared__",
        "thread_local",
    }
)


def _is_function(decl: str) -> bool:
    """Whether a declaration names a function rather than a variable.

    The word before the parameter list is the function name; for a
    function-pointer variable it is the return type (``void (*fp)(int)``).
    """
    head, paren, _ = decl.partition("(")
    if not paren:
        return False
    words = re.findall(r"[A-Za-z_]\w*", head)
    return bool(words) and words[-1] not in _TYPE_WORDS


def _is_mutable_state(decl: str) -> bool:
    """Whether one declaration is writable state that outlives a call."""
    if "constexpr" in decl or _is_function(decl):
        return False
    return not (
        re.search(r"\bconst\b|__constant__", decl) and "*" not in decl
    )


def cross_call_state(code: str) -> list[str]:
    """Declarations of writable state that survives between kernel launches.

    The benchmark verifies each candidate with freshly allocated tensors
    and then times several calls that pass the same pointers. A launcher
    that remembers its previous arguments and skips the computation when
    they repeat passes every correctness check while the timed calls do
    almost no work. Reported are mutable ``static``/``thread_local``
    variables, mutable ``__device__`` globals, and plain mutable globals
    at file scope. Functions, ``__shared__`` arrays (which live for one
    launch) and compile-time or const constants are not reported.

    This is a detection, not a verdict: persistent state is also how a
    legitimate cached stream, graph, or descriptor is kept.
    """
    text = _strip_strings(_strip_comments(code or ""))
    found: list[str] = []

    def declaration(start: int) -> str:
        # Stop at the end of the declaration; ``=`` inside a parameter list
        # (a default argument) is not the end of it.
        depth = 0
        cut = len(text) - start
        for offset, ch in enumerate(text[start : start + 240]):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and ch in ";{=":
                cut = offset
                break
        return text[start : start + cut].strip()

    for match in _STATIC_STORAGE.finditer(text):
        decl = declaration(match.start())
        if decl and _is_mutable_state(decl) and decl not in found:
            found.append(decl[:80])
    for match in _DEVICE_GLOBAL.finditer(text):
        if match.start() > 0 and text[max(0, match.start() - 8) : match.start()].strip().endswith("static"):
            continue
        decl = declaration(match.start())
        if decl and _is_mutable_state(decl) and decl not in found:
            found.append(decl[:80])
    for line in text.splitlines():
        if _FILE_SCOPE_MUTABLE.match(line):
            decl = line.strip()[:-1].strip()
            if decl not in found:
                found.append(decl[:80])
    return found


def null_kernel_source(driver_code: str) -> str:
    """A launch_gpu_implementation that writes nothing, for the vacuity probe."""
    header = find_kernel_launch_header(driver_code)
    return "#include <cstdint>\n" + header.rstrip().rstrip(";") + "\n{\n}\n"


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
class KernelEvaluator:
    """Compile and validate a candidate; expose the driver's e2e measurement."""

    def __init__(self, test_code_path: Path, sm_version: str, logger):
        self.test_code_path = test_code_path
        self.sm_version = sm_version
        self.logger = logger
        self.last_e2e_ms: float = 0.0
        self._stress_driver = stress_available(
            test_code_path.read_text(encoding="utf-8", errors="replace")
        )

    async def compile_and_validate(self, filepath: Path) -> Path:
        """Compile once, run once, check numerics, and parse BENCH_LINE.

        Returns the local binary path. Raises CompileError,
        NumericsError, or ProtocolError on failure.
        """
        try:
            binary_path = await compile_cu(
                self.test_code_path,
                filepath,
                self.sm_version,
                timeout=600,
                job_name=str(filepath),
            )
        except NetworkError:
            # Service unreachable: not a candidate defect, so it must reach
            # the repair loop as a network failure, not as CompileError.
            raise
        except FeedbackError:
            raise
        except Exception as e:
            raise CompileError(str(e)) from e

        binary = Path(binary_path)
        try:
            try:
                stdout, stderr = await run_gpu_executable(
                    binary,
                    config.GPU_JOB_TIMEOUT_S,
                    job_name=f"{filepath} (validate)",
                )
            except ExecutionError as e:
                # A numerics failure makes the driver exit non-zero, so the
                # GPU service reports it as an execution failure. Re-classify
                # it from the driver's FAIL/failed lines; only true runtime
                # errors remain ExecutionError.
                text = str(e)
                if "FAIL " in text or "failed:" in text:
                    raise NumericsError(text) from e
                raise

            if not has_passed(stdout):
                raise NumericsError(
                    "The numerics verification failed. Please check your "
                    "implementation carefully and try again.\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )

            self.last_e2e_ms = parse_bench_e2e_ms(stdout)

            if self._stress_driver:
                await self._run_stability_stress(binary, filepath)
        except BaseException:
            # The caller only receives the path on success; a rejected
            # candidate must not leave its ~1 MB binary behind.
            binary.unlink(missing_ok=True)
            raise
        return binary

    async def measure_binary(self, binary_path: Path, runs: int) -> float:
        """Median end-to-end time over several process runs of one binary."""
        runs = max(1, int(runs))
        times = []
        for index in range(runs):
            stdout, _ = await run_gpu_executable(
                Path(binary_path),
                config.GPU_JOB_TIMEOUT_S,
                job_name=f"{binary_path} (remeasure {index + 1}/{runs})",
            )
            times.append(parse_bench_e2e_ms(stdout))
        return statistics.median(times)

    async def measure_source(self, source_path: Path, runs: int) -> float:
        """Compile a source file and return its median e2e over several runs."""
        binary = await compile_cu(
            self.test_code_path,
            source_path,
            self.sm_version,
            timeout=600,
            job_name=f"{source_path} (remeasure)",
        )
        try:
            return await self.measure_binary(Path(binary), runs)
        finally:
            Path(binary).unlink(missing_ok=True)

    async def _run_stability_stress(self, binary_path: Path, filepath: Path):
        """Run 1 + 16 repeated launches; judge execution faults only."""
        try:
            stdout, stderr = await run_gpu_executable(
                binary_path,
                120,
                job_name=f"{filepath} (stability)",
                env_vars={STRESS_ENV: "1"},
            )
        except ExecutionError as e:
            text = str(e)
            lower = text.lower()
            if "timeout" in lower or "timed out" in lower:
                raise StabilityError(
                    "STABILITY FAILURE UNDER REPEATED INVOCATION "
                    f"({STRESS_REPEATS} repeated launches): execution timed out "
                    "- a deadlock or hang on a later repeat."
                ) from e
            if STABILITY_FAIL in text:
                raise StabilityError(
                    "STABILITY FAILURE UNDER REPEATED INVOCATION "
                    f"({STRESS_REPEATS} repeated launches): "
                    f"{self._stability_line(text)}"
                ) from e
            # A nonzero exit that still produced verification output means all
            # 16 launches ran; the mismatch is the expected stateful-kernel
            # difference, not a stability fault.
            if any(m in text for m in ("failed:", "passed:", "FAIL ", "PASS ")):
                return
            raise StabilityError(
                "STABILITY FAILURE UNDER REPEATED INVOCATION "
                f"({STRESS_REPEATS} repeated launches): the process exited "
                "nonzero before producing any verification output (segfault/abort)."
            ) from e

        if STABILITY_FAIL in stdout or STABILITY_FAIL in stderr:
            raise StabilityError(
                "STABILITY FAILURE UNDER REPEATED INVOCATION "
                f"({STRESS_REPEATS} repeated launches): "
                f"{self._stability_line(stdout + stderr)}"
            )

    async def verification_is_vacuous(self, folder: Path) -> bool:
        """True when the harness accepts a kernel that writes no output.

        Some operators' outputs are naturally far below the driver's absolute
        tolerance (x / ||x|| over 1e8 elements is ~5e-4 against atol 1e-2), so
        ``allclose`` accepts an untouched zero buffer. On such an operator
        "passed" proves nothing and every measured speedup is suspect: a
        candidate that computes less still passes, and the commit gate then
        rewards it. The probe only detects this; it cannot repair the driver.
        """
        driver_code = self.test_code_path.read_text(
            encoding="utf-8", errors="replace"
        )
        probe = Path(folder) / "vacuity_probe.cu"
        probe.write_text(null_kernel_source(driver_code), encoding="utf-8")
        binary_path = None
        try:
            binary_path = await compile_cu(
                self.test_code_path,
                probe,
                self.sm_version,
                timeout=600,
                job_name=f"{probe} (vacuity probe)",
                inject_stress=False,
            )
            stdout, _ = await run_gpu_executable(
                Path(binary_path), config.GPU_JOB_TIMEOUT_S, job_name=f"{probe} (vacuity probe)"
            )
            return has_passed(stdout)
        except ExecutionError:
            # The driver rejected the empty kernel: verification has teeth.
            return False
        finally:
            probe.unlink(missing_ok=True)
            if binary_path:
                Path(binary_path).unlink(missing_ok=True)

    async def cold_restart_probe(self, binary_path: Path) -> bool | None:
        """Run one compiled binary in two independent fresh processes.

        True when both launches pass verification, False when any launch
        fails verification, and None when the probe itself could not run
        (missing binary, transport or launch infrastructure fault).
        """
        for index in range(1, 3):
            try:
                stdout, _ = await run_gpu_executable(
                    Path(binary_path),
                    config.GPU_JOB_TIMEOUT_S,
                    job_name=f"{binary_path} (cold restart {index}/2)",
                )
            except ExecutionError as exc:
                text = str(exc)
                if "FAIL " in text or "failed:" in text:
                    return False
                return None
            except Exception:
                return None
            if not has_passed(stdout):
                return False
        return True

    async def recomputes_on_repeat(self, code: str, folder: Path):
        """Whether a repeated call rewrites a poisoned output.

        True when the candidate recomputes on every call, False when it
        left the poison in place (it skips work when the arguments repeat),
        and None when the probe could not decide. A probe failure must never
        be reported as a pass.
        """
        driver_code = self.test_code_path.read_text(
            encoding="utf-8", errors="replace"
        )
        probe_driver, usable = inject_recompute_probe(driver_code)
        if not usable:
            return None
        folder = Path(folder)
        driver_path = folder / "recompute_probe_driver.cpp"
        kernel_path = folder / _RECOMPUTE_KERNEL
        binary_path = None
        try:
            driver_path.write_text(probe_driver, encoding="utf-8")
            kernel_path.write_text(code, encoding="utf-8")
            binary_path = await compile_cu(
                driver_path,
                kernel_path,
                self.sm_version,
                timeout=600,
                job_name=f"{kernel_path} (recompute probe)",
                inject_stress=False,
            )
            stdout, _ = await run_gpu_executable(
                Path(binary_path), config.GPU_JOB_TIMEOUT_S, job_name=f"{kernel_path} (recompute probe)"
            )
            return RECOMPUTE_FAIL not in stdout
        except ExecutionError as e:
            return False if RECOMPUTE_FAIL in str(e) else None
        except Exception:
            return None
        finally:
            driver_path.unlink(missing_ok=True)
            kernel_path.unlink(missing_ok=True)
            if binary_path:
                Path(binary_path).unlink(missing_ok=True)

    @staticmethod
    def _stability_line(text: str) -> str:
        for line in text.splitlines():
            if STABILITY_FAIL in line:
                return line.strip()
        return "repeated-launch execution fault"
