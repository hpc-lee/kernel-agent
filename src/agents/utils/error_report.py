"""Extract the actionable part of compile / runtime / numerics failures.

Rules derived from the real outputs of the shared services:

1. Numerics: the driver emits structured ``FAIL <key> ...`` lines plus a
   ``failed: P/M checks`` summary. Keep those, drop the driver preamble,
   ``passed`` lines and ``BENCH_LINE`` records.
2. CUDA runtime: start at the first line matching CUDA error / illegal memory
   access / cudaError / timeout and keep the tail; compilation noise cannot
   explain a runtime failure.
3. Lint/compile/link: start at the first ``error:`` / ``fatal error`` /
   ``undefined reference`` line. Keep cascaded errors, drop build progress,
   warnings, include stacks, ``note:`` lines and make bookkeeping, and stop at
   the final make/ninja summary.
4. If no marker is found, return the tail instead of the whole log. Every
   report is capped (120 lines, 400 chars/line) so the repair prompt stays
   focused.
"""
import re

__all__ = ["extract_error_report"]

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_NUMERICS = re.compile(r"^\s*(FAIL\s|failed:\s)", re.I)
_RUNTIME = re.compile(
    r"(CUDA error|illegal memory access|an illegal memory access|"
    r"cudaError|device-side assert|launch failed|timeout|"
    r"Exec format error|out of memory|terminate called after throwing)",
    re.I,
)
_COMPILE = re.compile(
    r"(\berror\b|undefined reference|fatal error|ld returned)", re.I
)
_STOP = re.compile(r"(make(\[\d+\])?:\s*\*\*\*|ninja: build stopped)", re.I)
_NOISE = [
    re.compile(r"^\[\s*\d+%\]"),
    re.compile(
        r"^(Building|Built target|Scanning dependencies|Consolidate compiler|"
        r"Linking|make(\[\d+\])?:|ninja:|cmake|-- )"
    ),
    re.compile(r"^(In file included from|required from|in instantiation of)"),
    re.compile(r"^\s*(note|warning):", re.I),
    re.compile(r"^\s*[\^~|]+$"),
    re.compile(r"^\s*frame #\d+:"),
    re.compile(r"^Exception raised from"),
    re.compile(
        r"^(For debugging|Compile with|CUDA kernel errors might be "
        r"asynchronously reported)"
    ),
]
_MAX_LINES = 120
_MAX_LINE_CHARS = 400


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


def _format(lines: list[str], max_lines: int = _MAX_LINES) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        line = line[:_MAX_LINE_CHARS]
        if _is_noise(line):
            continue
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
        if len(out) >= max_lines:
            out.append("... (truncated)")
            break
    return "\n".join(out).strip()


def _numeric_report(lines: list[str]) -> str:
    fails = [line for line in lines if _NUMERICS.search(line) and line.strip()]
    # Keep a bounded, deduplicated view of the failing checks.
    unique: list[str] = []
    seen: set[str] = set()
    for line in fails:
        if line not in seen:
            seen.add(line)
            unique.append(line)
    if len(unique) > 30:
        unique = unique[:20] + [f"... ({len(unique) - 25} more FAIL lines)"] + unique[-5:]
    return _format(unique)


def extract_error_report(error, max_lines: int = _MAX_LINES) -> str:
    """Return the focused, actionable error report for the repair prompt."""
    lines = _clean_lines(error)

    numeric = _numeric_report(lines)
    if numeric:
        return numeric

    runtime_start = None
    compile_start = None
    for i, line in enumerate(lines):
        if runtime_start is None and _RUNTIME.search(line):
            runtime_start = i
        if compile_start is None and _COMPILE.search(line):
            compile_start = i

    if runtime_start is not None and (
        compile_start is None or runtime_start < compile_start
    ):
        return _format(lines[runtime_start:], max_lines)

    if compile_start is not None:
        kept = []
        for line in lines[compile_start:]:
            kept.append(line)
            if _STOP.search(line):
                break
        return _format(kept, max_lines)

    # No marker: keep the tail, which is where make/nvcc usually leaves the
    # actual failure.
    return _format(lines[-80:], max_lines)
