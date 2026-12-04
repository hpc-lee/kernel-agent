"""16x stability-stress injection and eligibility checks.

The compile server wraps the driver's first ``launch_gpu_implementation``
call inside ``int main`` with a 16-iteration loop that only runs when
``KB_STABILITY_STRESS`` is set. The normal validation pass is unaffected
(the env var is unset), so stateful kernels are still compared against a
single-call golden. The stress pass checks execution faults only.

Idempotency is keyed on the marker comment, never on injected symbol names.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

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
    """Inject the 16x stress loop; returns (text, injected_or_already_present)."""
    if STRESS_MARKER in text:
        return text, True
    if STABILITY_FAIL in text:
        return text, False
    calls = _find_launch_calls(text)
    if not calls:
        return text, False

    # Wrap every call; replace back-to-front so earlier offsets stay valid.
    for start, end, statement in reversed(calls):
        snippet = _SNIPPET.replace("%LAUNCH%", statement)
        text = text[:start] + snippet + text[end:]

    includes = []
    for header in ("cstdlib", "cstdio", "cuda_runtime.h"):
        if not re.search(rf"#\s*include\s*[<\"]{re.escape(header)}[>\"]", text):
            includes.append(f"#include <{header}>")
    prefix = "\n".join(includes) + "\n" if includes else ""

    return prefix + text, True
