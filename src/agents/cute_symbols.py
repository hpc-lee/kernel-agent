"""Extract the CuTe symbols implicated by a compiler diagnostic."""
from __future__ import annotations

import re
from dataclasses import dataclass

_MAX_SYMBOLS = 6
_MAX_ASSERTIONS = 6

_PATTERNS = (
    re.compile(
        r'no instance of overloaded function "cute::([A-Za-z_]\w*)"'
    ),
    re.compile(r'identifier "([^"]+)" is undefined'),
    re.compile(
        r'class template "cute::([A-Za-z_]\w*)" is missing'
    ),
    re.compile(
        r'argument list for class template "cute::([A-Za-z_]\w*)" '
        r"is missing"
    ),
)
_ASSERTION = re.compile(r'static assertion failed with "([^"]+)"')


@dataclass(frozen=True)
class Extraction:
    """Symbols in diagnostic order, plus static-assertion messages."""

    symbols: tuple[str, ...]
    assertions: tuple[str, ...]


def _clean(name: str) -> str:
    return name.split("::")[-1].strip()


def extract(error_text: str) -> Extraction:
    """Parse the supported nvcc diagnostics; de-duplicate, keep order."""
    text = error_text or ""
    hits = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(text):
            name = _clean(match.group(1))
            if name:
                hits.append((match.start(), name))
    hits.sort(key=lambda item: item[0])
    symbols = []
    for _, name in hits:
        if name not in symbols:
            symbols.append(name)
        if len(symbols) >= _MAX_SYMBOLS:
            break
    assertions = []
    for match in _ASSERTION.finditer(text):
        message = match.group(1).strip()
        if message and message not in assertions:
            assertions.append(message)
        if len(assertions) >= _MAX_ASSERTIONS:
            break
    return Extraction(tuple(symbols), tuple(assertions))
