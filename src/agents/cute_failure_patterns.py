"""Load the version-independent CuTe failure-pattern library."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PATTERNS_PATH = (
    Path(__file__).resolve().parents[2]
    / "knowledge_base"
    / "cute_failure_patterns.md"
)
_HEADING = re.compile(r"^###\s+(\d+)\.\s+(.+?)\s*$", re.M)
_FIELD = re.compile(
    r"^-\s+(Match|Cause|Fix|Evidence|Kind):\s*(.+?)\s*$", re.M
)


@dataclass(frozen=True)
class Pattern:
    number: int
    symptom: str
    match: str
    cause: str
    fix: str
    evidence: str
    kind: str = ""


def _parse(text: str) -> list[Pattern]:
    headings = list(_HEADING.finditer(text or ""))
    entries = []
    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(text)
        )
        fields = {
            match.group(1).lower(): match.group(2).strip()
            for match in _FIELD.finditer(text[heading.end() : end])
        }
        if not fields.get("match"):
            continue
        entries.append(
            Pattern(
                number=int(heading.group(1)),
                symptom=heading.group(2).strip(),
                match=fields["match"],
                cause=fields.get("cause", ""),
                fix=fields.get("fix", ""),
                evidence=fields.get("evidence", ""),
                kind=fields.get("kind", "").strip().lower(),
            )
        )
    return entries


def load(error_text: str, kind: str | None = None) -> list[Pattern]:
    """Patterns whose ``Match`` regex hits ``error_text``.

    ``kind`` (for example ``"compile"`` or ``"runtime"``) filters entries
    carrying a ``Kind``; text matching alone is not enough to tell a
    compile error from a runtime race.
    """
    text = error_text or ""
    if not text.strip():
        return []
    try:
        raw = PATTERNS_PATH.read_text(encoding="utf-8")
    except OSError:
        return []
    found = []
    for entry in _parse(raw):
        if entry.kind and kind and entry.kind != kind:
            continue
        try:
            if re.search(entry.match, text, re.I | re.M):
                found.append(entry)
        except re.error:
            continue
    return found


def render(entries: list[Pattern], limit: int = 2) -> str:
    """Format at most ``limit`` patterns for the repair prompt."""
    lines = []
    for entry in entries[:limit]:
        lines.append(f"[{entry.number}] {entry.symptom}")
        lines.append(f"Cause: {entry.cause}")
        lines.append(f"Fix: {entry.fix}")
        lines.append(f"Evidence: {entry.evidence}")
    return "\n".join(lines)
