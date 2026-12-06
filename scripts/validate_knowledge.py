#!/usr/bin/env python3
"""Load and validate the checked-in knowledge base.

This is a thin CLI over ``KnowledgeBase.load()`` plus the cross-document
checks that do not belong in the in-memory loader: the audit document's
headline counts must match the files on disk. Exit code 0 means every count,
section sequence, regex, mapping, and documented number is valid.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.knowledge import KnowledgeBase  # noqa: E402

AUDIT_PATH = ROOT / "knowledge_base_audit.md"

# The audit's "2026-12-06 落地" paragraph is the current stated inventory.
AUDIT_COUNTS = {
    "bottlenecks": (r"(\d+)\s*个瓶颈", "个瓶颈"),
    "unique_techniques": (r"(\d+)\s*个唯一技术", "个唯一技术"),
    "optimizations": (r"(\d+)\s*条单技术引用", "条单技术引用"),
    "combination_refs": (r"(\d+)\s*条组合引用", "条组合引用"),
}


def audit_count_errors(stats: dict, text: str) -> list[str]:
    """Compare the audit document's stated counts with the loaded files."""
    errors = []
    for key, (pattern, label) in AUDIT_COUNTS.items():
        match = re.search(pattern, text)
        if not match:
            errors.append(f"audit is missing a '{label}' count")
        elif int(match.group(1)) != stats.get(key):
            errors.append(
                f"audit says {match.group(1)} {label}, files have "
                f"{stats.get(key)}"
            )
    return errors


def main() -> int:
    kb = KnowledgeBase.load()
    stats = kb.stats()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    errors = []
    if AUDIT_PATH.exists():
        errors = audit_count_errors(
            stats, AUDIT_PATH.read_text(encoding="utf-8")
        )
    else:
        errors.append(f"missing {AUDIT_PATH}")
    if errors:
        print("Knowledge-base consistency errors:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
