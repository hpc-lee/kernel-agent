#!/usr/bin/env python3
"""Load and validate the checked-in knowledge base.

This is a thin CLI over ``KnowledgeBase.load()``. Exit code 0 means every
section sequence, regex, mapping, and documented number is valid.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.knowledge import KnowledgeBase  # noqa: E402


def main() -> int:
    kb = KnowledgeBase.load()
    print(json.dumps(kb.stats(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
