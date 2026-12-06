#!/usr/bin/env python3
"""Compile-check the knowledge-base Code Examples on a local toolkit.

Each document's Code Example is a snippet, not necessarily a complete
translation unit.  This script records three states:

* ``arch_skipped`` -- the document targets sm_90+; it now carries an upstream
  open-source reference instead of local code and cannot be compiled on the
  local nvcc (11.8, sm_86).
* ``fragment``     -- the example contains ``...``/omitted/conceptual markers;
  it is intentionally incomplete and is not compiled.
* ``compiled`` / ``compile_error`` -- the example was compiled as one CUDA
  translation unit with the common headers below.

Compile errors are classified by whether nvcc reports only missing
identifiers (the snippet expects surrounding context) or a real syntax/API
error.  The raw log is kept in ``docs/evidence/code_examples_compile.log``.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.knowledge import KnowledgeBase, _parse_sections  # noqa: E402

OUTPUT = ROOT / "docs/evidence/code_examples_verified.jsonl"
LOG = ROOT / "docs/evidence/code_examples_compile.log"
INCLUDES = """\
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <cuda/pipeline>
#include <cuda/barrier>
#include <mma.h>
#include <cooperative_groups.h>
"""
FRAGMENT = re.compile(
    r"\.\.\.|omitted|placeholder|pseudocode|conceptual|skeleton", re.I
)
GATED = re.compile(r"sm_(9\d|10\d|12\d)", re.I)


def code_of(doc) -> str:
    raw = doc.sections.get("Code Example") or ""
    raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*$", "", raw, flags=re.M)
    raw = raw.replace("```", "")
    return raw.strip()


def classify_errors(stderr: str) -> tuple[bool, list[str]]:
    """Return (only_missing_identifiers, first_error_lines)."""
    lines = [line for line in stderr.splitlines() if "error:" in line]
    if not lines:
        return False, []
    missing = True
    for line in lines:
        lowered = line.lower()
        if "is undefined" not in lowered and "was not declared" not in lowered:
            missing = False
            break
    return missing, lines[:6]


def main() -> int:
    kb = KnowledgeBase.load()
    rows = []
    log_parts = []
    for kind, docs in (
        ("strategy", kb._strategy_docs),
        ("combination", kb._combinations),
    ):
        for name, doc in sorted(docs.items()):
            code = code_of(doc)
            if not code:
                rows.append(
                    {
                        "kind": kind,
                        "name": name,
                        "target_arch": doc.target_arch,
                        "status": "no_code",
                    }
                )
                continue
            base = {
                "kind": kind,
                "name": name,
                "target_arch": doc.target_arch,
                "lines": len(code.splitlines()),
            }
            if GATED.search(doc.target_arch):
                rows.append({**base, "status": "arch_skipped"})
                continue
            if FRAGMENT.search(code):
                rows.append({**base, "status": "fragment"})
                continue

            with tempfile.TemporaryDirectory(prefix="ka_codecheck_") as tmp:
                src = Path(tmp) / "example.cu"
                obj = Path(tmp) / "example.o"
                src.write_text(INCLUDES + code + "\n", encoding="utf-8")
                proc = subprocess.run(
                    [
                        "nvcc",
                        "-std=c++17",
                        "-arch=sm_86",
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            stderr = proc.stderr
            only_missing, errors = classify_errors(stderr)
            if proc.returncode == 0:
                status = "compiled"
            elif only_missing:
                # The snippet expects a surrounding driver/kernel context.
                status = "snippet"
            else:
                status = "compile_error"
            row = {
                **base,
                "status": status,
                "only_missing_identifiers": only_missing,
                "errors": errors,
            }
            rows.append(row)
            if proc.returncode != 0:
                log_parts.append(
                    f"===== {kind}/{name} ({doc.target_arch}) =====\n"
                    f"{stderr}\n"
                )

    OUTPUT.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    LOG.write_text("\n".join(log_parts), encoding="utf-8")

    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"wrote {OUTPUT}")
    print(f"wrote {LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
