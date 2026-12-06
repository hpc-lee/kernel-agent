#!/usr/bin/env python3
"""Run knowledge-base Code Examples on the shared GPU service.

The compile check (docs/evidence/verify_code_examples.py) only proves that an
example is syntactically valid.  This runner appends a per-document driver
(``harnesses.py``) that allocates inputs, launches the example, compares the
result with a CPU reference, and prints ``RESULT: PASS/FAIL``.  The binary is
submitted through the shared GPU service (:2002), the same queue used by the
optimization experiments.

Only sm_86 examples are attempted.  sm_90+ documents cannot execute on the
A40 workers and stay at the static-review stage; incomplete fragments are not
executable by definition.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agents.knowledge import KnowledgeBase  # noqa: E402
from common import PRELUDE  # noqa: E402
from harnesses import HARNESSES  # noqa: E402

GPU_URL = "http://localhost:2002"
OUTPUT = ROOT / "docs/evidence/code_examples_runtime.jsonl"
LOG_DIR = Path("/tmp/ka_work/runtime_check")

# The compile verifier conservatively skipped any document whose target text
# mentions sm_90+, even when the example itself only uses sm_86 features.
# These were hand-checked to compile for sm_86 and are still executed.
SM86_ALLOWLIST = {
    "adaptive_block_sizing",
    "shared_memory_blocking",
    "cooperative_groups",
}


def code_of(doc) -> str:
    raw = doc.sections.get("Code Example") or ""
    raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*$", "", raw, flags=re.M)
    return raw.replace("```", "").strip()


def build_source(code: str, harness: str, name: str) -> str:
    return (
        PRELUDE
        + "\n// ===== knowledge-base Code Example (verbatim) =====\n"
        + code
        + "\n// ===== per-document runtime harness =====\n"
        + harness.replace("@NAME@", name)
        + "\n"
    )


def compile_source(source: str, stem: str) -> tuple[Path | None, str]:
    build = LOG_DIR / "build"
    build.mkdir(parents=True, exist_ok=True)
    src = build / f"{stem}.cu"
    exe = build / f"{stem}.bin"
    src.write_text(source, encoding="utf-8")
    proc = subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-arch=sm_86",
            "-O2",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    log = proc.stdout + proc.stderr
    (build / f"{stem}.log").write_text(log, encoding="utf-8")
    if proc.returncode != 0:
        return None, log
    return exe, log


def run_binary(exe: Path, timeout: float = 120) -> dict:
    with exe.open("rb") as f:
        data = f.read()
    resp = requests.post(
        f"{GPU_URL}/gpu/binary",
        files={"binary": (exe.name, data, "application/octet-stream")},
        data={"timeout": str(timeout)},
        timeout=timeout + 30,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma separated doc names")
    parser.add_argument("--status", default="compiled", help="statuses to run")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = [
        json.loads(line)
        for line in (ROOT / "docs/evidence/code_examples_verified.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    allowed = {s.strip() for s in args.status.split(",")}
    rows = [
        r
        for r in rows
        if r["status"] in allowed or r["name"] in SM86_ALLOWLIST
    ]
    if only:
        rows = [r for r in rows if r["name"] in only]

    kb = KnowledgeBase.load()
    results = []
    for row in sorted(rows, key=lambda r: (r["kind"], r["name"])):
        key = f"{row['kind']}:{row['name']}"
        harness = HARNESSES.get(key)
        if harness is None:
            results.append({**row, "runtime": "no_harness"})
            print(f"[skip] {key}: no harness")
            continue
        doc = (
            kb.strategy_doc(row["name"])
            if row["kind"] == "strategy"
            else kb.combination_doc(row["name"])
        )
        code = code_of(doc)
        stem = key.replace(":", "__")
        started = time.time()
        exe, clog = compile_source(build_source(code, harness, row["name"]), stem)
        if exe is None:
            results.append(
                {**row, "runtime": "compile_error", "compile_log": clog[-2000:]}
            )
            print(f"[compile_error] {key}")
            if not args.keep_going:
                break
            continue
        try:
            reply = run_binary(exe)
        except Exception as exc:  # noqa: BLE001 - report, do not abort batch
            results.append({**row, "runtime": "submit_error", "detail": str(exc)})
            print(f"[submit_error] {key}: {exc}")
            if not args.keep_going:
                break
            continue
        stdout = reply.get("stdout", "")
        stderr = reply.get("stderr", "")
        if isinstance(stdout, list):
            stdout = "\n".join(stdout)
        if isinstance(stderr, list):
            stderr = "\n".join(stderr)
        passed = reply.get("success", False) and "RESULT: PASS" in stdout
        status = "pass" if passed else "fail"
        results.append(
            {
                **row,
                "runtime": status,
                "success": reply.get("success", False),
                "stdout": stdout[-4000:],
                "stderr": stderr[-2000:],
                "message": str(reply.get("message", ""))[-2000:],
                "seconds": round(time.time() - started, 2),
            }
        )
        print(f"[{status}] {key}")
        if not passed:
            print(stdout[-1500:])
            if not args.keep_going:
                break

    existing = []
    if OUTPUT.exists():
        existing = [
            json.loads(line)
            for line in OUTPUT.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    done = {(r["kind"], r["name"]) for r in results}
    merged = [r for r in existing if (r["kind"], r["name"]) not in done]
    merged.extend(results)
    merged.sort(key=lambda r: (r["kind"], r["name"]))
    OUTPUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n",
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    for r in results:
        counts[r["runtime"]] = counts.get(r["runtime"], 0) + 1
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
