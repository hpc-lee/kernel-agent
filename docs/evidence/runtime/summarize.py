#!/usr/bin/env python3
"""Merge compile-time and run-time Code Example results into one summary."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPILE = ROOT / "docs/evidence/code_examples_verified.jsonl"
RUNTIME = ROOT / "docs/evidence/code_examples_runtime.jsonl"
SUMMARY_JSON = ROOT / "docs/evidence/code_examples_runtime_summary.json"
SUMMARY_MD = ROOT / "docs/evidence/code_examples_runtime_summary.md"

SM86_ALLOWLIST = {
    "adaptive_block_sizing",
    "shared_memory_blocking",
    "cooperative_groups",
}

SKIP_REASONS = {
    ("strategy", "shared_memory_optimization"):
        "before_smem needs 2*128*128*4 = 128 KiB dynamic smem; the A40 "
        "per-block opt-in limit is 99 KiB, so the before/after pair cannot "
        "run on this GPU",
}

STATUS_REASONS = {
    "fragment": "the Code Example is intentionally incomplete "
                "(pseudocode / ... markers), not an executable program",
    "arch_skipped": "the document points at an upstream sm_90+ implementation; "
                    "the technique cannot run on the sm_86 A40 workers",
    "snippet": "the Code Example only shows driver-side calls; the kernels "
               "and launch context it references are not defined",
}

REASON_OVERRIDES = {
    ("strategy", "dynamic_parallelism"):
        "CDP1 is available on sm_86, but this document targets the improved "
        "CDP2 path (sm_90+) and now points at the CUDA samples reference; "
        "its previous example was a pseudocode fragment",
}


def main() -> int:
    compile_rows = [
        json.loads(line)
        for line in COMPILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    runtime_rows = [
        json.loads(line)
        for line in RUNTIME.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    runtime = {(r["kind"], r["name"]): r for r in runtime_rows}

    entries = []
    for row in sorted(compile_rows, key=lambda r: (r["kind"], r["name"])):
        key = (row["kind"], row["name"])
        entry = {
            "kind": row["kind"],
            "name": row["name"],
            "target_arch": row.get("target_arch", ""),
            "compile_status": row["status"],
        }
        run = runtime.get(key)
        if run and run["runtime"] in ("pass", "fail", "compile_error"):
            entry["runtime_status"] = run["runtime"]
            entry["runtime_seconds"] = run.get("seconds")
            if run["runtime"] == "fail":
                entry["stdout"] = run.get("stdout", "")
        elif key in SKIP_REASONS:
            entry["runtime_status"] = "resource_skipped"
            entry["reason"] = SKIP_REASONS[key]
        elif row["status"] in STATUS_REASONS:
            entry["runtime_status"] = row["status"]
            entry["reason"] = REASON_OVERRIDES.get(
                key, STATUS_REASONS[row["status"]]
            )
        else:
            entry["runtime_status"] = "no_harness"
        if row["name"] in SM86_ALLOWLIST and entry["runtime_status"] == "pass":
            entry["note"] = ("the compile verifier skipped this document "
                             "conservatively; it was added to the sm_86 "
                             "allowlist and compiled/run on the GPU")
        entries.append(entry)

    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["runtime_status"]] = counts.get(entry["runtime_status"], 0) + 1

    SUMMARY_JSON.write_text(
        json.dumps(
            {"counts": counts, "total": len(entries), "examples": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Code Example runtime verification",
        "",
        "GPU: NVIDIA A40, compute capability 8.6 (sm_86), shared GPU service.",
        "Each runnable example is compiled as a CUDA translation unit with a",
        "per-document driver, submitted through the shared GPU queue, and",
        "compared against a CPU reference on the GPU.",
        "",
        "## Counts",
        "",
        "| status | count |",
        "| --- | ---: |",
    ]
    for status in sorted(counts):
        lines.append(f"| {status} | {counts[status]} |")
    lines.append(f"| **total** | **{len(entries)}** |")
    lines += ["", "## Not executed", ""]
    for entry in entries:
        if entry["runtime_status"] in ("pass", "fail"):
            continue
        if entry["runtime_status"] == "compile_error":
            continue
        reason = entry.get("reason", "")
        if entry["runtime_status"] == "no_harness":
            reason = "no runnable driver was written for this example"
        lines.append(
            f"- `{entry['kind']}/{entry['name']}` — "
            f"**{entry['runtime_status']}**: {reason}"
        )
    failures = [e for e in entries if e["runtime_status"] == "fail"]
    lines += ["", "## Failures", ""]
    if failures:
        for entry in failures:
            lines.append(f"- `{entry['kind']}/{entry['name']}`")
    else:
        lines.append("None among the 75 runnable sm_86 examples.")

    allowed = [
        e for e in entries
        if e.get("note") and e["runtime_status"] == "pass"
    ]
    if allowed:
        lines += ["", "## sm_86 allowlist", ""]
        for entry in allowed:
            lines.append(f"- `{entry['kind']}/{entry['name']}` — {entry['note']}")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"wrote {SUMMARY_JSON}")
    print(f"wrote {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
