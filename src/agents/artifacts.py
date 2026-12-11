"""Artifact persistence for one operator folder.

Keeps the existing on-disk schema: V{n}/init.cu, versions.jsonl,
optimization_log.jsonl, proposals/*.jsonl. Full LLM
request / reasoning / response texts are written by llm.py under
llm_requests/, llm_reasonings/, llm_responses/, with llm_calls.jsonl as the
per-call index, token summary, and latency record. check_stats.jsonl records
per-stage lint/evaluate success rate and elapsed time. error_events.jsonl and
errors/ retain the raw failure text, the cleaned report sent to the LLM, and
the failing candidate for later extraction analysis.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from loguru import logger

BEIJING_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")

__all__ = [
    "BEIJING_TZ",
    "now",
    "now_str",
    "append_jsonl",
    "log_step",
    "log_check",
    "log_error",
    "log_version",
    "save_attempt_code",
    "commit_version",
    "write_current",
    "write_step_input",
    "save_proposal",
]


def now() -> datetime:
    """Beijing wall-clock time, independent of the host timezone."""
    return datetime.now(BEIJING_TZ)


def now_str() -> str:
    return now().strftime("%Y-%m-%d %H:%M:%S")


def append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_step(
    folder: Path,
    *,
    step: int,
    bottleneck,
    technique,
    success: bool,
    message: str,
    retry=None,
    retry_max=None,
    outcome: str = "",
    failure_kind: str = "",
) -> None:
    """Append one optimization_log row (process fields only).

    Timings are deliberately not recorded here: they belong to committed
    versions only, in versions.jsonl (see ``log_version``).  Read that file
    for e2e/kernel/non-kernel times.
    """
    append_jsonl(
        Path(folder) / "optimization_log.jsonl",
        {
            "time": now_str(),
            "step": step,
            "retry": retry,
            "retry_max": retry_max,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": success,
            "outcome": outcome,
            "failure_kind": failure_kind,
            "message": message,
        },
    )


def log_check(
    folder: Path,
    *,
    step: int,
    attempt: int,
    stage: str,
    success: bool,
    elapsed_s: float,
    error_type: str | None = None,
) -> None:
    append_jsonl(
        Path(folder) / "check_stats.jsonl",
        {
            "time": now_str(),
            "step": step,
            "attempt": attempt,
            "stage": stage,
            "success": success,
            "elapsed_s": round(elapsed_s, 3),
            "error_type": error_type,
        },
    )


def log_error(
    folder: Path,
    *,
    step: int,
    attempt: int | None,
    stage: str,
    error_kind: str,
    error_type: str,
    raw_error: str,
    report: str,
    code: str | None = None,
    reason: str | None = None,
    full_error: str | None = None,
) -> None:
    """Persist raw and cleaned failure text for extraction analysis.

    This is diagnostics-only: a write failure must not mask the original
    error, so failures here are logged as warnings.
    """
    folder = Path(folder)
    try:
        error_dir = folder / "errors"
        error_dir.mkdir(parents=True, exist_ok=True)
        stamp = now().strftime("%Y%m%d_%H%M%S_%f")
        base = f"{stamp}_step{step}_{stage}"
        if attempt is not None:
            base += f"_attempt{attempt}"

        raw_path = error_dir / f"{base}_raw.txt"
        report_path = error_dir / f"{base}_report.txt"
        raw_path.write_text(raw_error or "", encoding="utf-8")
        report_path.write_text(report or "", encoding="utf-8")

        code_path = None
        if code is not None:
            code_path = error_dir / f"{base}_code.cu"
            code_path.write_text(code, encoding="utf-8")

        full_path = None
        if full_error:
            full_path = error_dir / f"{base}_full.txt"
            full_path.write_text(full_error, encoding="utf-8")

        append_jsonl(
            folder / "error_events.jsonl",
            {
                "time": now_str(),
                "step": step,
                "attempt": attempt,
                "stage": stage,
                "error_kind": error_kind,
                "error_type": error_type,
                "reason": reason,
                "raw_chars": len(raw_error or ""),
                "report_chars": len(report or ""),
                "full_chars": len(full_error or ""),
                "raw_path": str(raw_path.relative_to(folder)),
                "report_path": str(report_path.relative_to(folder)),
                "code_path": (
                    str(code_path.relative_to(folder)) if code_path else None
                ),
                "full_path": (
                    str(full_path.relative_to(folder)) if full_path else None
                ),
            },
        )
    except Exception as exc:
        logger.warning(f"failed to write error event under {folder}: {exc}")


def log_version(
    folder: Path,
    *,
    step: int,
    version: int,
    bottleneck,
    technique,
    e2e_ms,
    message: str,
    kernel_ms=None,
    non_kernel_ms=None,
) -> None:
    """Append one versions row; the only artifact carrying timings.

    ``e2e_ms`` is the committed candidate's end-to-end time.
    ``kernel_ms`` (sum of NCU durations) and ``non_kernel_ms`` (e2e minus
    kernel) describe the incumbent code profiled at the step start: only the
    step-start code is profiled with NCU, the candidate is measured e2e only,
    so these are NOT candidate kernel times.  They are null whenever NCU data
    is unavailable (never 0 or an estimate).
    """
    append_jsonl(
        Path(folder) / "versions.jsonl",
        {
            "time": now_str(),
            "step": step,
            "version": version,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": True,
            "e2e_ms": e2e_ms,
            "kernel_ms": kernel_ms,
            "non_kernel_ms": non_kernel_ms,
            "message": message,
        },
    )


def commit_version(
    folder: Path,
    *,
    step: int,
    version: int,
    code: str,
    e2e_ms,
    bottleneck=None,
    technique=None,
    message: str = "",
    kernel_ms=None,
    non_kernel_ms=None,
) -> Path:
    vdir = Path(folder) / f"V{version}"
    vdir.mkdir(parents=True, exist_ok=True)
    target = vdir / "init.cu"
    target.write_text(code, encoding="utf-8")
    log_version(
        folder,
        step=step,
        version=version,
        bottleneck=bottleneck,
        technique=technique,
        e2e_ms=e2e_ms,
        message=message,
        kernel_ms=kernel_ms,
        non_kernel_ms=non_kernel_ms,
    )
    return target


def save_attempt_code(
    folder: Path, step: int, technique: str, code: str
) -> str:
    """Snapshot one validated candidate; return its folder-relative path."""
    safe = re.sub(r"[^A-Za-z0-9]", "_", technique or "unknown")
    directory = Path(folder) / "attempts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step{step}_{safe}.cu"
    path.write_text(code, encoding="utf-8")
    return str(path.relative_to(folder))


def write_current(folder: Path, code: str) -> Path:
    path = Path(folder) / "current.cu"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def write_step_input(folder: Path, code: str) -> Path:
    path = Path(folder) / "step_input.cu"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def save_proposal(folder: Path, kind: str, payload: dict, model: str) -> None:
    append_jsonl(
        Path(folder) / "proposals" / f"{kind}.jsonl",
        {
            "time": now().isoformat(timespec="seconds"),
            "kind": kind,
            "model": model,
            **payload,
        },
    )
