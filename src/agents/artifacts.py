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
from datetime import datetime
from pathlib import Path

from loguru import logger

__all__ = [
    "now_str",
    "append_jsonl",
    "log_step",
    "log_check",
    "log_error",
    "log_early_stop",
    "log_version",
    "commit_version",
    "write_current",
    "write_step_input",
    "save_proposal",
]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def flat_shapes(shapes) -> dict | None:
    """Shape key -> e2e_ms, for per-row artifacts.

    The driver's BENCH_LINE payload also carries params/bytes/ncu_argv;
    those belong to the driver output, not the version history, and
    repeating them on every measured row bloats the logs.
    """
    if shapes is None:
        return None
    flat = {}
    for key, payload in shapes.items():
        value = payload.get("e2e_ms") if isinstance(payload, dict) else payload
        try:
            flat[str(key)] = round(float(value), 6)
        except (TypeError, ValueError):
            continue
    return flat


def log_step(
    folder: Path,
    *,
    step: int,
    bottleneck,
    technique,
    success: bool,
    e2e_ms,
    message: str,
    retry=None,
    retry_max=None,
    verified: bool | None = True,
    gate=None,
    base_kernel_ms=None,
    shapes=None,
) -> None:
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
            "e2e_ms": e2e_ms,
            # Only a measured row has a verification verdict; null there
            # means the vacuity probe did not run or failed (unknown).
            "verified": verified if e2e_ms is not None else None,
            # C9: the gate behind a row, so a later analysis does not have to
            # reconstruct it. The harness hashes live once in harness.json;
            # per-version copies made every row 130+ bytes heavier for no
            # extra information.
            "gate": gate,
            # kernel-only duration of the pre-step code (NCU); the candidate
            # itself is not re-profiled just to fill this column.
            "base_kernel_ms": base_kernel_ms,
            "shapes": flat_shapes(shapes),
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
) -> None:
    """Persist raw and cleaned failure text for extraction analysis.

    This is diagnostics-only: a write failure must not mask the original
    error, so failures here are logged as warnings.
    """
    folder = Path(folder)
    try:
        error_dir = folder / "errors"
        error_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
                "raw_path": str(raw_path.relative_to(folder)),
                "report_path": str(report_path.relative_to(folder)),
                "code_path": (
                    str(code_path.relative_to(folder)) if code_path else None
                ),
            },
        )
    except Exception as exc:
        logger.warning(f"failed to write error event under {folder}: {exc}")


def log_early_stop(
    folder: Path,
    *,
    step: int,
    stop: bool,
    confidence: str,
    resource: str,
    reason: str,
    skipped: str = "",
    model_stop: bool = False,
    deferred: bool = False,
) -> None:
    """Record every early-stop decision, including skipped checks.

    The decision used to live only in run.log, which made it impossible to
    audit after the fact whether a stop was premature.
    """
    append_jsonl(
        Path(folder) / "optimization_log.jsonl",
        {
            "time": now_str(),
            "step": step,
            "event": "early_stop",
            "stop": stop,
            "model_stop": model_stop,
            "confidence": confidence,
            "resource": resource,
            "reason": reason,
            "skipped": skipped,
            "deferred": deferred,
            # Kept for readers that filter measured rows on this key.
            "e2e_ms": None,
        },
    )


def log_version(
    folder: Path,
    *,
    step: int,
    version: int,
    bottleneck,
    technique,
    e2e_ms,
    message: str,
    verified: bool | None = True,
    gate=None,
    shapes=None,
) -> None:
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
            "verified": verified,
            "gate": gate,
            "shapes": flat_shapes(shapes),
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
    verified: bool | None = True,
    gate=None,
    shapes=None,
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
        verified=verified,
        gate=gate,
        shapes=shapes,
    )
    return target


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
            "time": datetime.now().isoformat(),
            "kind": kind,
            "model": model,
            **payload,
        },
    )
