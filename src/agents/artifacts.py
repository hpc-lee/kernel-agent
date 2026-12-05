"""Artifact persistence for one operator folder.

Keeps the existing on-disk schema: V{n}/init.cu, versions.jsonl,
optimization_log.jsonl, selection_history.txt, proposals/*.jsonl. Full LLM
request / reasoning / response texts are written by llm.py under
llm_requests/, llm_reasonings/, llm_responses/, with llm_calls.jsonl as the
per-call index, token summary, and latency record. check_stats.jsonl records
per-stage lint/evaluate success rate and elapsed time.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

__all__ = [
    "now_str",
    "append_jsonl",
    "log_step",
    "log_check",
    "log_version",
    "record_selection",
    "load_selection_history",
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


def log_version(
    folder: Path,
    *,
    step: int,
    version: int,
    bottleneck,
    technique,
    e2e_ms,
    message: str,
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
            "message": message,
        },
    )


def record_selection(folder: Path, entry: str) -> None:
    path = Path(folder) / "selection_history.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(entry + "\n")


def load_selection_history(folder: Path) -> list[str]:
    path = Path(folder) / "selection_history.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").splitlines()
    return []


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
