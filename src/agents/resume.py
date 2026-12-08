"""Resume state for one operator run.

The single ``state.json`` under the operator folder is the latest valid
checkpoint. It is written atomically (``state.json.tmp`` + ``os.replace``)
after initialization and at the end of every step. The runtime facts
(versions, logs, llm_requests) stay in their existing files; this module
carries only the decision state needed to continue the loop.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

__all__ = [
    "SCHEMA",
    "STATE_NAME",
    "ResumeError",
    "RunState",
    "save_state",
    "load_state",
    "verify_identity",
]

SCHEMA = 1
STATE_NAME = "state.json"


class ResumeError(RuntimeError):
    """The checkpoint cannot be used for this run."""


@dataclass(frozen=True)
class RunState:
    """Everything needed to continue an interrupted optimization loop."""

    schema: int
    operator_dir: str
    gpu_sm: str
    driver_sha: str
    ncu_driver_sha: Optional[str]
    seed_sha: str
    num_iterations: int
    commit_gate: float
    next_step: int
    version_count: int
    current_code_sha: str
    current_e2e: float
    initial_e2e: float
    technique_attempts: dict[str, int]
    technique_commits: dict[str, int]
    technique_fails: dict[str, int]
    bottleneck_attempts: dict[str, int]
    bottleneck_commits: dict[str, int]
    tried_on_version: tuple[str, ...]
    lessons: tuple[str, ...]
    last_technique: str
    last_bottleneck: str
    direction_failures: int
    vacuous: bool


def save_state(folder: Path, state: RunState) -> None:
    """Atomically write ``folder/state.json``."""
    path = Path(folder) / STATE_NAME
    tmp = path.with_name(path.name + ".tmp")
    payload = asdict(state)
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_state(folder: Path) -> RunState:
    """Read and parse ``folder/state.json``; never guesses on malformed data."""
    path = Path(folder) / STATE_NAME
    if not path.exists():
        raise ResumeError(f"no resume state at {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResumeError(f"cannot read resume state {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ResumeError(f"resume state {path} is not a JSON object")
    if payload.get("schema") != SCHEMA:
        raise ResumeError(
            f"resume state schema {payload.get('schema')!r} is not "
            f"supported (expected {SCHEMA})"
        )
    known = {field.name: field for field in fields(RunState)}
    missing = sorted(set(known) - set(payload))
    if missing:
        raise ResumeError(
            f"resume state {path} is missing fields: {', '.join(missing)}"
        )
    data = {name: payload[name] for name in known}
    for name in ("tried_on_version", "lessons"):
        value = data[name]
        if not isinstance(value, list):
            raise ResumeError(f"resume state field {name} must be a list")
        data[name] = tuple(str(item) for item in value)
    try:
        return RunState(**data)
    except (TypeError, ValueError) as exc:
        raise ResumeError(f"resume state {path} is invalid: {exc}") from exc


def verify_identity(
    state: RunState,
    *,
    operator_dir: str,
    gpu_sm: str,
    driver_sha: str,
    ncu_driver_sha: Optional[str],
    seed_sha: str,
    num_iterations: int,
    commit_gate: float,
) -> None:
    """Reject a checkpoint that belongs to a different run."""
    mismatches = []
    for name, saved, current in (
        ("operator_dir", state.operator_dir, operator_dir),
        ("gpu_sm", state.gpu_sm, gpu_sm),
        ("driver_sha", state.driver_sha, driver_sha),
        ("ncu_driver_sha", state.ncu_driver_sha, ncu_driver_sha),
        ("seed_sha", state.seed_sha, seed_sha),
        ("num_iterations", state.num_iterations, num_iterations),
        ("commit_gate", state.commit_gate, commit_gate),
    ):
        if saved != current:
            mismatches.append(f"{name}: saved={saved!r} current={current!r}")
    if mismatches:
        raise ResumeError(
            "resume state does not match this run: " + "; ".join(mismatches)
        )
