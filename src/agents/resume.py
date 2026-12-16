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
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

from ..config import config

__all__ = [
    "SCHEMA",
    "STATE_NAME",
    "ResumeError",
    "RunState",
    "save_state",
    "load_state",
    "verify_identity",
    "replay_history",
]

SCHEMA = 1
STATE_NAME = "state.json"


class ResumeError(RuntimeError):
    """The checkpoint cannot be used for this run."""


@dataclass(frozen=True)
class RunState:
    """What state.json needs; the learning history is replayed from logs."""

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
    vacuous: bool
    ncu_failures: int
    ncu_deterministic_failures: int
    attempts: dict
    backups: list = field(default_factory=list)
    stale_bottlenecks: list = field(default_factory=list)
    continuation: dict = field(default_factory=dict)
    stale_rounds: int = 0
    stale_round_diagnoses: list = field(default_factory=list)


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
    # Optional for backward compatibility: a state.json without the NCU
    # counters resumes from zero counts instead of being rejected.
    optional = {
        "ncu_failures",
        "ncu_deterministic_failures",
        "attempts",
        "backups",
        "stale_bottlenecks",
        "continuation",
        "stale_rounds",
        "stale_round_diagnoses",
    }
    missing = sorted(set(known) - set(payload) - optional)
    if missing:
        raise ResumeError(
            f"resume state {path} is missing fields: {', '.join(missing)}"
        )
    data = {name: payload[name] for name in known if name in payload}
    data.setdefault("ncu_failures", 0)
    data.setdefault("ncu_deterministic_failures", 0)
    data.setdefault("attempts", {})
    data.setdefault("backups", [])
    data.setdefault("stale_bottlenecks", [])
    data.setdefault("continuation", {})
    data.setdefault("stale_rounds", 0)
    data.setdefault("stale_round_diagnoses", [])
    try:
        return RunState(**data)
    except (TypeError, ValueError) as exc:
        raise ResumeError(f"resume state {path} is invalid: {exc}") from exc


def _replay_lesson(step: int, technique: str, message: str) -> str:
    text = message.strip()
    prefix = f"step {step}:"
    if text.startswith(prefix):
        text = text[len(prefix):].strip()
    return f"step {step} {technique}: {text}"[:400]


def _is_service_or_llm(message: str) -> bool:
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in ("network / service", "service", "llm", "budget")
    )


def replay_history(folder: Path) -> dict:
    """Rebuild the prompt-facing statistics from optimization_log.jsonl.

    Only the decision checkpoint lives in state.json; the per-step history is
    already in the log. Rows are grouped by step because one step can emit
    both an error row and a terminal row.
    """
    path = Path(folder) / "optimization_log.jsonl"
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError):
        rows = []

    steps: dict[int, list[dict]] = {}
    for row in rows:
        step = row.get("step")
        if isinstance(step, int) and step >= 1:
            steps.setdefault(step, []).append(row)

    version_by_step = {}
    try:
        version_rows = [
            json.loads(line)
            for line in (Path(folder) / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    except (OSError, ValueError):
        version_rows = []
    for row in version_rows:
        step = row.get("step")
        version = row.get("version")
        if isinstance(step, int) and isinstance(version, int):
            version_by_step[step] = version

    stats = {
        "technique_attempts": {},
        "technique_commits": {},
        "technique_uncommitted": {},
        "technique_streak_base": {},
        "technique_fails": {},
        "bottleneck_attempts": {},
        "bottleneck_commits": {},
        "bottleneck_uncommitted": {},
        "bottleneck_streak_base": {},
        "tried_on_version": set(),
        "version_attempts": {},
        "stale_bottlenecks": [],
        "lessons": [],
        "last_technique": None,
        "last_bottleneck": None,
        "direction_failures": 0,
    }
    last_commit_step = 0
    successes: list[tuple[int, str]] = []
    for step in sorted(steps):
        group = steps[step]
        outcome = next(
            (
                row.get("outcome")
                for row in reversed(group)
                if row.get("outcome")
            ),
            "",
        )
        failure_kind = next(
            (
                row.get("failure_kind")
                for row in reversed(group)
                if row.get("failure_kind")
            ),
            "",
        )
        if outcome:
            success = outcome in ("committed", "no_commit")
            committed = outcome == "committed"
        else:
            # Rows without a structured outcome fall back to prose.
            success = any(row.get("success") for row in group)
            committed = "committed V" in str(group[-1].get("message") or "")
        technique = next(
            (row.get("technique") for row in group if row.get("technique")),
            "",
        )
        bottleneck = next(
            (row.get("bottleneck") for row in group if row.get("bottleneck")),
            "",
        )
        message = str(group[-1].get("message") or "")
        if technique:
            stats["last_technique"] = technique
        if bottleneck:
            stats["last_bottleneck"] = bottleneck
            stats["bottleneck_attempts"][bottleneck] = (
                stats["bottleneck_attempts"].get(bottleneck, 0) + 1
            )
        if success:
            if technique:
                stats["technique_attempts"][technique] = (
                    stats["technique_attempts"].get(technique, 0) + 1
                )
                stats["technique_uncommitted"][technique] = (
                    stats["technique_uncommitted"].get(technique, 0) + 1
                )
            if bottleneck:
                stats["bottleneck_uncommitted"][bottleneck] = (
                    stats["bottleneck_uncommitted"].get(bottleneck, 0) + 1
                )
            if committed:
                if technique:
                    stats["technique_commits"][technique] = (
                        stats["technique_commits"].get(technique, 0) + 1
                    )
                    stats["technique_uncommitted"][technique] = 0
                    base = (
                        version_by_step[step] + 1
                        if step in version_by_step
                        else 1 + sum(stats["technique_commits"].values())
                    )
                    stats["technique_streak_base"][technique] = base
                if bottleneck:
                    stats["bottleneck_commits"][bottleneck] = (
                        stats["bottleneck_commits"].get(bottleneck, 0) + 1
                    )
                    stats["bottleneck_uncommitted"][bottleneck] = 0
                    base = (
                        version_by_step[step] + 1
                        if step in version_by_step
                        else 1 + sum(stats["bottleneck_commits"].values())
                    )
                    stats["bottleneck_streak_base"][bottleneck] = base
                last_commit_step = step
                stats["lessons"] = []
            elif technique:
                stats["lessons"].append(
                    _replay_lesson(step, technique, message)
                )
            successes.append((step, technique))
        else:
            counts_as_failure = (
                failure_kind
                not in (
                    "llm",
                    "network",
                    "service",
                    "initialization",
                    "probe",
                    "no_strategy",
                    "ncu",
                )
                if failure_kind
                else not _is_service_or_llm(message)
            )
            if technique and counts_as_failure:
                stats["technique_fails"][technique] = (
                    stats["technique_fails"].get(technique, 0) + 1
                )
            if technique:
                stats["lessons"].append(
                    _replay_lesson(step, technique, message)
                )
    on_version = [
        technique
        for step, technique in successes
        if step > last_commit_step and technique
    ]
    stats["tried_on_version"] = set(on_version)
    stats["version_attempts"] = dict(Counter(on_version))
    limit = int(getattr(config, "MAX_ATTEMPTS_PER_BOTTLENECK", 0) or 0)
    if limit > 0:
        stats["stale_bottlenecks"] = sorted(
            name
            for name, count in stats["bottleneck_uncommitted"].items()
            if count >= limit
        )
    return stats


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
