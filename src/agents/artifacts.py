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

import difflib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from loguru import logger

from .population import validate_node_id

BEIJING_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
STEP_COMMITTED = "committed"
STEP_NO_COMMIT = "no_commit"
STEP_NO_CANDIDATE = "no_candidate"
STEP_OUTCOMES = (STEP_COMMITTED, STEP_NO_COMMIT, STEP_NO_CANDIDATE)

__all__ = [
    "BEIJING_TZ",
    "now",
    "now_str",
    "append_jsonl",
    "log_step",
    "log_continuation",
    "STEP_COMMITTED",
    "STEP_NO_COMMIT",
    "STEP_NO_CANDIDATE",
    "STEP_OUTCOMES",
    "log_check",
    "log_error",
    "log_version",
    "update_version_profile",
    "save_archive_code",
    "append_archive_node",
    "load_archive_nodes",
    "save_attempt_code",
    "save_attempt_diff",
    "save_candidate_profile",
    "log_attempt",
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
    outcome: str,
    attempts: int = 0,
    e2e_ms: float | None = None,
    speedup: float | None = None,
    message: str = "",
    node_id=None,
    parent=None,
) -> None:
    """Append one optimization_log row.

    Every step records its outcome and attempt count; measured fields stay
    null for rows without a candidate. Kernel and non-kernel times remain
    version-only data in versions.jsonl (see ``log_version``). Optional
    ``node_id``/``parent`` are appended only when supplied (``None`` is the
    omitted sentinel), preserving the legacy row field set for old callers.
    """
    if outcome not in STEP_OUTCOMES:
        raise ValueError(f"invalid step outcome: {outcome!r}")
    entry = {
        "time": now_str(),
        "step": step,
        "bottleneck": bottleneck,
        "technique": technique,
        "outcome": outcome,
        "attempts": attempts,
        "e2e_ms": e2e_ms,
        "speedup": speedup,
        "message": message,
    }
    if node_id is not None:
        entry["node_id"] = node_id
    if parent is not None:
        entry["parent"] = parent
    append_jsonl(Path(folder) / "optimization_log.jsonl", entry)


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


def _version_extra_fields(
    node_id,
    parent,
    action,
    node_stats,
) -> dict:
    """Return only explicitly supplied optional node fields for a row.

    ``None`` is the omitted sentinel for every new field, including
    ``parent``: an explicit ``parent=None`` (e.g. for V0) is treated the
    same as not passing it, so the row omits ``parent`` and legacy callers
    keep the exact legacy field set and order.  Readers normalize a
    missing ``parent`` to ``None``.
    """
    extra: dict = {}
    if node_id is not None:
        extra["node_id"] = node_id
    if parent is not None:
        extra["parent"] = parent
    if action is not None:
        extra["action"] = action
    if node_stats is not None:
        if hasattr(node_stats, "to_dict"):
            node_stats = node_stats.to_dict()
        extra["node_stats"] = node_stats
    return extra


def log_version(
    folder: Path,
    *,
    step: int,
    version: int,
    bottleneck,
    technique,
    e2e_ms,
    message: str,
    node_id=None,
    parent=None,
    action=None,
    node_stats=None,
) -> None:
    """Append one committed-version row.

    ``e2e_ms`` is the only timing measured at commit.  ``kernel_ms``,
    ``non_kernel_ms`` and ``profiled_step`` stay null: they describe this
    version's own NCU profile and are filled by ``update_version_profile``
    once a later step profiles the committed code.
    """
    row = {
        "time": now_str(),
        "step": step,
        "version": version,
        "bottleneck": bottleneck,
        "technique": technique,
        "success": True,
        "e2e_ms": e2e_ms,
        "kernel_ms": None,
        "non_kernel_ms": None,
        "profiled_step": None,
        "message": message,
    }
    row.update(
        _version_extra_fields(node_id, parent, action, node_stats)
    )
    append_jsonl(Path(folder) / "versions.jsonl", row)


def update_version_profile(
    folder: Path,
    version: int,
    kernel_ms,
    non_kernel_ms,
    step: int,
) -> None:
    """Fill one committed version's own NCU profile, rewriting atomically.

    versions are committed with ``kernel_ms=None`` (only the incumbent was
    profiled, see ``log_version``).  The first step that profiles the
    committed code calls this with that step's numbers.  Existing values are
    replaced, and the whole file is rewritten through a temp file so a
    reader never sees a partial row.
    """
    path = Path(folder) / "versions.jsonl"
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError):
        return
    found = False
    for row in rows:
        if row.get("version") == version:
            row["kernel_ms"] = kernel_ms
            row["non_kernel_ms"] = non_kernel_ms
            row["profiled_step"] = step
            found = True
    if not found:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    tmp.replace(path)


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
    node_id=None,
    parent=None,
    action=None,
    node_stats=None,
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
        node_id=node_id,
        parent=parent,
        action=action,
        node_stats=node_stats,
    )
    return target


_ARCHIVE_NODE_FIELDS = (
    "node_id",
    "parent",
    "action",
    "step",
    "e2e_ms",
    "speedup_vs_base",
    "speedup_vs_incumbent",
    "code_path",
    "code_sha256",
    "mechanism_present",
    "mechanism_delivered",
    "expected_mechanism",
    "features",
    "source_review",
    "validation",
    "profile_path",
)


def save_archive_code(folder: Path, node_id: str, code: str) -> str:
    """Save archived candidate code and return its folder-relative path.

    Existing identical content is reused; different content overwrites the
    file, matching the write behavior of the other artifact savers.
    """
    validate_node_id(node_id)
    folder = Path(folder)
    directory = folder / "archive"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{node_id}.cu"
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == code:
                return str(path.relative_to(folder))
        except OSError:
            pass
    path.write_text(code, encoding="utf-8")
    return str(path.relative_to(folder))


def append_archive_node(folder: Path, payload: dict) -> dict:
    """Append one archive.jsonl row and return the written row.

    Every canonical archive field is always present; omitted values are
    written as ``null``.  ``time`` is stamped with ``now_str()`` and
    ``created_at_step`` mirrors payload ``step`` (or is ``null``).  Extra
    payload keys are preserved; payload ``time`` is not allowed to override
    the stamped time.
    """
    if not isinstance(payload, dict):
        raise TypeError("archive payload must be a dict")
    row: dict = {"time": now_str()}
    for field in _ARCHIVE_NODE_FIELDS:
        row[field] = payload.get(field)
    created_at_step = (
        payload.get("step")
        if "step" in payload
        else payload.get("created_at_step")
    )
    for key, value in payload.items():
        if key not in row and key != "created_at_step":
            row[key] = value
    row["created_at_step"] = created_at_step
    append_jsonl(Path(folder) / "archive.jsonl", row)
    return row


def load_archive_nodes(folder: Path) -> list[dict]:
    """Read archive.jsonl rows, skipping malformed lines without raising."""
    path = Path(folder) / "archive.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return []
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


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


def _artifact_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", name or "unknown")


def _artifact_name(step: int, technique: str, edit: int | None) -> str:
    """``step{N}_{technique}``, with ``_edit{k}`` for a performance edit."""
    name = f"step{step}_{_artifact_slug(technique)}"
    return name if edit is None else f"{name}_edit{edit}"


# Tokens that identify a performance mechanism in a source diff. This is a
# summary for attribution, not a correctness gate; the SASS detector decides
# whether the mechanism actually landed.
_DIFF_APIS = (
    "cp.async",
    "cp_async",
    "mbarrier",
    "__syncthreads",
    "__syncwarp",
    "wmma",
    "mma.sync",
    "wgmma",
    "tcgen05",
    "__shared__",
    "float4",
    "float2",
    "cudaGraph",
    "cudaFuncSetAttribute",
    "__ldg",
    "half",
    "bfloat16",
    "tf32",
    "tma",
)


def save_attempt_diff(
    folder: Path,
    step: int,
    technique: str,
    base_code: str,
    code: str,
    edit: int | None = None,
) -> dict:
    """Write the full diff against the attempt's base and return its summary."""
    directory = Path(folder) / "diffs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (_artifact_name(step, technique, edit) + ".diff")
    diff_lines = list(
        difflib.unified_diff(
            (base_code or "").splitlines(),
            (code or "").splitlines(),
            fromfile="base",
            tofile="candidate",
            n=2,
            lineterm="",
        )
    )
    path.write_text(
        "\n".join(diff_lines) + ("\n" if diff_lines else ""),
        encoding="utf-8",
    )
    added = [
        line[1:]
        for line in diff_lines
        if line.startswith("+") and not line.startswith("+++")
    ]
    removed = [
        line[1:]
        for line in diff_lines
        if line.startswith("-") and not line.startswith("---")
    ]
    added_text = "\n".join(added).lower()
    removed_text = "\n".join(removed).lower()
    base_lower = (base_code or "").lower()
    added_apis = [
        token
        for token in _DIFF_APIS
        if token.lower() in added_text and token.lower() not in base_lower
    ]
    removed_apis = [
        token for token in _DIFF_APIS if token.lower() in removed_text
    ]
    changed = [line for line in added + removed if line.strip()]
    only_comments = bool(changed) and all(
        line.lstrip().startswith(("//", "/*", "*")) for line in changed
    )
    touches_launcher = any(
        token in (added_text + removed_text)
        for token in (
            "launch_gpu_implementation",
            "cudamalloc",
            "cudamemcpy",
            "cudastream",
            "cudaevent",
            "cudagraph",
            "cudafuncsetattribute",
        )
    )
    return {
        "path": str(path.relative_to(folder)),
        "added": len(added),
        "removed": len(removed),
        "added_apis": added_apis,
        "removed_apis": removed_apis,
        "only_comments": only_comments,
        "touches_launcher": touches_launcher,
        "identical": (base_code or "") == (code or ""),
    }


def save_candidate_profile(
    folder: Path,
    step: int,
    technique: str,
    profile: dict,
    edit: int | None = None,
) -> str:
    """Write the candidate's NCU profile; return its folder-relative path."""
    directory = Path(folder) / "profiles"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (_artifact_name(step, technique, edit) + ".json")
    path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return str(path.relative_to(folder))


def log_attempt(folder: Path, record: dict) -> None:
    """Append one structured attempt/observation record."""
    append_jsonl(Path(folder) / "attempts.jsonl", record)


def log_continuation(folder: Path, record: dict) -> None:
    """Append one continuation analysis/decision record."""
    append_jsonl(Path(folder) / "continuations.jsonl", {"time": now_str(), **record})
