"""Pure data model for search-shell nodes and population statistics.

Stage 1 only needs passive persistence of committed versions and archived
candidates, so this module deliberately depends on the standard library
only.  It does not import the agent, selection, LLM or GPU layers.

Node identifiers are canonical and stable:

* ``V0`` is the seed version.
* ``V{n}`` is the committed version ``n`` (matching ``versions.jsonl``).
* ``A{step:03d}`` is an archived candidate at ``step``; additional
  candidates from the same step use ``A{step:03d}-{seq}`` (``seq >= 1``).
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SEED_NODE_ID = "V0"

KIND_COMMITTED = "committed"
KIND_ARCHIVE = "archive"
NODE_KINDS = frozenset({KIND_COMMITTED, KIND_ARCHIVE})

STATUS_AVAILABLE = "available"
STATUS_MISSING = "missing"
STATUS_COMMITTED = "committed"
STATUS_ARCHIVED = "archived"
NODE_STATUSES = frozenset(
    {STATUS_AVAILABLE, STATUS_MISSING, STATUS_COMMITTED, STATUS_ARCHIVED}
)

_VERSION_ID_RE = re.compile(r"^V(0|[1-9][0-9]*)$")
# step has at least three digits; steps >= 1000 may not have leading zeros.
_ARCHIVE_ID_RE = re.compile(
    r"^A(?:[0-9]{3}|[1-9][0-9]{3,})(?:-(?:0|[1-9][0-9]*))?$"
)

__all__ = [
    "SEED_NODE_ID",
    "KIND_COMMITTED",
    "KIND_ARCHIVE",
    "NODE_KINDS",
    "STATUS_AVAILABLE",
    "STATUS_MISSING",
    "STATUS_COMMITTED",
    "STATUS_ARCHIVED",
    "NODE_STATUSES",
    "Action",
    "ActionStats",
    "NodeStats",
    "Node",
    "node_id_for_version",
    "archive_node_id",
    "is_version_node_id",
    "is_archive_node_id",
    "is_valid_node_id",
    "validate_node_id",
    "normalize_parent",
    "normalize_action",
    "normalize_node_record",
]


class Action:
    """Action kinds and constructors for node ``action`` dictionaries."""

    SEED = "seed"
    SMALL = "small"
    LARGE = "large"
    RESTART = "restart"
    UNKNOWN = "unknown"
    KINDS = frozenset({SEED, SMALL, LARGE, RESTART, UNKNOWN})

    @staticmethod
    def seed() -> dict[str, Any]:
        return {"kind": Action.SEED}

    @staticmethod
    def small(strategy: str, bottleneck: str, step: int) -> dict[str, Any]:
        return {
            "kind": Action.SMALL,
            "strategy": strategy,
            "bottleneck": bottleneck,
            "step": step,
        }

    @staticmethod
    def large(strategy: str, bottleneck: str, step: int) -> dict[str, Any]:
        return {
            "kind": Action.LARGE,
            "strategy": strategy,
            "bottleneck": bottleneck,
            "step": step,
        }

    @staticmethod
    def restart(step: int, target: str | None = None) -> dict[str, Any]:
        action: dict[str, Any] = {"kind": Action.RESTART, "step": step}
        if target is not None:
            action["target"] = target
        return action


def _nonnegative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def node_id_for_version(version: int) -> str:
    """Return the canonical node id for a committed version number."""
    return f"V{_nonnegative_int('version', version)}"


def archive_node_id(step: int, seq: int = 0) -> str:
    """Return the canonical archive node id for ``step`` and ``seq``.

    ``seq=0`` is the single/default archive id (``A{step:03d}``); positive
    ``seq`` disambiguates multiple candidates from the same step.
    """
    step = _nonnegative_int("step", step)
    seq = _nonnegative_int("seq", seq)
    base = f"A{step:03d}"
    return base if seq == 0 else f"{base}-{seq}"


def is_version_node_id(node_id: Any) -> bool:
    return isinstance(node_id, str) and bool(_VERSION_ID_RE.fullmatch(node_id))


def is_archive_node_id(node_id: Any) -> bool:
    return isinstance(node_id, str) and bool(_ARCHIVE_ID_RE.fullmatch(node_id))


def is_valid_node_id(node_id: Any) -> bool:
    return is_version_node_id(node_id) or is_archive_node_id(node_id)


def validate_node_id(node_id: Any) -> str:
    """Validate a canonical node id and return it unchanged."""
    if not is_valid_node_id(node_id):
        raise ValueError(f"invalid node id: {node_id!r}")
    return node_id


def normalize_parent(parent: Any) -> str | None:
    """Normalize a historical parent value (``"seed"`` -> ``"V0"``)."""
    if parent is None:
        return None
    if not isinstance(parent, str):
        return None
    parent = parent.strip()
    if not parent:
        return None
    if parent.lower() == "seed":
        return SEED_NODE_ID
    return parent


def normalize_action(
    action: Any, default: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return a JSON-ready action dict, normalizing malformed/unknown input.

    Missing action (``None``) uses ``default`` when supplied, otherwise
    ``{"kind": "unknown"}``.  An explicitly present action with a missing or
    unrecognized ``kind`` becomes ``{"kind": "unknown"}``.
    """
    if action is None:
        if isinstance(default, Mapping):
            kind = default.get("kind")
            if isinstance(kind, str) and kind in Action.KINDS:
                result = dict(default)
                result["kind"] = kind
                return result
        return {"kind": Action.UNKNOWN}
    if not isinstance(action, Mapping):
        return {"kind": Action.UNKNOWN}
    kind = action.get("kind")
    if not isinstance(kind, str):
        return {"kind": Action.UNKNOWN}
    kind = kind.strip()
    if kind not in Action.KINDS:
        return {"kind": Action.UNKNOWN}
    result = dict(action)
    result["kind"] = kind
    return result


def _as_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


@dataclass
class ActionStats:
    """Per-strategy statistics for attempts launched from a node."""

    attempts: int = 0
    valid: int = 0
    commits: int = 0
    archives: int = 0
    best_speedup: float | None = None
    reward_sum: float = 0.0
    reward_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "valid": self.valid,
            "commits": self.commits,
            "archives": self.archives,
            "best_speedup": self.best_speedup,
            "reward_sum": self.reward_sum,
            "reward_count": self.reward_count,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ActionStats":
        if isinstance(data, cls):
            data = data.to_dict()
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            attempts=_as_int(data.get("attempts"), 0),
            valid=_as_int(data.get("valid"), 0),
            commits=_as_int(data.get("commits"), 0),
            archives=_as_int(data.get("archives"), 0),
            best_speedup=_as_optional_float(data.get("best_speedup")),
            reward_sum=_as_float(data.get("reward_sum"), 0.0),
            reward_count=_as_int(data.get("reward_count"), 0),
        )


@dataclass
class NodeStats:
    """Exploration statistics for attempts launched from a node."""

    attempts: int = 0
    valid: int = 0
    commits: int = 0
    archives: int = 0
    last_attempt_step: int | None = None
    last_commit_step: int | None = None
    best_child_speedup: float | None = None
    by_action: dict[str, ActionStats] = field(default_factory=dict)
    reward_sum: float = 0.0
    reward_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "valid": self.valid,
            "commits": self.commits,
            "archives": self.archives,
            "last_attempt_step": self.last_attempt_step,
            "last_commit_step": self.last_commit_step,
            "best_child_speedup": self.best_child_speedup,
            "by_action": {
                str(name): stats.to_dict()
                for name, stats in self.by_action.items()
            },
            "reward_sum": self.reward_sum,
            "reward_count": self.reward_count,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "NodeStats":
        if isinstance(data, cls):
            data = data.to_dict()
        if not isinstance(data, Mapping):
            return cls()
        raw_by_action = data.get("by_action")
        by_action: dict[str, ActionStats] = {}
        if isinstance(raw_by_action, Mapping):
            for name, value in raw_by_action.items():
                if isinstance(value, ActionStats):
                    by_action[str(name)] = ActionStats.from_dict(value)
                elif isinstance(value, Mapping):
                    by_action[str(name)] = ActionStats.from_dict(value)
        return cls(
            attempts=_as_int(data.get("attempts"), 0),
            valid=_as_int(data.get("valid"), 0),
            commits=_as_int(data.get("commits"), 0),
            archives=_as_int(data.get("archives"), 0),
            last_attempt_step=_as_optional_int(data.get("last_attempt_step")),
            last_commit_step=_as_optional_int(data.get("last_commit_step")),
            best_child_speedup=_as_optional_float(
                data.get("best_child_speedup")
            ),
            by_action=by_action,
            reward_sum=_as_float(data.get("reward_sum"), 0.0),
            reward_count=max(0, _as_int(data.get("reward_count"), 0)),
        )


@dataclass
class Node:
    """One node in the search population (committed version or archive)."""

    node_id: str = SEED_NODE_ID
    kind: str = KIND_COMMITTED
    parent: str | None = None
    action: dict[str, Any] = field(default_factory=Action.seed)
    step: int = 0
    e2e_ms: float | None = None
    code_path: str = ""
    code_sha256: str = ""
    status: str = STATUS_AVAILABLE
    stats: NodeStats = field(default_factory=NodeStats)

    def __post_init__(self) -> None:
        validate_node_id(self.node_id)
        if not isinstance(self.kind, str) or self.kind not in NODE_KINDS:
            raise ValueError(f"invalid node kind: {self.kind!r}")
        self.parent = normalize_parent(self.parent)
        default_action = (
            Action.seed()
            if self.node_id == SEED_NODE_ID
            else {"kind": Action.UNKNOWN}
        )
        self.action = normalize_action(self.action, default=default_action)
        self.step = _as_int(self.step, 0)
        self.e2e_ms = _as_optional_float(self.e2e_ms)
        self.code_path = _as_str(self.code_path, "")
        self.code_sha256 = _as_str(self.code_sha256, "")
        if self.status is None or self.status == "":
            self.status = STATUS_AVAILABLE
        if not isinstance(self.status, str) or self.status not in NODE_STATUSES:
            raise ValueError(f"invalid node status: {self.status!r}")
        if not isinstance(self.stats, NodeStats):
            self.stats = NodeStats.from_dict(self.stats)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "parent": self.parent,
            "action": dict(self.action),
            "step": self.step,
            "e2e_ms": self.e2e_ms,
            "code_path": self.code_path,
            "code_sha256": self.code_sha256,
            "status": self.status,
            "stats": self.stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Node":
        if isinstance(data, cls):
            data = data.to_dict()
        normalized = normalize_node_record(data)
        normalized["stats"] = NodeStats.from_dict(normalized["stats"])
        return cls(**normalized)


def normalize_node_record(record: Any) -> dict[str, Any]:
    """Normalize a (possibly old/minimal) node record to canonical JSON data.

    Missing fields receive model defaults and unknown keys are ignored so
    older ``versions.jsonl`` rows and checkpoints remain readable.  A legacy
    ``version`` field is accepted when ``node_id`` is absent, and a legacy
    ``technique``/``bottleneck`` pair supplies a small-action dictionary
    when ``action`` is absent.
    """
    if not isinstance(record, Mapping):
        raise TypeError("node record must be a mapping")

    raw_node_id = record.get("node_id")
    if raw_node_id is None and "version" in record:
        version = record.get("version")
        if (
            isinstance(version, int)
            and not isinstance(version, bool)
            and version >= 0
        ):
            raw_node_id = node_id_for_version(version)
    node_id = (
        SEED_NODE_ID if raw_node_id is None else validate_node_id(raw_node_id)
    )

    raw_kind = record.get("kind")
    if raw_kind is None or raw_kind == "":
        kind = (
            KIND_ARCHIVE
            if is_archive_node_id(node_id)
            else KIND_COMMITTED
        )
    elif isinstance(raw_kind, str) and raw_kind in NODE_KINDS:
        kind = raw_kind
    else:
        raise ValueError(f"invalid node kind: {raw_kind!r}")

    raw_status = record.get("status")
    if raw_status is None or raw_status == "":
        status = STATUS_AVAILABLE
    elif isinstance(raw_status, str) and raw_status in NODE_STATUSES:
        status = raw_status
    else:
        raise ValueError(f"invalid node status: {raw_status!r}")

    step = _as_int(record.get("step"), 0)

    raw_action = record.get("action")
    if raw_action is None:
        if node_id == SEED_NODE_ID:
            action = Action.seed()
        elif (
            record.get("technique") is not None
            or record.get("bottleneck") is not None
        ):
            action = Action.small(
                _as_str(record.get("technique"), "unknown") or "unknown",
                _as_str(record.get("bottleneck"), ""),
                step,
            )
        else:
            action = {"kind": Action.UNKNOWN}
    else:
        action = normalize_action(raw_action)

    raw_stats = record.get("stats")
    if raw_stats is None:
        raw_stats = record.get("node_stats")
    stats = NodeStats.from_dict(raw_stats)

    return {
        "node_id": node_id,
        "kind": kind,
        "parent": normalize_parent(record.get("parent")),
        "action": action,
        "step": step,
        "e2e_ms": _as_optional_float(record.get("e2e_ms")),
        "code_path": _as_str(record.get("code_path"), ""),
        "code_sha256": _as_str(record.get("code_sha256"), ""),
        "status": status,
        "stats": stats.to_dict(),
    }
