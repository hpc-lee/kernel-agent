"""Rule-based node monitor and selector for the search shell.

Pure data/logic module (stage 2, M1).  It does not touch the agent or
selection loops; callers pass plain node dictionaries and feature maps.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .mechanism import FEATURES

MODE_INITIAL = "initial"
MODE_CONTINUE = "continue"
MODE_FALLBACK = "fallback"
MODES = frozenset({MODE_INITIAL, MODE_CONTINUE, MODE_FALLBACK})

_USABLE_STATUSES = frozenset({"available", "committed", "archived"})

# Graded reward constants for stage-4 UCB bookkeeping.
REWARD_COMMITTED_MIN = -2.0
REWARD_COMMITTED_MAX = 3.0
REWARD_NO_COMMIT = 0.05
REWARD_INVALID = -1.0
DEFAULT_COMMIT_SPEEDUP = 1.05

# Priority-class menu helpers (C2).
PRIORITY_P1 = "P1"
PRIORITY_P2 = "P2"
PRIORITY_P3 = "P3"
DEFAULT_P3_TECHNIQUES = (
    "instruction_scheduling_optimization",
    "instruction_reordering",
    "loop_unrolling",
    "register_pressure_reduction",
    "bank_conflict_padding",
    "integer_arithmetic_optimization",
    "instruction_footprint_trim",
    "divergence_instruction_balance",
    "fence_light_sync",
)

__all__ = [
    "MODE_INITIAL",
    "MODE_CONTINUE",
    "MODE_FALLBACK",
    "MODES",
    "FEATURES",
    "REWARD_COMMITTED_MIN",
    "REWARD_COMMITTED_MAX",
    "REWARD_NO_COMMIT",
    "REWARD_INVALID",
    "DEFAULT_COMMIT_SPEEDUP",
    "PlateauState",
    "headroom_score",
    "feature_gap",
    "fallback_candidates",
    "select_node",
    "should_large_step",
    "grade_reward",
    "ucb_score",
    "select_node_ucb",
    "PRIORITY_P1",
    "PRIORITY_P2",
    "PRIORITY_P3",
    "DEFAULT_P3_TECHNIQUES",
    "parse_p3_techniques",
    "technique_priority_map",
    "filter_priority_menu",
]


def _as_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class PlateauState:
    """Independent plateau detector (ForgeKernel-style sliding window).

    ``history`` stores one ``{"step": int, "best_e2e": float}`` entry per
    step.  It is deliberately independent of the agent's stale-round
    counter and of the reference-parity stop.
    """

    window: int = 3
    noise_floor: float = 0.015
    min_steps_without_commit: int = 10
    last_commit_step: int = 0
    last_fallback_step: int | None = None
    history: list[dict] = field(default_factory=list)
    mode: str = MODE_INITIAL
    fallback_node_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "window": self.window,
            "noise_floor": self.noise_floor,
            "min_steps_without_commit": self.min_steps_without_commit,
            "last_commit_step": self.last_commit_step,
            "last_fallback_step": self.last_fallback_step,
            "history": [
                {"step": entry["step"], "best_e2e": entry["best_e2e"]}
                for entry in self.history
            ],
            "mode": self.mode,
            "fallback_node_id": self.fallback_node_id,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "PlateauState":
        if isinstance(data, cls):
            data = data.to_dict()
        if not isinstance(data, Mapping):
            return cls()
        raw_history = data.get("history")
        history: list[dict] = []
        if isinstance(raw_history, list):
            for entry in raw_history:
                if not isinstance(entry, Mapping):
                    continue
                step = _optional_int(entry.get("step"))
                best_e2e = _optional_float(entry.get("best_e2e"))
                if step is None or best_e2e is None:
                    continue
                history.append({"step": step, "best_e2e": best_e2e})
        window = _as_int(data.get("window"), 3)
        if window < 1:
            window = 3
        mode = data.get("mode")
        if mode not in MODES:
            mode = MODE_INITIAL
        min_steps = _as_int(data.get("min_steps_without_commit"), 10)
        fallback_node_id = data.get("fallback_node_id")
        if not isinstance(fallback_node_id, str) or not fallback_node_id:
            fallback_node_id = None
        return cls(
            window=window,
            noise_floor=_as_float(data.get("noise_floor"), 0.015),
            min_steps_without_commit=min_steps,
            last_commit_step=_as_int(data.get("last_commit_step"), 0),
            last_fallback_step=_optional_int(data.get("last_fallback_step")),
            history=history,
            mode=mode,
            fallback_node_id=fallback_node_id,
        )

    def _sorted_history(
        self, step: int | None = None, best_e2e: float | None = None
    ) -> list[tuple[int, float]]:
        merged: dict[int, float] = {}
        for entry in self.history or []:
            if not isinstance(entry, Mapping):
                continue
            entry_step = _optional_int(entry.get("step"))
            entry_e2e = _optional_float(entry.get("best_e2e"))
            if entry_step is None or entry_e2e is None:
                continue
            merged[entry_step] = entry_e2e
        if step is not None and best_e2e is not None:
            merged[int(step)] = float(best_e2e)
        return sorted(merged.items())

    def observe(self, step: int, best_e2e: float, committed: bool) -> None:
        """Record one step's best e2e (same step replaces its entry)."""
        step = int(step)
        value = float(best_e2e)
        merged = dict(self._sorted_history())
        merged[step] = value
        self.history = [
            {"step": entry_step, "best_e2e": entry_e2e}
            for entry_step, entry_e2e in sorted(merged.items())
        ]
        if committed:
            self.last_commit_step = step
            self.mode = MODE_CONTINUE
            self.fallback_node_id = None

    def is_plateau(self, step: int, best_e2e: float | None = None) -> bool:
        """Whether the recent window has stopped beating the prior best.

        Requires ``min_steps_without_commit`` steps since the last commit,
        at least ``window + 1`` history points (including the current
        ``(step, best_e2e)`` when provided), and a recent minimum within
        the relative ``noise_floor`` of the prior minimum.  A recent
        fallback enforces a cooldown of the same length.
        """
        step = int(step)
        if step - self.last_commit_step < self.min_steps_without_commit:
            return False
        if (
            self.last_fallback_step is not None
            and step - self.last_fallback_step
            < self.min_steps_without_commit
        ):
            return False
        if self.window < 1:
            return False
        history = self._sorted_history(step, best_e2e)
        if len(history) < self.window + 1:
            return False
        prior_best = min(value for _, value in history[:-self.window])
        recent_best = min(value for _, value in history[-self.window:])
        return recent_best >= prior_best * (1.0 - self.noise_floor)

    def mark_fallback(
        self, step: int, node_id: str | None = None
    ) -> None:
        self.last_fallback_step = int(step)
        self.mode = MODE_FALLBACK
        self.fallback_node_id = node_id

    def fallback_hold_active(self, step: int, hold_steps: int) -> bool:
        """Whether a fallback node is still held for this step."""
        if hold_steps is None or hold_steps <= 0:
            return False
        if not self.fallback_node_id or self.last_fallback_step is None:
            return False
        return (
            0
            <= int(step) - int(self.last_fallback_step)
            <= int(hold_steps)
        )

    def enter_continue(self) -> None:
        self.mode = MODE_CONTINUE


def headroom_score(
    features: Mapping | None, feature_names: Iterable[str]
) -> int:
    """Count features absent/false in ``features`` (higher = more headroom)."""
    names = list(feature_names or ())
    if not isinstance(features, Mapping):
        return len(names)
    return sum(1 for name in names if not features.get(name))


def feature_gap(
    features_a: Mapping | None,
    features_b: Mapping | None,
    feature_names: Iterable[str],
) -> int:
    """How many more features ``a`` is missing than ``b`` (signed)."""
    names = list(feature_names or ())
    return headroom_score(features_a, names) - headroom_score(features_b, names)


def _node_e2e(node: Mapping) -> float | None:
    return _optional_float(node.get("e2e_ms"))


def _direction_key(node: Mapping) -> str | None:
    action = node.get("action")
    if not isinstance(action, Mapping):
        return None
    key = action.get("bottleneck") or action.get("strategy")
    if key is None or key == "":
        return None
    return str(key)


def should_large_step(
    *,
    enabled: bool,
    route: str,
    features_ok: bool,
    features: Mapping | None,
    used_count: int,
    max_per_node: int,
) -> bool:
    """Conservative initial rule for clean-slate large-step synthesis.

    Only kernel-route measurements with readable SASS features that show no
    ``mma`` family (a family mismatch) qualify, subject to the per-node
    usage cap.  Stage-0 sampling data will calibrate this rule later.
    """
    if not enabled:
        return False
    route_value = getattr(route, "value", route)
    if (
        not isinstance(route_value, str)
        or route_value.strip().lower() != "kernel"
    ):
        return False
    if not features_ok:
        return False
    values = features if isinstance(features, Mapping) else {}
    if values.get("mma"):
        return False
    try:
        max_count = int(max_per_node)
    except (TypeError, ValueError):
        return False
    if max_count <= 0:
        return True
    if isinstance(used_count, bool):
        return False
    try:
        used = int(used_count)
    except (TypeError, ValueError):
        return False
    return used < max_count


def fallback_candidates(
    nodes: list[dict], seed_id: str = "V0"
) -> list[str]:
    """Return restart candidates: seed plus each direction's best node.

    Nodes are grouped by the action's bottleneck (falling back to its
    strategy); the lowest-e2e node per direction is kept, seed is always
    included when present, duplicates are removed, and the result is
    ordered by e2e ascending (missing e2e last, node_id tie-break).
    """
    by_id: dict[str, float | None] = {}
    per_direction: dict[str, tuple[str, float | None]] = {}

    def better(
        candidate: tuple[str, float | None],
        existing: tuple[str, float | None] | None,
    ) -> bool:
        if existing is None:
            return True
        cand_id, cand_e2e = candidate
        old_id, old_e2e = existing
        cand_key = (
            cand_e2e is None,
            cand_e2e if cand_e2e is not None else 0.0,
            cand_id,
        )
        old_key = (
            old_e2e is None,
            old_e2e if old_e2e is not None else 0.0,
            old_id,
        )
        return cand_key < old_key

    for node in nodes or []:
        if not isinstance(node, Mapping):
            continue
        node_id = node.get("node_id")
        if not isinstance(node_id, str) or not node_id:
            continue
        status = node.get("status")
        if status == "missing":
            continue
        e2e = _node_e2e(node)
        is_seed = node_id == seed_id
        if is_seed:
            by_id.setdefault(node_id, e2e)
            continue
        kind = node.get("kind")
        if kind not in (None, "", "committed", "archive"):
            continue
        direction = _direction_key(node)
        if direction is None:
            continue
        candidate = (node_id, e2e)
        if better(candidate, per_direction.get(direction)):
            per_direction[direction] = candidate

    for node_id, e2e in per_direction.values():
        by_id.setdefault(node_id, e2e)

    ordered = sorted(
        by_id.items(),
        key=lambda item: (
            item[1] is None,
            item[1] if item[1] is not None else 0.0,
            item[0],
        ),
    )
    return [node_id for node_id, _ in ordered]


def _is_selectable(node: Mapping) -> bool:
    if not isinstance(node, Mapping):
        return False
    if not node.get("node_id"):
        return False
    if node.get("status") not in _USABLE_STATUSES:
        return False
    return bool(node.get("code_path"))


def select_node(
    *,
    mode: str,
    current_node_id: str | None,
    best_node_id: str | None,
    nodes: list[dict],
    features_by_node: Mapping[str, Mapping] | None = None,
    feature_names: Iterable[str] | None = None,
    headroom_min_gap: int = 2,
    max_slowdown: float = 1.5,
) -> str | None:
    """Select the base node for the next step under the monitor mode."""
    available_nodes: list[dict] = []
    available: dict[str, dict] = {}
    for node in nodes or []:
        if not _is_selectable(node):
            continue
        node_id = node.get("node_id")
        if node_id in available:
            continue
        available[node_id] = node
        available_nodes.append(node)
    if not available_nodes:
        return None

    if mode == MODE_FALLBACK:
        for node_id in fallback_candidates(nodes):
            if node_id != current_node_id and node_id in available:
                return node_id
        if "V0" in available:
            return "V0"
        if current_node_id in available:
            return current_node_id
        if best_node_id in available:
            return best_node_id
        return available_nodes[0]["node_id"]

    if best_node_id in available:
        base = available[best_node_id]
    elif current_node_id in available:
        base = available[current_node_id]
    else:
        base = available_nodes[0]
    base_id = base["node_id"]

    if features_by_node is None:
        return base_id
    names = tuple(FEATURES if feature_names is None else feature_names)
    base_e2e = _node_e2e(base)
    if base_e2e is None:
        return base_id
    base_score = headroom_score(features_by_node.get(base_id), names)
    qualifying: list[tuple[str, int, float]] = []
    for node in available_nodes:
        node_id = node["node_id"]
        if node_id == base_id:
            continue
        e2e = _node_e2e(node)
        if e2e is None:
            continue
        score = headroom_score(features_by_node.get(node_id), names)
        if score - base_score < headroom_min_gap:
            continue
        if e2e > base_e2e * max_slowdown:
            continue
        qualifying.append((node_id, score, e2e))
    if not qualifying:
        return base_id
    selected = min(
        qualifying,
        key=lambda item: (-item[1], item[2], item[0]),
    )
    return selected[0]


def grade_reward(
    *, outcome: str | None, speedup: float | None = None
) -> float:
    """Map a step outcome to a scalar reward for UCB bookkeeping.

    Committed steps use ``log(speedup)`` clipped to [-2.0, 3.0]; a missing
    committed speedup defaults to the fixed commit gate (1.05) as a neutral
    positive result.  Correct-but-uncommitted steps earn a small positive
    near-miss reward, invalid/compile/error outcomes are penalized, and
    unknown outcomes score zero.
    """
    name = str(outcome or "").strip().lower()
    if name == "committed":
        if speedup is None:
            value = DEFAULT_COMMIT_SPEEDUP
        else:
            value = _as_float(speedup, 0.0)
        value = max(value, 1e-6)
        return min(
            REWARD_COMMITTED_MAX,
            max(REWARD_COMMITTED_MIN, math.log(value)),
        )
    if name == "no_commit":
        return REWARD_NO_COMMIT
    if name in ("invalid", "compile_error", "error"):
        return REWARD_INVALID
    return 0.0


def ucb_score(
    *,
    reward_sum: float,
    reward_count: int,
    total_visits: int,
    c: float = 1.4,
) -> float:
    """UCB score: mean reward plus an exploration bonus.

    ``reward_count <= 0`` is an unvisited node: mean is 0.0 and the
    denominator ``count + 1`` gives it a full exploration bonus.  The log
    term uses ``max(total_visits, 1) + 1`` so it stays positive even when no
    visits have been recorded yet.
    """
    count = max(0, _as_int(reward_count, 0))
    reward_sum = _as_float(reward_sum, 0.0)
    mean = reward_sum / count if count > 0 else 0.0
    visits = max(1.0, _as_float(total_visits, 0.0))
    explore = _as_float(c, 1.4) * math.sqrt(
        math.log(visits + 1.0) / (count + 1.0)
    )
    return mean + explore


def _node_reward_stats(node: Mapping) -> tuple[float, int]:
    stats = node.get("stats")
    if not isinstance(stats, Mapping):
        stats = {}
    reward_sum = stats.get("reward_sum", node.get("reward_sum", 0.0))
    reward_count = stats.get("reward_count", node.get("reward_count", 0))
    return (
        _as_float(reward_sum, 0.0),
        max(0, _as_int(reward_count, 0)),
    )


def select_node_ucb(
    *,
    nodes: list[dict],
    best_node_id: str | None,
    current_node_id: str | None,
    step: int,
    explore_every: int = 5,
    c: float = 1.4,
    seed_id: str = "V0",
) -> str | None:
    """Select a base node with a simple explore/exploit UCB schedule.

    Every ``explore_every`` steps the available node with the highest UCB
    score is chosen (ties: fewer visits, then node_id lexicographic).  Other
    steps exploit best, else current, else fall back to the UCB winner.
    ``explore_every <= 0`` disables scheduled exploration.  Unvisited nodes
    compete through the explicit ``count + 1`` exploration term.
    """
    _ = seed_id  # reserved for API symmetry; ties use node_id
    available_nodes: list[dict] = []
    available: dict[str, dict] = {}
    for node in nodes or []:
        if not _is_selectable(node):
            continue
        node_id = node.get("node_id")
        if node_id in available:
            continue
        available[node_id] = node
        available_nodes.append(node)
    if not available_nodes:
        return None

    rewards: dict[str, tuple[float, int]] = {}
    total_visits = 0
    for node in available_nodes:
        node_id = node["node_id"]
        reward_sum, reward_count = _node_reward_stats(node)
        rewards[node_id] = (reward_sum, reward_count)
        total_visits += reward_count

    def explore_choice() -> str:
        scored = []
        for node in available_nodes:
            node_id = node["node_id"]
            reward_sum, reward_count = rewards[node_id]
            score = ucb_score(
                reward_sum=reward_sum,
                reward_count=reward_count,
                total_visits=total_visits,
                c=c,
            )
            scored.append((node_id, score, reward_count))
        selected = min(
            scored,
            key=lambda item: (-item[1], item[2], item[0]),
        )
        return selected[0]

    try:
        every = int(explore_every)
    except (TypeError, ValueError):
        every = 0
    try:
        step_value = int(step)
    except (TypeError, ValueError):
        step_value = 0
    if every > 0 and step_value % every == 0:
        return explore_choice()
    if best_node_id in available:
        return best_node_id
    if current_node_id in available:
        return current_node_id
    return explore_choice()


def parse_p3_techniques(raw: Any) -> frozenset[str]:
    """Parse a comma-separated (or iterable) P3 technique list."""
    if isinstance(raw, str):
        parts = raw.split(",")
    elif isinstance(raw, (list, tuple, set, frozenset)):
        parts = list(raw)
    else:
        return frozenset()
    return frozenset(
        str(name).strip() for name in parts if str(name).strip()
    )


def technique_priority_map(kb, p3_techniques=()) -> dict[str, str]:
    """Classify every menu entry as P1/P2/P3.

    P3 names come from the configured P3 list. A technique mounted only
    under P1 bottlenecks is P1; anything else (including entries shared with
    a lower-priority bottleneck) is P2.
    """
    p3 = parse_p3_techniques(p3_techniques)
    owners: dict[str, set[str]] = {}
    for bottleneck in kb.bottlenecks.values():
        priority = getattr(bottleneck, "priority_class", PRIORITY_P2)
        if priority not in (PRIORITY_P1, PRIORITY_P2, PRIORITY_P3):
            priority = PRIORITY_P2
        names = [t.name for t in bottleneck.techniques]
        names.extend(bottleneck.combinations or ())
        for name in names:
            owners.setdefault(name, set()).add(priority)
    result: dict[str, str] = {}
    for name, classes in owners.items():
        if name in p3:
            result[name] = PRIORITY_P3
        elif classes and classes <= {PRIORITY_P1}:
            result[name] = PRIORITY_P1
        else:
            result[name] = PRIORITY_P2
    for name in p3:
        result.setdefault(name, PRIORITY_P3)
    return result


def filter_priority_menu(
    techniques,
    combinations,
    *,
    priority_of,
    diagnosis_class: str,
    p1_stale_steps: int = 0,
    p1_stale_limit: int = 15,
    headroom: float | None = None,
    p3_headroom_gate: float = 1.15,
):
    """Apply the C2 priority menu rules, returning (techniques, combos)."""
    p1_stale = int(p1_stale_steps or 0) >= int(p1_stale_limit)
    p1_exclusive = diagnosis_class == PRIORITY_P1 and not p1_stale
    p3_unlocked = (
        (headroom is not None and headroom <= p3_headroom_gate)
        or p1_stale
        or diagnosis_class == PRIORITY_P3
    )

    def keep(item):
        name = item.name if hasattr(item, "name") else item
        cls = priority_of(name)
        if p1_exclusive:
            return cls == PRIORITY_P1
        if cls == PRIORITY_P3:
            return p3_unlocked
        return True

    kept_techniques = [item for item in techniques if keep(item)]
    kept_combinations = [item for item in combinations if keep(item)]
    if kept_techniques or kept_combinations:
        return kept_techniques, kept_combinations
    p3_techniques = [
        item
        for item in techniques
        if priority_of(item.name if hasattr(item, "name") else item)
        == PRIORITY_P3
    ]
    p3_combinations = [
        item
        for item in combinations
        if priority_of(item.name if hasattr(item, "name") else item)
        == PRIORITY_P3
    ]
    if p3_techniques or p3_combinations:
        return p3_techniques, p3_combinations
    return list(techniques), list(combinations)
