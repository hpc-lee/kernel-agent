"""Deterministic attribution of one validated candidate."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .profile_digest import _LINE_RE, _number

__all__ = [
    "DEFAULT_SIGNALS",
    "PERCENT_LABELS",
    "KEY_METRICS",
    "Attribution",
    "expected_metrics",
    "metric_deltas",
    "parse_metrics",
    "moved_metrics",
    "classify",
    "binding_saturation",
    "headroom",
    "headroom_reason",
    "reference_parity_reason",
    "stop_reason",
    "SATURATION_LIMIT",
    "HEADROOM_STOP",
    "STALE_ROUNDS_LIMIT",
    "KERNEL_SHARE_FLOOR",
    "render_metric_table",
    "render_mechanism_check",
    "should_refine",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIGNALS = REPO_ROOT / "knowledge_base" / "bottleneck_signals.json"

KEY_METRICS = (
    "Duration (SpeedOfLight)",
    "Compute (SM) throughput",
    "Memory throughput (SOL)",
    "DRAM throughput",
    "Tensor core utilization",
    "FMA (FP32) pipe utilization",
    "Achieved Occupancy",
    "Waves per SM",
    "Registers per thread",
    "Shared memory per block",
    "Shared memory bank conflicts",
    "L1 hit rate",
    "L2 hit rate",
    "Global load coalescing (sectors/request)",
    "Local memory load sectors (register spills)",
    "Local memory store sectors (register spills)",
    "LSU global/local wavefronts",
    "Warp instructions executed",
)
PERCENT_LABELS = {
    "Compute (SM) throughput",
    "Memory throughput (SOL)",
    "DRAM throughput",
    "Tensor core utilization",
    "FMA (FP32) pipe utilization",
    "Achieved Occupancy",
    "L1 hit rate",
    "L2 hit rate",
    "Uniform branch targets",
}
MIN_RELATIVE_CHANGE = 0.05
MIN_POINT_CHANGE = 2.0
_MULTI_PROFILE_MARKER = "NCU PROFILE — KERNEL"


def _first_profile(summary: str) -> str:
    first = (summary or "").find(_MULTI_PROFILE_MARKER)
    if first == -1:
        return summary or ""
    second = (summary or "").find(_MULTI_PROFILE_MARKER, first + len(_MULTI_PROFILE_MARKER))
    return summary[first:second] if second != -1 else summary[first:]


def parse_metrics(ncu_summary: str) -> dict:
    metrics: dict = {}
    for line in _first_profile(ncu_summary).splitlines():
        match = _LINE_RE.match(line)
        if not match:
            continue
        value = _number(match.group("value"))
        if value is not None:
            metrics[match.group("label").strip()] = value
    return metrics


def expected_metrics(bottleneck: str, path: Path | str = DEFAULT_SIGNALS) -> dict:
    if not bottleneck:
        return {}
    signals = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(signals.get("bottlenecks", {}).get(bottleneck, {}))


def metric_deltas(base: dict, candidate: dict) -> dict:
    deltas = {}
    for label, before in base.items():
        after = candidate.get(label)
        if after is None:
            continue
        deltas[label] = (before, after, after - before)
    return deltas


def _is_percent(label: str) -> bool:
    return label in PERCENT_LABELS or label.startswith("Stall:")


def _improved(label: str, direction: str, before: float, delta: float) -> bool:
    right_way = delta > 0 if direction == "up" else delta < 0
    if not right_way:
        return False
    if _is_percent(label):
        return abs(delta) >= MIN_POINT_CHANGE
    return abs(delta) >= MIN_RELATIVE_CHANGE * abs(before)


def moved_metrics(deltas: dict, expected: dict) -> dict:
    moved = {}
    for label, direction in expected.items():
        if label in deltas:
            before, _, delta = deltas[label]
            moved[label] = _improved(label, direction, before, delta)
    return moved


@dataclass(frozen=True)
class Attribution:
    status: str
    reason: str
    moved: dict
    deltas: dict

    @property
    def metric_moved(self) -> Optional[bool]:
        if not self.moved:
            return None
        return any(self.moved.values())


def classify(
    *,
    speedup_vs_incumbent: float,
    gate: float,
    loaded: Optional[bool],
    moved: Optional[dict],
    deltas: Optional[dict] = None,
) -> Attribution:
    """Name why a correct candidate did or did not clear the gate.

    ``loaded`` is the tri-state SASS witness result (True/False/None).
    """
    deltas = deltas or {}
    moved = moved or {}
    if speedup_vs_incumbent > gate:
        return Attribution("committed", "faster than the commit gate", moved, deltas)
    if loaded is False:
        return Attribution(
            "implementation_weak",
            "the strategy's expected mechanism is absent from the compiled code",
            moved,
            deltas,
        )
    if speedup_vs_incumbent >= 1.0:
        return Attribution(
            "near_miss",
            "the kernel is faster, but not by the commit margin",
            moved,
            deltas,
        )
    if moved and any(moved.values()):
        return Attribution(
            "metric_moved_but_slower",
            "an expected profile metric improved but the kernel got slower",
            moved,
            deltas,
        )
    if loaded is True and moved:
        return Attribution(
            "strategy_misapplied",
            "the strategy's mechanism is present, but no expected metric moved",
            moved,
            deltas,
        )
    if loaded is None and moved:
        return Attribution(
            "mechanism_unchecked",
            "the mechanism could not be checked and no expected metric moved",
            moved,
            deltas,
        )
    if loaded is None:
        return Attribution(
            "mechanism_unchecked",
            "the mechanism could not be checked and no expected metric is available",
            moved,
            deltas,
        )
    return Attribution(
        "unclassified",
        "no expected metric could be compared for this strategy",
        {},
        deltas,
    )


SATURATION_LIMIT = 90.0
HEADROOM_STOP = 1.15
STALE_ROUNDS_LIMIT = 3
KERNEL_SHARE_FLOOR = 0.5
_SOL_LABELS = ("Memory throughput (SOL)", "Compute (SM) throughput")


def binding_saturation(ncu_summary: str) -> Optional[float]:
    metrics = parse_metrics(ncu_summary)
    values = [metrics[label] for label in _SOL_LABELS if label in metrics]
    return max(values) if values else None


def _binding_metric(ncu_summary: str) -> tuple[str, float] | tuple[None, None]:
    metrics = parse_metrics(ncu_summary)
    candidates = [
        (label, metrics[label]) for label in _SOL_LABELS if label in metrics
    ]
    if not candidates:
        return None, None
    return max(candidates, key=lambda item: item[1])


def headroom(ncu_summary: str, kernel_share: Optional[float] = None) -> dict:
    """Roofline headroom evidence, gated by the kernel's e2e share."""
    metric, value = _binding_metric(ncu_summary)
    if value is None:
        return {"metric": None, "sol": None, "saturated": False, "usable": False}
    usable = kernel_share is None or kernel_share >= KERNEL_SHARE_FLOOR
    return {
        "metric": metric,
        "sol": value,
        "saturated": value >= SATURATION_LIMIT,
        "usable": usable and value >= SATURATION_LIMIT,
    }


def headroom_reason(
    ncu_summary: str,
    current_e2e: Optional[float],
    reference_ms: Optional[float],
    kernel_share: Optional[float] = None,
) -> str:
    metric, value = _binding_metric(ncu_summary)
    if value is None:
        return "No speed-of-light metric is available; headroom is unknown."
    if kernel_share is not None and kernel_share < KERNEL_SHARE_FLOOR:
        return (
            f"Kernel time is only {kernel_share:.0%} of e2e, below the "
            f"{KERNEL_SHARE_FLOOR:.0%} floor; NCU saturation does not bound "
            "end-to-end time."
        )
    if value < SATURATION_LIMIT:
        return (
            f"{metric} is {value:.1f}%, below {SATURATION_LIMIT:.0f}%; "
            "headroom remains."
        )
    if reference_ms and current_e2e and current_e2e > reference_ms * HEADROOM_STOP:
        return (
            f"{metric} is {value:.1f}% but the current version is more than "
            f"{HEADROOM_STOP:.2f}x the PyTorch eager (TF32) reference; "
            "headroom remains."
        )
    return (
        f"{metric} is {value:.1f}%; whether headroom remains depends on "
        "that metric."
    )


def reference_parity_reason(
    ncu_summary: str, current_e2e: Optional[float], reference_ms: Optional[float]
) -> str:
    if not reference_ms or not current_e2e or current_e2e <= 0:
        return ""
    metric, saturation = _binding_metric(ncu_summary)
    if saturation is None or saturation < SATURATION_LIMIT:
        return ""
    if current_e2e > reference_ms:
        return ""
    return (
        f"the current version's {metric} is at {saturation:.1f}% and it "
        f"takes {current_e2e:.6f} ms, no more than the {reference_ms:.6f} ms "
        "of PyTorch eager (TF32) (reference parity); whether headroom "
        "remains depends on that metric"
    )


def stop_reason(
    *,
    ncu_summary: str,
    kernel_share: Optional[float],
    current_e2e: Optional[float],
    reference_ms: Optional[float],
    stale_rounds: int,
) -> str:
    """Three-way consensus stop: saturation + reference + stale rounds."""
    if kernel_share is None or kernel_share < KERNEL_SHARE_FLOOR:
        return ""
    reason = reference_parity_reason(ncu_summary, current_e2e, reference_ms)
    if not reason:
        return ""
    if stale_rounds < STALE_ROUNDS_LIMIT:
        return ""
    return (
        f"{reason}; {stale_rounds} consecutive stale rounds without a commit"
    )


def should_refine(
    attribution: Attribution,
    speedup_vs_incumbent: float,
    gate: float,
    min_speedup: float,
    saturation: Optional[float] = None,
) -> bool:
    if speedup_vs_incumbent > gate:
        return False
    if saturation is not None and saturation >= SATURATION_LIMIT:
        return False
    if attribution.status == "implementation_weak":
        return True
    return speedup_vs_incumbent >= min_speedup


def render_metric_table(
    deltas: dict, moved: dict, kernel_changed: bool = False
) -> str:
    order = [label for label in KEY_METRICS if label in deltas]
    order += [label for label in deltas if label not in order]
    order.sort(key=lambda label: deltas[label][2] == 0)
    if not order:
        return ""
    lines = ["  metric | version to beat | this kernel | change"]
    if kernel_changed:
        lines.append(
            "  NOTE: the kernel name changed; compare durations carefully."
        )
    for label in order:
        before, after, delta = deltas[label]
        if moved.get(label) is None:
            verdict = ""
        elif moved[label]:
            verdict = "  <- expected change"
        else:
            verdict = "  <- expected to change, did not"
        lines.append(
            f"  {label} | {_fmt(before)} | {_fmt(after)} | {delta:+.3f}{verdict}"
        )
    return "\n".join(lines)


def render_mechanism_check(report) -> str:
    witness = getattr(report, "witness", None)
    features = getattr(report, "features", {}) or {}
    names = []
    if isinstance(witness, dict):
        for key in ("all", "any"):
            for item in witness.get(key, []) or []:
                name = item.get("feature") if isinstance(item, dict) else item
                if name and name not in names:
                    names.append(name)
    elif isinstance(witness, (list, tuple)):
        for item in witness:
            name = item.get("feature") if isinstance(item, dict) else item
            if name and name not in names:
                names.append(name)
    if not names and not (isinstance(witness, dict) and witness.get("count")):
        return (
            "No specific machine-code mechanism is recorded for this "
            "strategy; nothing to confirm."
        )
    parts = []
    for feature in names:
        found = features.get(feature)
        if found is None:
            parts.append(f"{feature}: unknown")
        elif found:
            parts.append(f"{feature}: found in the compiled code")
        else:
            parts.append(f"{feature}: NOT found in the compiled code")
    if isinstance(witness, dict):
        for spec in witness.get("count", []) or []:
            parts.append(
                f"count {spec.get('opcode')} {spec.get('direction')} "
                f"{spec.get('ratio')}: {'met' if getattr(report, 'loaded', None) else 'not confirmed'}"
            )
    loaded = getattr(report, "loaded", None)
    if loaded is None:
        verdict = "load unknown"
    elif loaded:
        verdict = "mechanism loaded"
    else:
        verdict = "mechanism NOT loaded"
    return "; ".join(parts) + f" ({verdict})."


def _fmt(value: float) -> str:
    return f"{value:g}"
