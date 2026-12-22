"""Deterministic attribution of one validated candidate.
A correct candidate that did not clear the commit gate can mean very
different things: the strategy's mechanism never reached the compiled code,
the mechanism is there but the diagnosed bottleneck did not move, or the
bottleneck moved while something else got slower. This module separates
those cases from the candidate's own profile, the profile of the version it
was derived from, and the SASS mechanism report. It never calls a model.
"""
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
    "stop_reason",
    "ncu_degraded_stop_reason",
    "reference_parity_reason",
    "SATURATION_LIMIT",
    "HEADROOM_SHARE",
    "HEADROOM_STOP",
    "STALE_ROUNDS_LIMIT",
    "render_metric_table",
    "render_mechanism_check",
    ]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIGNALS = REPO_ROOT / "knowledge_base" / "bottleneck_signals.json"
# Labels of the NCU summary that are compared first; the rest is kept for
# the table when both profiles carry it.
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
# A metric counts as moved when it changes by at least this relative share,
# or by at least this many percentage points for the percentage metrics.
MIN_RELATIVE_CHANGE = 0.05
MIN_POINT_CHANGE = 2.0
# SASS opcode counts move with instruction-level granularity: one removed
# helper is a real change at -5% on a small kernel, but ±1 instruction in a
# thousand-line dump is compilation noise (register allocation reshuffles).
MIN_SASS_RELATIVE_CHANGE = 0.10
_MULTI_PROFILE_MARKER = "NCU PROFILE — KERNEL"
def _first_profile(summary: str) -> str:
    first = (summary or "").find(_MULTI_PROFILE_MARKER)
    if first == -1:
        return summary or ""
    second = (summary or "").find(_MULTI_PROFILE_MARKER, first + len(_MULTI_PROFILE_MARKER))
    return summary[first:second] if second != -1 else summary[first:]
def parse_metrics(ncu_summary: str) -> dict:
    """``label -> value`` for the first kernel of a rendered NCU summary."""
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
    """``metric label -> "up" | "down"`` for one bottleneck; {} when unmapped."""
    if not bottleneck:
        return {}
    signals = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(signals.get("bottlenecks", {}).get(bottleneck, {}))
def metric_deltas(base: dict, candidate: dict) -> dict:
    """``label -> (base, candidate, candidate - base)`` for shared labels."""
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
    """Whether a change went the expected way by more than measurement noise.
    Percentage metrics (throughput, occupancy, stall share) need a change
    of at least ``MIN_POINT_CHANGE`` points. Counts and ratios need a
    relative change of at least ``MIN_RELATIVE_CHANGE``; a count that
    starts at zero can only have grown, so it never counts as reduced.
    SASS opcode counts carry compilation noise (register allocation
    reshuffles instructions without semantic change), so they need a
    larger relative change.
    """
    right_way = delta > 0 if direction == "up" else delta < 0
    if not right_way:
        return False
    if _is_percent(label):
        return abs(delta) >= MIN_POINT_CHANGE
    if label.startswith("sass:"):
        return abs(delta) >= MIN_SASS_RELATIVE_CHANGE * abs(before)
    return abs(delta) >= MIN_RELATIVE_CHANGE * abs(before)
def moved_metrics(deltas: dict, expected: dict) -> dict:
    """``label -> True/False`` for each expected label present in both profiles."""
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
        """True if any expected metric improved, False if none did.
        None when no expected metric is available for comparison, so the
        absence of a comparison is never read as "the strategy failed".
        """
        if not self.moved:
            return None
        return any(self.moved.values())
def classify(
    *,
    speedup_vs_incumbent: float,
    gate: float,
    delivered: Optional[bool],
    moved: Optional[dict],
    deltas: Optional[dict] = None,
    ) -> Attribution:
    """Name why a correct candidate did or did not clear the gate."""
    deltas = deltas or {}
    if speedup_vs_incumbent > gate:
        return Attribution("committed", "faster than the commit gate", moved or {}, deltas)
    if delivered is False:
        return Attribution(
            "implementation_weak",
            "the strategy's expected mechanism is absent from the compiled code",
            moved or {},
            deltas,
            )
    if speedup_vs_incumbent >= 1.0:
        return Attribution(
            "near_miss",
            "the kernel is faster, but not by the commit margin",
            moved or {},
            deltas,
            )
    if moved and any(moved.values()):
        return Attribution(
            "metric_moved_but_slower",
            "an expected profile metric improved but the kernel got slower",
            moved,
            deltas,
            )
    if moved:
        return Attribution(
            "strategy_misapplied",
            "the strategy's mechanism reached the code but no expected "
            "profile metric moved, so this change does not act on the "
            "diagnosed bottleneck",
            moved,
            deltas,
            )
        # No metric comparison. Say which half is missing: a strategy with no
        # mechanism map was never checked for being applied at all, which is a
        # gap in the knowledge base, not a finding about the candidate.
    if delivered is None:
        return Attribution(
            "mechanism_unchecked",
            "this strategy has no mapped machine-code mechanism, so whether "
            "it was applied could not be checked, and no bottleneck metric "
            "supports a comparison either",
            {},
            deltas,
            )
    return Attribution(
        "unclassified",
        "the strategy's mechanism was checked but the diagnosed bottleneck "
        "has no metric mapping, so no comparison was possible",
        {},
        deltas,
        )
    # A version's speed-of-light metric is at or above this share of peak.
    # On the A40, kernels limited by memory bandwidth measure about 92.5%.
    # This is not by itself a roofline result: that would need evidence of
    # the binding unit.
SATURATION_LIMIT = 90.0
_SOL_LABELS = ("Memory throughput (SOL)", "Compute (SM) throughput")
def binding_saturation(ncu_summary: str) -> Optional[float]:
    """The largest speed-of-light percentage in a profile, or None."""
    metrics = parse_metrics(ncu_summary)
    values = [metrics[label] for label in _SOL_LABELS if label in metrics]
    return max(values) if values else None
    # Below this share of the peak, the binding unit is not keeping the kernel
    # busy, so the remaining distance to the roofline is room to work in.
HEADROOM_SHARE = 70.0
# At or under this much remaining room the roofline is close enough that a
# restructure cannot plausibly pay for itself.
HEADROOM_STOP = 1.15
# The speed-of-light metric describes ONE kernel. It may veto or support a
# stop only when that kernel is what the operator spends its time on: a
# 90%-busy top kernel that carries 10% of the e2e says nothing about the
# other 90%, and stopping on it would retire an operator whose room is
# elsewhere (launcher overhead, a second kernel). Below this kernel share
# of the e2e the metric is not admissible stop evidence.
KERNEL_SHARE_FLOOR = 0.5
# Consecutive rounds that changed the diagnosis and still produced nothing
# faster, used as the stop signal when the profile carries no metric.
STALE_ROUNDS_LIMIT = 3
def headroom(saturation: Optional[float]) -> Optional[float]:
    """How much faster the kernel could get if nothing but the binding unit
    limited it, as a speedup factor over the current time.
    A kernel whose binding unit is 25% busy spends four times as long as the
    roofline for its work, so it has 4x of room; at 80% it has 1.25x. This is
    the ceiling the CURRENT implementation could reach, not a claim that a
    reachable transformation exists — it says whether a change has room to
    pay for itself, which a bare percentage does not.
    None when the profile carries no speed-of-light metric.
    """
    if saturation is None or saturation <= 0:
        return None
    return 100.0 / saturation
def headroom_reason(saturation: Optional[float]) -> str:
    """One line telling the selector what the remaining room means for it."""
    remaining = headroom(saturation)
    if remaining is None:
        return ""
    if saturation >= SATURATION_LIMIT:
        return (
            f"- Remaining room: {remaining:.2f}x. The binding unit is "
            f"{saturation:.1f}% busy, so the kernel is already close to its "
            "roofline. Restructuring it again has to pay a fixed startup "
            "cost (clusters, extra barriers, tensor-map setup) out of what is "
            "left; a lower-overhead change is the safer way to spend this "
            "step."
            )
    if saturation < HEADROOM_SHARE:
        return (
            f"- Remaining room: {remaining:.2f}x. The binding unit is only "
            f"{saturation:.1f}% busy, so the kernel leaves most of its "
            "roofline unused. A structural change large enough to keep that "
            "unit fed is worth considering here; a local tweak is unlikely to "
            "close a gap this size."
            )
    return (
        f"- Remaining room: {remaining:.2f}x. The binding unit is "
        f"{saturation:.1f}% busy: the kernel is past the halfway point but "
        "not at its roofline. Either kind of change can pay off; judge the "
        "entry on how directly it targets the bottleneck."
        )
def stop_reason(
    ncu_summary: str,
    current_e2e: Optional[float],
    reference_ms: Optional[float],
    *,
    stale_rounds: int = 0,
    kernel_share: Optional[float] = None,
    ) -> str:
    """Why this operator is done, or "" to keep going.
    Three facts have to agree, because any pair of them can be wrong:
    - **The hardware metric** says how much room the roofline leaves the
    CURRENT implementation. But a high speed-of-light share only says the
    current instruction stream keeps its binding unit busy: a badly
    written kernel that amplifies its traffic or recomputes shared values
    also reads as saturation. It can veto a stop, never cause one on its
    own.
    - **The reference time** says a better implementation is known to be
    possible. It is a floor on the operator, not on this approach: a
    reference that this kernel already matches may itself be weak, because
    cuBLAS is tuned per shape, not per element count.
    - **The stale rounds** are the loop's own behavioural evidence: distinct
    angles worked through to retirement on this base without producing
    anything faster. They are what rules out the "high metric by bad
    implementation" case — the loop tried its angles under that metric and
    none of them moved it.
    ``kernel_share`` is the measured fraction of the e2e that the profiled
    kernel carries. The metric speaks for one kernel; when that kernel is a
    minority of the e2e (launcher overhead, a second kernel), its
    saturation says nothing about where the operator's remaining time goes,
    so it is not admissible stop evidence and the answer is keep going.
    Claiming "done" on measurements alone stops an operator that still had
    room; claiming nothing at all burns steps on one that does not.
    """
    if not current_e2e or current_e2e <= 0:
        return ""
    if kernel_share is not None and kernel_share < KERNEL_SHARE_FLOOR:
        # The profiled kernel is a minority of the e2e: its roofline is
        # not the operator's roofline. Keep going — the stop evidence
        # would describe the wrong target.
        return ""
    saturation = binding_saturation(ncu_summary)
    room = headroom(saturation)
    if room is None:
        if stale_rounds >= STALE_ROUNDS_LIMIT:
            return (
                f"{stale_rounds} consecutive rounds produced nothing faster "
                "and the profile carries no speed-of-light metric to say why; "
                "stopping on the loop's own evidence rather than continuing "
                "blind"
                )
        return ""
    if room > HEADROOM_STOP:
        # Room left by the hardware metric: not done, regardless of PyTorch.
        return ""
    metric_side = (
        f"the binding unit is {saturation:.1f}% busy, leaving {room:.2f}x to "
        "the roofline"
        )
    if not reference_ms:
        if stale_rounds >= STALE_ROUNDS_LIMIT:
            return (
                f"{metric_side}, which is close to the limit, and "
                f"{stale_rounds} consecutive rounds produced nothing faster; "
                "no reference time is configured to cross-check that"
                )
        return ""
    if current_e2e > reference_ms:
        return ""
    if stale_rounds < STALE_ROUNDS_LIMIT:
        # Saturated and at reference parity are both measurements of the
        # current implementation, and both can be read wrong: a kernel that
        # amplifies its traffic saturates its unit too, and a matched
        # reference may itself be weak. Before calling the operator done the
        # loop has to have worked its angles on this base and had none of
        # them produce anything faster.
        return ""
    return (
        f"{metric_side}, and it takes {current_e2e:.6f} ms, no more than the "
        f"{reference_ms:.6f} ms of PyTorch eager (TF32); {stale_rounds} "
        "consecutive rounds under this metric produced nothing faster. The "
        "hardware metric, the reference, and the loop's own record agree "
        "this operator is at its limit"
        )
def ncu_degraded_stop_reason(
    *,
    ncu_failures: int,
    reference_ms: Optional[float],
    current_e2e: Optional[float],
    stale_rounds: int,
    failures: int = 5,
    stale_rounds_limit: int = 1,
    ) -> str:
    """Early stop when NCU is degraded and reference parity is reached.

    All four facts must hold: consecutive NCU failures >= failures, a
    reference time exists, current e2e <= reference, and stale rounds >=
    stale_rounds_limit.
    """
    if ncu_failures < failures:
        return ""
    if not reference_ms or reference_ms <= 0:
        return ""
    if not current_e2e or current_e2e <= 0:
        return ""
    if current_e2e > reference_ms:
        return ""
    if stale_rounds < stale_rounds_limit:
        return ""
    return (
        f"NCU 持续失败 ({ncu_failures} consecutive NCU failures, "
        f"threshold {failures}); 已达参考时间 "
        f"({current_e2e:.6f} ms <= {reference_ms:.6f} ms PyTorch eager "
        f"(TF32)); 无新提交 ({stale_rounds} stale rounds, threshold "
        f"{stale_rounds_limit})"
    )


def reference_parity_reason(
    ncu_summary: str, current_e2e: Optional[float], reference_ms: Optional[float]
    ) -> str:
    """Backwards-compatible wrapper around ``stop_reason``."""
    return stop_reason(ncu_summary, current_e2e, reference_ms)
def render_metric_table(
    deltas: dict,
    moved: dict,
    base_kernels: tuple | list = (),
    candidate_kernels: tuple | list = (),
    ) -> str:
    """Base vs candidate for the compared metrics, most relevant first.
    ``base_kernels`` / ``candidate_kernels`` name the kernels each side's
    profile measured. When they differ (the candidate renamed, rewrote, or
    replaced the base's top kernel, or a different kernel took over as the
    heaviest), the header says so explicitly: comparing different kernels
    is legitimate — it usually means the optimized kernel dropped out of
    the top spot — but the reader must know the columns are not the same
    kernel.
    """
    order = [label for label in KEY_METRICS if label in deltas]
    order += [label for label in deltas if label not in order]
    # Metrics that changed come first; unchanged ones are kept for reference.
    order.sort(key=lambda label: deltas[label][2] == 0)
    if not order:
        return ""
    lines: list[str] = []
    base_names = [str(k) for k in (base_kernels or ())]
    cand_names = [str(k) for k in (candidate_kernels or ())]
    if base_names or cand_names:
        lines.append(f" measured kernels (base): {', '.join(base_names) or '?'}")
        lines.append(
            f" measured kernels (candidate): "
            f"{', '.join(cand_names) or '?'}"
            )
        if base_names and cand_names and base_names != cand_names:
            lines.append(
                " NOTE: the two sides profiled DIFFERENT kernels — the "
                "base's top kernel is not the candidate's top kernel. "
                "This usually means the optimized kernel is no longer the "
                "heaviest (a takeover by another kernel), or it was "
                "rewritten/renamed; compare the columns as 'the previous "
                "hotspot vs the new hotspot', not as one kernel before "
                "and after."
                )
    lines.append(" metric | version to beat | this kernel | change")
    for label in order:
        before, after, delta = deltas[label]
        if moved.get(label) is None:
            verdict = ""
        elif moved[label]:
            verdict = " <- expected change"
        else:
            verdict = " <- expected to change, did not"
        lines.append(
            f" {label} | {_fmt(before)} | {_fmt(after)} | {delta:+.3f}{verdict}"
            )
    return "\n".join(lines)
def render_mechanism_check(report) -> str:
    """Which expected mechanisms the compiled code contains."""
    expected = list(report.expected)
    if not expected:
        return (
            "No specific machine-code mechanism is recorded for this "
            "strategy; nothing to confirm."
            )
    parts = []
    for feature in expected:
        found = report.features.get(feature)
        if found is None:
            parts.append(f"{feature}: unknown")
        elif found:
            parts.append(f"{feature}: found in the compiled code")
        else:
            parts.append(f"{feature}: NOT found in the compiled code")
    return "; ".join(parts) + "."
def _fmt(value: float) -> str:
    return f"{value:g}"
