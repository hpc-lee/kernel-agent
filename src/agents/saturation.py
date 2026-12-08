"""Deterministic saturation check for a single NCU profile.

This is the diagnosis lane check: it asks whether the profile shows the
kernel already using its legal hardware pipeline, so the diagnosis prompt
can distinguish a real ceiling from an available lane change.  The answer
depends on which pipe is *legal* for the operator's dtype: an fp32 GEMM that
leaves the tensor pipe idle can still change lanes (TF32 tensor cores), so
that is not a ceiling; an fp16 GEMM whose tensor pipe is saturated is.  This
module reads the summary text produced by
``profiling.KernelProfiler._build_ncu_summary`` (labels such as
"Compute (SM) throughput: 62.0 %"), decides the legal pipe from
``dtype``/``operator_type``, and lists the removable blockers that remain.

Thresholds (documented once, here):

- ``CEILING_PCT = 85.0`` and ``DRAM_CEILING_PCT = 78.0``: the practical
  ceiling is chosen per profile from the pipeline that actually binds.
  The company's measured calibration puts the sustained compute/tensor
  ceiling at 85 % of peak and the DRAM bandwidth ceiling at 78 %: a
  memory-bound kernel legitimately reaches a lower fraction of the
  theoretical DRAM peak because of refresh, protocol overhead and partition
  camping.  Whichever pipeline is binding contributes its own threshold -- the
  two are never collapsed into a single lower bar.
- ``LOW_OCCUPANCY_PCT = 25.0``: below one quarter of the warp slots, latency
  hiding is usually improvable (smaller tiles, fewer registers, more blocks),
  so it is a removable blocker rather than a ceiling.
- An idle tensor pipe is ``tensor == 0.0`` exactly.  It is checked for fp32
  (an available TF32 lane change) and for fp16/bf16 (the legal tensor path).
  When DRAM binds, an idle tensor pipe does not veto saturation; the verdict
  instead explains that bandwidth is the limiter.
- Bank conflicts are judged by their rate, not their count:
  ``conflicts / warp instructions`` above ``CONFLICT_RATIO_LIMIT`` is a
  blocker only when the binding pipeline is ``memory(SOL)`` / ``L1/shared``
  (a DRAM-bound kernel's conflicts do not affect its ceiling).  Without an
  instruction count the ratio cannot be normalized, so a positive count stays
  a blocker (conservative).
- ``waves_per_SM < 1`` means the grid cannot fill one wave, a tail/underfill
  blocker.

Coalescing is not judged here: the sectors-per-request optimum depends on the
access width (float/float2/float4), and NCU ADVICE reports uncoalesced accesses
directly.  This module no longer infers it from the sectors/request ratio.

A missing blocker signal is treated conservatively: the profile cannot prove
there are no removable blockers, so the verdict is "not saturated" with an
``insufficient_ncu_metrics`` blocker.  This function never raises on malformed
input.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["SaturationVerdict", "check_saturation"]

CEILING_PCT = 85.0
DRAM_CEILING_PCT = 78.0
LOW_OCCUPANCY_PCT = 25.0
# Conflicts per warp instruction, not an absolute count: the same 244k
# conflicts are noise across 1.2e9 instructions and fatal across 1e4.
CONFLICT_RATIO_LIMIT = 0.01

_TENSOR_DTYPES = ("fp16", "bf16")
_TENSOR_OPERATORS = ("gemm", "conv")
_MULTI_PROFILE_MARKER = "NCU PROFILE — KERNEL"

# Greedy label: metric labels may themselves contain a colon
# ("Stall: long scoreboard (memory latency): 20.5 %").
_LINE_RE = re.compile(r"^\s*(?P<label>.+):\s*(?P<value>.*?)\s*$")


@dataclass(frozen=True)
class SaturationVerdict:
    """Result of one saturation check, renderable into a prompt."""

    saturated: bool
    blockers: tuple[str, ...]
    dtype: str
    operator_type: str
    legal_pipeline: str
    legal_pct: float | None
    ceiling_pct: float
    ceiling_name: str
    context: str
    top_stall: str
    lane_text: str
    reason: str

    def render(self) -> str:
        lines = ["Saturation check (deterministic):"]
        operator = self.operator_type or "unknown"
        lines.append(f"- dtype={self.dtype}, operator={operator}")
        if self.lane_text:
            lines.append(f"- lane: {self.lane_text}")
        if self.legal_pct is not None:
            lines.append(
                f"- legal pipeline {self.legal_pipeline}: "
                f"{self.legal_pct:.1f}% (ceiling threshold "
                f"{self.ceiling_pct:g}% {self.ceiling_name})"
            )
        if self.context:
            lines.append(f"- {self.context}")
        if self.top_stall:
            lines.append(f"- top stall: {self.top_stall}")
        if self.blockers:
            lines.append("- blockers:")
            lines.extend(f"  - {blocker}" for blocker in self.blockers)
        else:
            lines.append("- blockers: none")
        verdict = "SATURATED" if self.saturated else "NOT SETTLED"
        lines.append(f"- verdict: {verdict} ({self.reason})")
        return "\n".join(lines)


def _normalize_dtype(dtype: str) -> str:
    value = (dtype or "").strip().lower()
    if value in ("fp16", "half", "float16"):
        return "fp16"
    if value in ("bf16", "bfloat16"):
        return "bf16"
    return "fp32"


def _normalize_operator(operator_type: str) -> str:
    value = (operator_type or "").strip().lower()
    if value in ("gemm", "matmul", "mm", "bmm", "einsum", "addmm", "baddbmm"):
        return "gemm"
    return value


def _metric_key(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())


def _number(value: str) -> float | None:
    text = (value or "").strip().replace(",", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    # Metric values carry a unit suffix ("4 sector", "5139098 cycle").
    # Take the leading number only; a bare float() would reject the row and
    # the missing metric would then be reported as a blocker.
    match = re.match(r"-?[\d.]+(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _first_profile(summary: str) -> str:
    """Keep only the first (largest) kernel when several are concatenated."""
    first = summary.find(_MULTI_PROFILE_MARKER)
    if first == -1:
        return summary
    second = summary.find(
        _MULTI_PROFILE_MARKER, first + len(_MULTI_PROFILE_MARKER)
    )
    if second == -1:
        return summary
    return summary[first:second]


def _get(metrics: dict, *labels: str) -> float | None:
    for label in labels:
        key = _metric_key(label)
        if key in metrics:
            return metrics[key]
    return None


def _spill_values(metrics: dict) -> list[float]:
    return [
        value
        for key, value in metrics.items()
        if "register spills" in key or "register spill" in key
    ]


def _fmt(value: float) -> str:
    return f"{value:.1f}"


def check_saturation(
    ncu_summary: str, dtype: str, operator_type: str
) -> SaturationVerdict:
    """Classify one NCU profile as at-ceiling or still removable.

    ``ncu_summary`` is the text rendered by profiling.py; ``dtype`` is one of
    ``"fp16" | "bf16" | "fp32"``; ``operator_type`` is ``"gemm" | "conv" |
    ""`` (other model-reported types are treated as non-tensor math).
    Malformed or metric-poor input returns ``saturated=False`` with an
    ``insufficient_ncu_metrics`` blocker instead of raising.
    """
    dtype = _normalize_dtype(dtype)
    operator_type = _normalize_operator(operator_type)
    summary = _first_profile(ncu_summary or "")

    metrics: dict[str, float] = {}
    stalls: list[tuple[str, float]] = []
    for line in summary.splitlines():
        match = _LINE_RE.match(line)
        if not match:
            continue
        label = match.group("label").strip()
        value = _number(match.group("value"))
        if value is None:
            continue
        metrics[_metric_key(label)] = value
        if label.lower().startswith("stall:"):
            stalls.append((label, value))

    tensor_op = operator_type in _TENSOR_OPERATORS
    tensor = _get(metrics, "Tensor core utilization")
    compute = _get(metrics, "Compute (SM) throughput")
    memory = _get(metrics, "Memory throughput (SOL)")
    dram = _get(metrics, "DRAM throughput")
    occupancy = _get(metrics, "Achieved Occupancy")
    waves = _get(metrics, "Waves per SM")
    instructions = _get(metrics, "Warp instructions executed")
    bank = _get(metrics, "Shared memory bank conflicts")
    spills = _spill_values(metrics)
    top_stall = ""
    if stalls:
        label, value = max(stalls, key=lambda item: item[1])
        top_stall = f"{label} {_fmt(value)}%"

    def verdict(
        *,
        saturated: bool,
        blockers,
        legal_pipeline: str,
        legal_pct: float | None,
        ceiling_pct: float,
        ceiling_name: str,
        lane_text: str,
        reason: str,
    ) -> SaturationVerdict:
        context_bits = []
        for name, value in (
            ("compute(SM)", compute),
            ("memory(SOL)", memory),
            ("DRAM", dram),
            ("occupancy", occupancy),
            ("waves/SM", waves),
        ):
            if value is None:
                continue
            if name == "waves/SM":
                context_bits.append(f"{name} {value:g}")
            else:
                context_bits.append(f"{name} {_fmt(value)}%")
        return SaturationVerdict(
            saturated=saturated,
            blockers=tuple(blockers),
            dtype=dtype,
            operator_type=operator_type,
            legal_pipeline=legal_pipeline,
            legal_pct=legal_pct,
            ceiling_pct=ceiling_pct,
            ceiling_name=ceiling_name,
            context=", ".join(context_bits),
            top_stall=top_stall,
            lane_text=lane_text,
            reason=reason,
        )

    if not metrics:
        return verdict(
            saturated=False,
            blockers=[
                "insufficient_ncu_metrics: no numeric metrics found in the "
                "NCU summary"
            ],
            legal_pipeline="unknown",
            legal_pct=None,
            ceiling_pct=CEILING_PCT,
            ceiling_name="compute",
            lane_text="lane: unknown (no NCU metrics)",
            reason="the profile does not report any usable metric",
        )

    blockers: list[str] = []
    missing: list[str] = []
    lane_text = ""

    if tensor_op and tensor is None:
        missing.append("Tensor core utilization")

    # One candidate set for every operator: the tensor pipe only where it is
    # the legal lane (fp16/bf16 tensor math), plus the scalar pipes and the
    # two bandwidth readings.  The largest reading identifies the binding
    # pipeline; the ceiling is chosen from that pipeline below.
    candidates: list[tuple[float, str, str]] = []
    if tensor_op and dtype in _TENSOR_DTYPES and tensor is not None:
        candidates.append(
            (tensor, f"tensor core pipe ({dtype})", "tensor")
        )
    fma = _get(metrics, "FMA (FP32) pipe utilization")
    if fma is not None:
        candidates.append((fma, "FMA (FP32) pipe", "FMA"))
    if compute is not None:
        candidates.append((compute, "Compute (SM) throughput", "compute"))
    if memory is not None:
        candidates.append(
            (memory, "Memory bandwidth (SOL)", "memory(SOL)")
        )
    if dram is not None:
        candidates.append((dram, "DRAM bandwidth", "DRAM"))
    legal_pct = (
        max(value for value, _, _ in candidates) if candidates else None
    )

    if legal_pct is None:
        missing.append("Compute (SM) throughput / Memory throughput (SOL)")

    # Whichever pipeline binds contributes its own calibrated ceiling.  The
    # bandwidth family (Memory SOL or DRAM) binds when its reading is the
    # overall maximum; within that family the DRAM reading is the one with a
    # calibrated ceiling, and it is compared to that ceiling directly (Memory
    # SOL can stay higher because it also counts L1/L2 traffic).  A
    # compute-side reading above DRAM means the kernel is not DRAM-bound.
    compute_side = []
    if tensor_op and dtype in _TENSOR_DTYPES and tensor is not None:
        compute_side.append(tensor)
    if fma is not None:
        compute_side.append(fma)
    if compute is not None:
        compute_side.append(compute)
    bandwidth_values = [
        value for value in (memory, dram) if value is not None
    ]
    bandwidth_max = max(bandwidth_values) if bandwidth_values else None
    bandwidth_is_max = (
        bandwidth_max is not None
        and legal_pct is not None
        and abs(bandwidth_max - legal_pct) < 1e-9
    )
    dram_bound = (
        bandwidth_is_max
        and dram is not None
        and all(dram >= value for value in compute_side)
    )
    if dram_bound:
        legal_pct = dram
        legal_pipeline = "DRAM bandwidth"
        binding = "DRAM"
        ceiling_pct = DRAM_CEILING_PCT
        ceiling_name = "DRAM"
    else:
        ceiling_pct = CEILING_PCT
        ceiling_name = "compute"
        if legal_pct is not None:
            legal_pipeline, binding = next(
                (name, key)
                for value, name, key in candidates
                if value == legal_pct
            )
        else:
            legal_pipeline = "unknown"
            binding = "unknown"

    # Lane check: an idle tensor pipe (exactly 0.0%) is a blocker for fp32
    # (an available TF32 lane change) and for fp16/bf16 (the legal tensor path
    # is unused).  When DRAM binds, the idle lane does not veto saturation;
    # the verdict explains that bandwidth is the limiter instead.
    if tensor_op and tensor is not None:
        if dtype in _TENSOR_DTYPES:
            lane_text = (
                f"tensor core pipe is the legal pipeline for {dtype} "
                f"{operator_type} (utilization {_fmt(tensor)}%)"
            )
            if tensor == 0.0 and not dram_bound:
                blockers.append(
                    "tensor_pipe_idle: tensor pipe at 0.0%; the "
                    f"{dtype} {operator_type} is not using the tensor-core "
                    "path"
                )
        else:
            # fp32: the FMA pipe is the baseline; a completely idle tensor
            # pipe is an available TF32 lane change.
            if tensor == 0.0:
                lane_text = (
                    f"tensor pipe idle at {_fmt(tensor)}%; on an fp32 "
                    f"{operator_type} this is a lane change (TF32 tensor "
                    "cores), not a ceiling"
                )
                if not dram_bound:
                    blockers.append(
                        "tf32_lane_available: tensor pipe at 0.0%; an fp32 "
                        f"{operator_type} can move math to TF32 tensor cores "
                        "- this is a lane change, not a hardware ceiling"
                    )
            else:
                lane_text = (
                    f"tensor pipe active at {_fmt(tensor)}% on an fp32 "
                    f"{operator_type}; the tensor-core lane is already in use"
                )
        if dram_bound and lane_text:
            lane_text += (
                f"; DRAM bandwidth is the binding resource ({_fmt(dram)}%), "
                "not the tensor pipe"
            )
    elif not tensor_op:
        lane_text = (
            f"operator {operator_type or 'unknown'} is not tensor-core math; "
            "the lane check does not apply"
        )

    # Removable blockers.  Each blocker signal is also required: without it,
    # the profile cannot prove the blocker is absent.
    if occupancy is None:
        missing.append("Achieved Occupancy")
    elif occupancy < LOW_OCCUPANCY_PCT:
        blockers.append(
            f"low_occupancy: {_fmt(occupancy)}% < "
            f"{LOW_OCCUPANCY_PCT:g}% of peak warp slots"
        )
    if waves is None:
        missing.append("Waves per SM")
    elif waves < 1.0:
        blockers.append(
            f"tail_effect: {waves:g} waves/SM < 1.0 (the grid cannot fill "
            "one wave)"
        )
    if bank is None:
        missing.append("Shared memory bank conflicts")
    elif bank > 0:
        shared_binding = binding in ("memory(SOL)", "L1/shared")
        ratio = (bank / instructions) if instructions else None
        if shared_binding and (
            ratio is None or ratio > CONFLICT_RATIO_LIMIT
        ):
            blockers.append(
                f"shared_memory_bank_conflicts: {bank:g} conflicts"
                + (
                    f" ({ratio:.4f} per warp instruction)"
                    if ratio is not None
                    else ""
                )
                + f" > {CONFLICT_RATIO_LIMIT:g} while shared/L1 is the "
                "binding resource"
            )
    if not spills:
        missing.append(
            "Local memory load/store sectors (register spills)"
        )
    elif any(value > 0 for value in spills):
        busy = max(spills)
        blockers.append(
            f"register_spills: local memory traffic present "
            f"(largest reported value {busy:g})"
        )

    if missing:
        blockers.append(
            "insufficient_ncu_metrics: missing "
            + ", ".join(dict.fromkeys(missing))
        )

    if legal_pct is None:
        reason = "the legal-pipeline utilization was not reported"
    elif legal_pct < ceiling_pct:
        reason = (
            f"the legal pipeline is at {_fmt(legal_pct)}%, below the "
            f"{ceiling_pct:g}% {ceiling_name} ceiling"
        )
    elif blockers:
        reason = (
            f"the legal pipeline is at {_fmt(legal_pct)}%, at the "
            f"{ceiling_pct:g}% {ceiling_name} ceiling but removable blockers "
            "remain"
        )
    else:
        reason = (
            f"the legal pipeline is at {_fmt(legal_pct)}%, at the "
            f"{ceiling_pct:g}% {ceiling_name} ceiling"
        )

    saturated = (
        legal_pct is not None
        and legal_pct >= ceiling_pct
        and not blockers
    )
    return verdict(
        saturated=saturated,
        blockers=blockers,
        legal_pipeline=legal_pipeline,
        legal_pct=legal_pct,
        ceiling_pct=ceiling_pct,
        ceiling_name=ceiling_name,
        lane_text=lane_text,
        reason=reason,
    )
