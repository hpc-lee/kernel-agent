"""Deterministic digest of a single NCU profile.

This module reads the summary text produced by
``profiling.KernelProfiler._build_ncu_summary`` (labels such as
"Compute (SM) throughput: 62.0 %") and renders a compact, purely factual
view for the bottleneck diagnosis prompt: the dtype and operator, which
pipe is legal for that dtype, the headline throughput and occupancy
readings, the pipe and bank-conflict readings, the dominant stall, and the
concrete items that may still have headroom.  It draws no ceiling or
pass/fail judgement.

Removal-candidate hints (documented once, here):

- ``LOW_OCCUPANCY_PCT = 25.0``: below one quarter of the warp slots,
  latency hiding is usually improvable (smaller tiles, fewer registers,
  more blocks).
- Bank conflicts are judged by their rate, not their count:
  ``conflicts / warp instructions`` above ``CONFLICT_RATIO_LIMIT`` is
  listed only when ``memory(SOL)`` is the binding pipeline (a DRAM-bound
  kernel's shared-memory conflicts do not affect its limiter).  Without an
  instruction count the ratio cannot be normalized, so a positive count is
  listed (conservative).
- Any positive register-spill traffic is listed.
- ``waves_per_SM < 1`` means the grid cannot fill one wave, a tail effect.

Coalescing is not judged here: the sectors-per-request optimum depends on
the access width (float/float2/float4), and NCU ADVICE reports uncoalesced
accesses directly.

Missing metrics simply drop the corresponding hint; this function never
raises on malformed input.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["ProfileDigest", "digest_profile"]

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
class ProfileDigest:
    """One profile digest, renderable into a prompt."""

    dtype: str
    operator_type: str
    lane_text: str
    context: str
    pipe_text: str
    top_stall: str
    removal_candidates: tuple[str, ...]

    def render(self) -> str:
        lines = ["Profiler digest (deterministic):"]
        operator = self.operator_type or "unknown"
        lines.append(f"- dtype={self.dtype}, operator={operator}")
        if self.lane_text:
            lines.append(f"- lane: {self.lane_text}")
        if self.context:
            lines.append(f"- {self.context}")
        if self.pipe_text:
            lines.append(f"- {self.pipe_text}")
        if self.top_stall:
            lines.append(f"- top stall: {self.top_stall}")
        if self.removal_candidates:
            lines.append("- removal candidates:")
            lines.extend(
                f"  - {candidate}" for candidate in self.removal_candidates
            )
        else:
            lines.append("- removal candidates: none")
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
    # Take the leading number only; a bare float() would reject the row.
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


def digest_profile(
    ncu_summary: str, dtype: str, operator_type: str
) -> ProfileDigest:
    """Summarize one NCU profile into a ``ProfileDigest``.

    ``ncu_summary`` is the text rendered by profiling.py; ``dtype`` is one of
    ``"fp16" | "bf16" | "fp32"``; ``operator_type`` is ``"gemm" | "conv" |
    ""`` (other model-reported types are treated as non-tensor math).
    Malformed or metric-poor input yields a digest with the readings that
    could be parsed instead of raising.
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
    fma = _get(metrics, "FMA (FP32) pipe utilization")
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
    context = ", ".join(context_bits)

    pipe_bits = []
    if tensor is not None:
        pipe_bits.append(f"tensor core {_fmt(tensor)}%")
    if fma is not None:
        pipe_bits.append(f"FMA(FP32) {_fmt(fma)}%")
    if bank is not None:
        if instructions:
            pipe_bits.append(
                f"shared bank conflicts {bank / instructions:.4f}/warp-inst"
            )
        else:
            pipe_bits.append(f"shared bank conflicts {bank:g}")
    pipe_text = ", ".join(pipe_bits)

    # The binding pipeline is still needed to decide whether a bank-conflict
    # rate can affect the limiter; it is not scored against any threshold.
    candidates: list[tuple[float, str]] = []
    if tensor_op and dtype in _TENSOR_DTYPES and tensor is not None:
        candidates.append((tensor, "tensor"))
    if fma is not None:
        candidates.append((fma, "FMA"))
    if compute is not None:
        candidates.append((compute, "compute"))
    if memory is not None:
        candidates.append((memory, "memory(SOL)"))
    if dram is not None:
        candidates.append((dram, "DRAM"))

    legal_pct = max((value for value, _ in candidates), default=None)
    compute_side = [
        value for value, key in candidates if key in ("tensor", "FMA", "compute")
    ]
    bandwidth = [
        value
        for value, key in candidates
        if key in ("memory(SOL)", "DRAM")
    ]
    bandwidth_max = max(bandwidth) if bandwidth else None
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
        binding = "DRAM"
    elif legal_pct is not None:
        binding = next(
            key for value, key in candidates if value == legal_pct
        )
    else:
        binding = "unknown"

    lane_text = ""
    if tensor_op and tensor is not None:
        if dtype in _TENSOR_DTYPES:
            lane_text = (
                f"tensor core pipe is the legal pipeline for {dtype} "
                f"{operator_type} (utilization {_fmt(tensor)}%)"
            )
        elif tensor == 0.0:
            # fp32: the FMA pipe is the baseline; a completely idle tensor
            # pipe means the TF32 lane change is available.
            lane_text = (
                f"tensor pipe idle at {_fmt(tensor)}%; on an fp32 "
                f"{operator_type} this is a lane change (TF32 tensor cores)"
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

    removal: list[str] = []
    if occupancy is not None and occupancy < LOW_OCCUPANCY_PCT:
        removal.append(
            f"occupancy {_fmt(occupancy)}% below {LOW_OCCUPANCY_PCT:g}%"
        )
    if bank is not None and bank > 0 and binding == "memory(SOL)":
        ratio = (bank / instructions) if instructions else None
        if ratio is None or ratio > CONFLICT_RATIO_LIMIT:
            if ratio is not None:
                removal.append(
                    f"shared memory bank conflicts {ratio:.4f}/warp-inst"
                )
            else:
                removal.append(
                    f"shared memory bank conflicts {bank:g} conflicts "
                    "(instruction count missing)"
                )
    if spills and any(value > 0 for value in spills):
        busy = max(spills)
        removal.append(
            f"register spills: {busy:g} sector(s) of local memory traffic"
        )
    if waves is not None and waves < 1.0:
        removal.append(f"tail effect: {waves:g} waves/SM")

    return ProfileDigest(
        dtype=dtype,
        operator_type=operator_type,
        lane_text=lane_text,
        context=context,
        pipe_text=pipe_text,
        top_stall=top_stall,
        removal_candidates=tuple(removal),
    )
