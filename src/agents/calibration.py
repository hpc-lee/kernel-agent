"""Per-GPU timing calibration: measured noise, not a hand-written constant.

A calibration file is produced by ``scripts/calibrate_gpu.py`` on the target
GPU. It records the spread of paired median timings for unchanged seed
kernels, which is the same statistic the commit confirmation uses. The agent
uses ``suggested_gate`` when the file exists and falls back to the config
threshold ("uncalibrated") otherwise.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from ..config import config

__all__ = [
    "DEFAULT_ROOT",
    "aggregate_ratios",
    "calibration_path",
    "load_calibration",
    "paired_ratio",
    "percentile",
    "suggested_gate",
]

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "knowledge_base" / "gpu"


def calibration_path(
    gpu_model: str,
    gpu_form_factor: str = "",
    root: Path = DEFAULT_ROOT,
) -> Path:
    name = f"{gpu_model}_{gpu_form_factor}" if gpu_form_factor else gpu_model
    return Path(root) / f"{name}_calibration.json"


def paired_ratio(values: list[float]) -> float:
    """Spread of two equal halves of the same-code timings.

    The first half plays the incumbent and the second the candidate; both are
    the same binary, so any ratio above 1 is measurement noise. Using medians
    mirrors the commit-confirmation statistic.
    """
    if len(values) < 2:
        raise ValueError("need at least two timings for a paired ratio")
    half = len(values) // 2
    first = statistics.median(values[:half])
    second = statistics.median(values[half:])
    if first <= 0 or second <= 0:
        raise ValueError("timings must be positive")
    ratio = first / second
    return max(ratio, 1.0 / ratio)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; small calibration samples make p95 = max."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(len(ordered), rank) - 1]


def suggested_gate(noise_p95: float, floor: float | None = None) -> float:
    """One percentage point above the measured p95, never below the floor."""
    if floor is None:
        floor = float(config.COMMIT_SPEEDUP_THRESHOLD)
    return round(max(floor, round(noise_p95, 2) + 0.01), 2)


def aggregate_ratios(ratios: list[float]) -> dict:
    return {
        "samples": len(ratios),
        "noise_p95": percentile(ratios, 95),
        "noise_max": max(ratios),
    }


def load_calibration(
    gpu_model: str,
    gpu_form_factor: str = "",
    root: Path = DEFAULT_ROOT,
) -> dict | None:
    """Return the parsed calibration, or None when absent/invalid."""
    path = calibration_path(gpu_model, gpu_form_factor, root)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        gate = float(raw["suggested_gate"])
        noise = float(raw["noise_p95"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if gate <= 1.0 or noise <= 0.0:
        return None
    raw.setdefault("source", str(path))
    return raw
