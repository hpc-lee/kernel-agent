"""Optional analytic roofline evidence for one operator.

Reads a precomputed roofline JSON once at agent startup and formats one
evidence line for the current version's measured e2e time.  The line is
informational only: it never participates in stopping or commit decisions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

__all__ = ["RooflineError", "load_roofline_row", "roofline_text"]

_REQUIRED_ROW_FIELDS = (
    "flops",
    "dram_bytes",
    "ai",
    "engine",
    "roofline_ms",
    "bound",
)


class RooflineError(ValueError):
    """The roofline file is missing, malformed, or has an invalid row."""


def _number(row: dict, key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise RooflineError(f"invalid roofline field {key!r}") from exc
    if isinstance(row.get(key), bool):
        raise RooflineError(f"invalid roofline field {key!r}")
    return value


def load_roofline_row(path: str, operator_dir: str) -> Optional[dict]:
    """Return the validated row matching ``operator_dir``, or None.

    Raises ``RooflineError`` for an unreadable/invalid file or a matched
    row missing required fields, so the caller can warn once and skip.
    """
    if not path or not operator_dir:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise RooflineError(f"cannot read roofline file {path}: {exc}") from exc
    try:
        payload = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise RooflineError(f"invalid roofline JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RooflineError(f"roofline file must contain a JSON object: {path}")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise RooflineError(f"roofline file is missing a rows list: {path}")
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("operator") != operator_dir:
            continue
        missing = [key for key in _REQUIRED_ROW_FIELDS if key not in row]
        if missing:
            raise RooflineError(
                f"roofline row for {operator_dir} is missing fields: "
                + ", ".join(missing)
            )
        data = {
            "operator": operator_dir,
            "flops": _number(row, "flops"),
            "dram_bytes": _number(row, "dram_bytes"),
            "ai": _number(row, "ai"),
            "engine": str(row.get("engine") or "").strip(),
            "roofline_ms": _number(row, "roofline_ms"),
            "bound": str(row.get("bound") or "").strip(),
        }
        if not data["engine"] or not data["bound"]:
            raise RooflineError(
                f"roofline row for {operator_dir} has empty engine/bound"
            )
        if data["roofline_ms"] <= 0:
            raise RooflineError(
                f"roofline row for {operator_dir} has non-positive roofline_ms"
            )
        data["semantic"] = str(row.get("semantic") or "")
        data["memory_bound_ms"] = row.get("memory_bound_ms")
        data["compute_bound_ms"] = row.get("compute_bound_ms")
        return data
    return None


def _fmt(value: float) -> str:
    return f"{float(value):.12g}"


def roofline_text(row: Optional[dict], current_ms: Optional[float]) -> str:
    """One analytic-roofline evidence line, or "" when unavailable."""
    if not isinstance(row, dict) or not current_ms or current_ms <= 0:
        return ""
    try:
        dram_gb = float(row["dram_bytes"]) / 1e9
        flops_g = float(row["flops"]) / 1e9
        ai = float(row["ai"])
        roofline_ms = float(row["roofline_ms"])
        engine = str(row["engine"])
        bound = str(row["bound"])
    except (KeyError, TypeError, ValueError):
        return ""
    if roofline_ms <= 0 or not engine or not bound:
        return ""
    if bound == "compute":
        bound = f"compute:{engine}"
    ratio = float(current_ms) / roofline_ms
    return (
        f"Analytic roofline: at least {_fmt(dram_gb)} GB must cross DRAM "
        f"and {_fmt(flops_g)} GFLOP must be computed (AI {_fmt(ai)} "
        f"FLOP/B, {engine} engine), so no implementation can beat "
        f"{_fmt(roofline_ms)} ms; the binding limit is {bound}. The current "
        f"version takes {_fmt(current_ms)} ms, {ratio:.1f}x the roofline."
    )
