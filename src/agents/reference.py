"""Reference time of PyTorch eager (fp32, TF32 on), shown to the model.

The commit gate only compares a candidate with the previous version, so
the loop cannot tell how far the current version is from a good
implementation of the same operator. A measured PyTorch eager time
supplies that distance. The reference is PyTorch eager with TF32, not
torch.compile. PyTorch eager is a reference implementation, not an
optimum: headroom is judged from the speed-of-light metric. It is
information for choosing a direction, never a commit condition.

The reference file is JSON with one row per operator directory name::

    {"gpu": "NVIDIA A40", "tf32": true, "rows": [
        {"operator": "001_Square_matrix_multiplication", "median_ms": 2.494}]}

It must be measured with PyTorch eager (not torch.compile) on the target
GPU, with the operator's shape and dtype and with TF32 enabled.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

__all__ = ["load_reference_time", "reference_text"]


def load_reference_time(path: str, operator_dir: str) -> Optional[float]:
    """Reference milliseconds for one operator, or None when unavailable."""
    if not path or not operator_dir:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload["rows"]
        for row in rows:
            if row.get("operator") == operator_dir:
                value = float(row["median_ms"])
                return value if value > 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def reference_text(reference_ms: Optional[float], current_ms: Optional[float]) -> str:
    """One measured-evidence line comparing the current version with it."""
    if not reference_ms or not current_ms or current_ms <= 0:
        return ""
    if current_ms >= reference_ms:
        relation = (
            f"{current_ms / reference_ms:.2f}x the PyTorch eager (TF32) time"
        )
        caveat = (
            "PyTorch eager is a reference implementation, not an optimum; "
            "whether headroom remains depends on the speed-of-light metric."
        )
    else:
        relation = (
            "faster than PyTorch eager (TF32) by "
            f"{reference_ms / current_ms:.2f}x"
        )
        caveat = (
            "The reference implementation is weak here; there is still "
            "headroom."
        )
    return (
        f"- PyTorch eager (TF32) reference for this operator on the same GPU: "
        f"{reference_ms:.6f} ms; the current version takes {current_ms:.6f} ms "
        f"({relation}). {caveat} It is not a commit condition."
    )
