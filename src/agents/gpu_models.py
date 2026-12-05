"""Hardcoded GPU model metadata: compute capability, compile target, form factors.

The hardware compute capability (for example 9.0) and the nvcc compile target
(for example sm_90a) are different things.  Hopper uses sm_90a as the target
because it covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM.  Blackwell
B100/B200 use sm_100a for tcgen05/TMEM.
"""
from __future__ import annotations

import re
from typing import Optional

__all__ = [
    "GPU_CAPABILITIES",
    "detect_model_form_factor",
    "expected_compute_cap",
    "normalize_name",
]

# model -> hardware compute capability, preferred compile target, supported forms.
# B300's official datasheet does not state compute capability or target, so both
# are None and the preflight requires an explicit, toolchain-verified GPU_SM.
GPU_CAPABILITIES = {
    "a100": {"compute_cap": "8.0", "target": "sm_80", "form_factors": ("sxm", "pcie")},
    "a800": {"compute_cap": "8.0", "target": "sm_80", "form_factors": ("sxm", "pcie")},
    "h100": {"compute_cap": "9.0", "target": "sm_90a", "form_factors": ("sxm", "pcie")},
    "h200": {"compute_cap": "9.0", "target": "sm_90a", "form_factors": ("sxm", "pcie")},
    "h800": {"compute_cap": "9.0", "target": "sm_90a", "form_factors": ("sxm", "pcie")},
    "h20": {"compute_cap": "9.0", "target": "sm_90a", "form_factors": ("sxm",)},
    "b100": {"compute_cap": "10.0", "target": "sm_100a", "form_factors": ("sxm",)},
    "b200": {"compute_cap": "10.0", "target": "sm_100a", "form_factors": ("sxm",)},
    # Official Blackwell Ultra datasheet does not state compute capability; the
    # sm_103a target follows the "use the a-variant when supported" policy and
    # must still be verified against the installed nvcc.
    "b300": {"compute_cap": None, "target": "sm_103a", "form_factors": ("sxm",)},
    "a40": {"compute_cap": "8.6", "target": "sm_86", "form_factors": ("pcie",)},
    "l40": {"compute_cap": "8.9", "target": "sm_89", "form_factors": ("pcie",)},
    "l40s": {"compute_cap": "8.9", "target": "sm_89", "form_factors": ("pcie",)},
    "rtx_a6000": {"compute_cap": "8.6", "target": "sm_86", "form_factors": ("pcie",)},
    "rtx_6000_ada": {"compute_cap": "8.9", "target": "sm_89", "form_factors": ("pcie",)},
    "rtx_pro_6000": {"compute_cap": "12.0", "target": "sm_120", "form_factors": ("pcie",)},
}

# Match against a normalized product name (lowercase, non-alphanumerics -> space).
# Longest tokens first so "l40s" wins over "l40" and "rtx pro 6000" wins over
# any shorter RTX token.
_MODEL_TOKENS = (
    ("rtx pro 6000", "rtx_pro_6000"),
    ("rtx 6000 ada", "rtx_6000_ada"),
    ("rtx a6000", "rtx_a6000"),
    ("a100", "a100"),
    ("a800", "a800"),
    ("h100", "h100"),
    ("h200", "h200"),
    ("h800", "h800"),
    ("h20", "h20"),
    ("b100", "b100"),
    ("b200", "b200"),
    ("b300", "b300"),
    ("a40", "a40"),
    ("l40s", "l40s"),
    ("l40", "l40"),
)


def normalize_name(name: str) -> str:
    """Lowercase and fold non-alphanumeric characters to single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def detect_model_form_factor(product_name: str):
    """Return ``(model, form_factor)`` parsed from a device product name.

    Returns ``(None, None)`` when the model is unknown.  Form-factor inference:
    explicit ``SXM`` -> sxm; ``NVL``/``PCIe`` -> pcie; otherwise a single-form
    model uses its only form and a dual-form model defaults to sxm (H100/H800/
    H200 SXM names usually omit the ``SXM`` token).
    """
    name = normalize_name(product_name)
    if not name:
        return None, None

    model = None
    for token, canonical in _MODEL_TOKENS:
        if token in name:
            model = canonical
            break
    if model is None:
        return None, None

    if "sxm" in name:
        form = "sxm"
    elif "nvl" in name or "pcie" in name:
        form = "pcie"
    else:
        factors = GPU_CAPABILITIES[model]["form_factors"]
        form = factors[0] if len(factors) == 1 else "sxm"
    return model, form


def expected_compute_cap(sm: str) -> Optional[str]:
    """Map a compile target to the hardware capability string.

    ``sm_86`` -> 8.6, ``sm_90a`` -> 9.0, ``sm_100a`` -> 10.0, ``sm_120`` -> 12.0.
    """
    match = re.fullmatch(r"sm_(\d+)([a-z]?)", (sm or "").strip())
    if not match:
        return None
    digits = match.group(1)
    if len(digits) < 2:
        return None
    return f"{digits[:-1]}.{digits[-1]}"
