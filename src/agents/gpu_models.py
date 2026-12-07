"""Hardcoded GPU model metadata: compute capability, compile target, form factors.

The hardware compute capability (for example 9.0) and the nvcc compile target
(for example sm_90a) are different things.  Hopper uses sm_90a as the target
because it covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM.  Blackwell
B100/B200 use sm_100a for tcgen05/TMEM.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional

__all__ = [
    "GPU_CAPABILITIES",
    "GpuTarget",
    "GpuTargetError",
    "detect_model_form_factor",
    "expected_compute_cap",
    "normalize_name",
    "resolve_gpu_target",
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


class GpuTargetError(ValueError):
    """The GPU target cannot be validated against GPU_CAPABILITIES."""


@dataclass(frozen=True)
class GpuTarget:
    """Validated GPU target for the runner."""

    model: str
    form_factor: str
    sm: str
    warning: str | None = None


def resolve_gpu_target(
    product_name: str, actual_cap: str, explicit_model: str = ""
) -> GpuTarget:
    """Resolve and validate a GPU target purely from GPU_CAPABILITIES.

    Three checks: the model must be known (an unmatched device name requires
    an explicit ``GPU_MODEL``), the form factor must be supported, and the
    machine's compute capability must agree with the table.  When the table
    does not declare a capability (b300), the capability implied by the SM
    target is used; if it cannot be inferred the check is skipped.  The nvcc
    arch list is deliberately not consulted: nvcc only lists base
    architectures (``compute_90``), never ``a`` variants, so it cannot
    validate targets such as ``sm_90a``.
    """
    detected_model, detected_form = detect_model_form_factor(product_name)
    explicit = (explicit_model or "").strip().lower()

    if explicit:
        if explicit not in GPU_CAPABILITIES:
            raise GpuTargetError(
                f"unknown GPU_MODEL={explicit!r}; known: "
                + ", ".join(sorted(GPU_CAPABILITIES))
            )
        model = explicit
        warning = None
        if detected_model and detected_model != model:
            warning = (
                f"NOTE: service reports {product_name!r} -> {detected_model}; "
                f"using explicit GPU_MODEL={model}"
            )
    else:
        if not detected_model:
            raise GpuTargetError(
                f"cannot match a known GPU model from {product_name!r}; "
                "set GPU_MODEL explicitly"
            )
        model = detected_model
        warning = None

    spec = GPU_CAPABILITIES[model]
    form = detected_form
    if not form:
        factors = spec["form_factors"]
        form = factors[0] if len(factors) == 1 else "sxm"
    if form not in spec["form_factors"]:
        raise GpuTargetError(
            f"{product_name!r} resolves to form factor {form!r}, which is not "
            f"supported for {model}; supported: "
            f"{', '.join(spec['form_factors'])}"
        )

    sm = spec["target"]
    if not sm:
        raise GpuTargetError(f"{model} has no hardcoded compile target")

    expected_cap = spec["compute_cap"]
    if expected_cap:
        if actual_cap != expected_cap:
            raise GpuTargetError(
                f"compute capability mismatch for {model}: service reports "
                f"{actual_cap}, expected {expected_cap}"
            )
    else:
        target_cap = expected_compute_cap(sm)
        if target_cap and actual_cap != target_cap:
            raise GpuTargetError(
                f"compute capability mismatch for {model}: service reports "
                f"{actual_cap}, GPU_SM={sm} implies {target_cap}"
            )

    return GpuTarget(
        model=model, form_factor=form, sm=sm, warning=warning
    )
