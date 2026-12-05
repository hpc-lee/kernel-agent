#!/usr/bin/env python3
"""Shared-service preflight: health, GPU model/form factor, and SM auto-match.

stdout is a small set of ``KEY=value`` assignments for the runner script to
``eval``; human-readable diagnostics go to stderr.  The script exits non-zero on
any mismatch so the caller can abort before starting optimization.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.gpu_models import (  # noqa: E402
    GPU_CAPABILITIES,
    detect_model_form_factor,
    expected_compute_cap,
)


def _get_json(url: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {body[:500]}")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:500]}") from exc
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc


def _fail(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-url", required=True)
    parser.add_argument("--gpu-url", required=True)
    parser.add_argument("--gpu-model", default="")
    parser.add_argument("--gpu-form-factor", default="")
    parser.add_argument("--gpu-sm", default="")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    compile_url = args.compile_url.rstrip("/")
    gpu_url = args.gpu_url.rstrip("/")

    try:
        compile_health = _get_json(f"{compile_url}/health", args.timeout)
        gpu_health = _get_json(f"{gpu_url}/health", args.timeout)
        compile_info = _get_json(f"{compile_url}/info", args.timeout)
        gpu_info = _get_json(f"{gpu_url}/gpu/info", args.timeout)
    except Exception as exc:
        return _fail(
            "shared service request failed: "
            f"{exc}. Start the services with scripts/start_shared_services.sh."
        )

    if compile_health.get("service") != "compile-server":
        return _fail(f"unexpected compile /health: {compile_health}")
    if gpu_health.get("service") != "gpu-server":
        return _fail(f"unexpected GPU /health: {gpu_health}")

    product_name = str(gpu_info.get("product_name") or "").strip()
    actual_cap = str(gpu_info.get("compute_cap") or "").strip()
    if not product_name or not actual_cap:
        return _fail(
            f"GPU /gpu/info lacks product_name/compute_cap: {gpu_info}"
        )

    detected_model, detected_form = detect_model_form_factor(product_name)
    explicit_model = (args.gpu_model or "").strip().lower()
    explicit_form = (args.gpu_form_factor or "").strip().lower()
    explicit_sm = (args.gpu_sm or "").strip()

    if explicit_model:
        if explicit_model not in GPU_CAPABILITIES:
            return _fail(
                f"unknown GPU_MODEL={explicit_model!r}; known: "
                + ", ".join(sorted(GPU_CAPABILITIES))
            )
        model = explicit_model
        if detected_model and detected_model != model:
            print(
                f"NOTE: service reports {product_name!r} -> {detected_model}; "
                f"using explicit GPU_MODEL={model}",
                file=sys.stderr,
            )
    else:
        if not detected_model:
            return _fail(
                f"cannot match a known GPU model from {product_name!r}; "
                "set --gpu-model explicitly"
            )
        model = detected_model

    spec = GPU_CAPABILITIES[model]
    form = explicit_form or detected_form
    if not form:
        if len(spec["form_factors"]) == 1:
            form = spec["form_factors"][0]
        else:
            return _fail(
                f"cannot determine form factor for {product_name!r}; "
                "set --gpu-form-factor"
            )
    if form not in spec["form_factors"]:
        return _fail(
            f"GPU_FORM_FACTOR={form!r} is not supported for {model}; "
            f"supported: {', '.join(spec['form_factors'])}"
        )
    if explicit_form and detected_form and explicit_form != detected_form:
        return _fail(
            f"form-factor conflict: service {product_name!r} -> {detected_form}, "
            f"script -> {explicit_form}"
        )

    sm = explicit_sm or spec["target"]
    if not sm:
        return _fail(
            f"{model} has no official compute capability/compile target in the "
            "knowledge base; verify with nvcc and pass --gpu-sm explicitly"
        )
    if not sm.startswith("sm_") or expected_compute_cap(sm) is None:
        return _fail(f"invalid GPU_SM={sm!r}; expected sm_<digits>[a]")
    if spec["target"] and sm != spec["target"]:
        return _fail(
            f"GPU_SM={sm!r} does not match the hardcoded target "
            f"{spec['target']!r} for {model}"
        )

    expected_cap = spec["compute_cap"]
    if expected_cap:
        if actual_cap != expected_cap:
            return _fail(
                f"compute capability mismatch for {model}: service reports "
                f"{actual_cap}, expected {expected_cap}"
            )
    else:
        target_cap = expected_compute_cap(sm)
        if target_cap and actual_cap != target_cap:
            return _fail(
                f"compute capability mismatch for {model}: service reports "
                f"{actual_cap}, GPU_SM={sm} implies {target_cap}"
            )

    archs = set(compile_info.get("archs") or [])
    needed_arch = "compute_" + sm[len("sm_"):]
    if needed_arch not in archs:
        return _fail(
            f"compile service nvcc does not list {needed_arch}; "
            f"available: {', '.join(sorted(archs)) or '(none)'}"
        )

    print(f"GPU service: {product_name} (compute {actual_cap})", file=sys.stderr)
    print(
        f"Resolved target: GPU_MODEL={model} GPU_FORM_FACTOR={form} GPU_SM={sm}",
        file=sys.stderr,
    )
    print(
        f"Compile service: {compile_info.get('nvcc_version', 'unknown')}; "
        f"supports {needed_arch}",
        file=sys.stderr,
    )
    print(f"GPU_MODEL={model}")
    print(f"GPU_FORM_FACTOR={form}")
    print(f"GPU_SM={sm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
