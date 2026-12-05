#!/usr/bin/env python3
"""Shared-service preflight: health, GPU model detection, and SM auto-match.

The runner script only needs to provide an optional GPU_MODEL override (for
disguised names such as an H100 reporting itself as H800).  The preflight reads
``/gpu/info``, derives the form factor where possible, and maps the model to the
hardcoded compile target.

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
        return _fail(f"GPU /gpu/info lacks product_name/compute_cap: {gpu_info}")

    detected_model, detected_form = detect_model_form_factor(product_name)
    explicit_model = (args.gpu_model or "").strip().lower()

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
                "set GPU_MODEL explicitly"
            )
        model = detected_model

    spec = GPU_CAPABILITIES[model]
    form = detected_form
    if not form:
        form = spec["form_factors"][0] if len(spec["form_factors"]) == 1 else "sxm"
    if form not in spec["form_factors"]:
        return _fail(
            f"{product_name!r} resolves to form factor {form!r}, which is not "
            f"supported for {model}; supported: {', '.join(spec['form_factors'])}"
        )

    sm = spec["target"]
    if not sm:
        return _fail(f"{model} has no hardcoded compile target")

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
