#!/usr/bin/env python3
"""Shared-service preflight: health, GPU model detection, and SM auto-match.

The runner script only needs to provide an optional GPU_MODEL override (for
disguised names such as an H100 reporting itself as H800).  The preflight reads
``/gpu/info``, derives the form factor where possible, and maps the model to the
hardcoded compile target from ``GPU_CAPABILITIES``.  It deliberately does not
consult the compile service's nvcc arch list, which only contains base
architectures (compute_90) and never the a-variants (compute_90a) used by
Hopper/Blackwell targets.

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
    GpuTargetError,
    resolve_gpu_target,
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

    # /info is display-only.  The preflight must not validate the nvcc arch
    # list: nvcc only lists base architectures (compute_90), never the a
    # variants (compute_90a) that Hopper/Blackwell targets use.
    try:
        compile_info = _get_json(f"{compile_url}/info", args.timeout)
    except Exception as exc:
        print(f"NOTE: compile /info unavailable: {exc}", file=sys.stderr)
        compile_info = {}

    product_name = str(gpu_info.get("product_name") or "").strip()
    actual_cap = str(gpu_info.get("compute_cap") or "").strip()
    if not product_name or not actual_cap:
        return _fail(f"GPU /gpu/info lacks product_name/compute_cap: {gpu_info}")

    try:
        target = resolve_gpu_target(
            product_name, actual_cap, explicit_model=args.gpu_model
        )
    except GpuTargetError as exc:
        return _fail(str(exc))
    if target.warning:
        print(target.warning, file=sys.stderr)

    print(f"GPU service: {product_name} (compute {actual_cap})", file=sys.stderr)
    print(
        f"Resolved target: GPU_MODEL={target.model} "
        f"GPU_FORM_FACTOR={target.form_factor} GPU_SM={target.sm}",
        file=sys.stderr,
    )
    print(
        f"Compile service: {compile_info.get('nvcc_version', 'unknown')}",
        file=sys.stderr,
    )
    print(f"GPU_MODEL={target.model}")
    print(f"GPU_FORM_FACTOR={target.form_factor}")
    print(f"GPU_SM={target.sm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
