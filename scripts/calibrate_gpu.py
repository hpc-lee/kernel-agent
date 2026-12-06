#!/usr/bin/env python3
"""Measure timing noise on the current GPU and write a calibration file.

The commit confirmation alternates incumbent/candidate re-runs and compares
medians. This script repeats the same statistic on unchanged seed kernels, so
the measured spread is the noise floor of that decision. The output is
``knowledge_base/gpu/<model>_<form>_calibration.json``; without it the agent
uses the config gate and logs "uncalibrated".

Run it on the target GPU through the shared compile/GPU services:

    python scripts/calibrate_gpu.py \
        /data/lihl/code/kernel-cuda-init/level1-oneshape/021_Sigmoid \
        /data/lihl/code/kernel-cuda-init/level1-oneshape/003_Batched_matrix_multiplication \
        /data/lihl/code/kernel-cuda-init/level1-oneshape/050_conv_standard_2D__square_input__square_kernel
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.adapters import compile_cu, run_gpu_executable  # noqa: E402
from src.agents.calibration import (  # noqa: E402
    aggregate_ratios,
    calibration_path,
    paired_ratio,
    suggested_gate,
)
from src.agents.protocol import e2e_geomean, parse_bench_lines  # noqa: E402
from src.config import config  # noqa: E402
from src.resources import TCPClient  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def calibrate_operator(
    operator_path: Path, runs: int, gpu_sm: str, timeout: float
) -> dict:
    init_path = operator_path / "init.cu"
    driver_path = operator_path / "driver.cpp"
    if not init_path.exists() or not driver_path.exists():
        raise SystemExit(
            f"{operator_path}: expected init.cu and driver.cpp"
        )
    binary = await compile_cu(
        driver_path,
        init_path,
        gpu_sm,
        timeout=600,
        job_name=f"{operator_path.name} (calibration)",
        inject_stress=False,
    )
    timings: list[float] = []
    try:
        for run in range(1, runs + 1):
            stdout, _ = await run_gpu_executable(
                Path(binary),
                timeout,
                job_name=f"{operator_path.name} calibration run {run}",
            )
            timings.append(e2e_geomean(parse_bench_lines(stdout)))
    finally:
        Path(binary).unlink(missing_ok=True)
    return {
        "operator": operator_path.name,
        "driver_sha256": _sha256(driver_path),
        "init_sha256": _sha256(init_path),
        "timings_ms": timings,
        "median_ms": statistics.median(timings),
        "paired_ratio": paired_ratio(timings),
    }


async def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("operator_paths", nargs="+", type=Path)
    parser.add_argument("--gpu-model", default=config.GPU_MODEL)
    parser.add_argument("--gpu-form", default=config.GPU_FORM_FACTOR)
    parser.add_argument("--gpu-sm", default=config.GPU_SM)
    parser.add_argument(
        "--runs",
        type=int,
        default=6,
        help="timings per operator, split into two equal halves (default 6)",
    )
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="default: knowledge_base/gpu/<model>_<form>_calibration.json",
    )
    args = parser.parse_args()

    if not args.gpu_model or not args.gpu_sm:
        parser.error("--gpu-model and --gpu-sm are required (or set them in .env)")
    if args.runs < 4 or args.runs % 2:
        parser.error("--runs must be an even number >= 4")

    records = []
    for operator_path in args.operator_paths:
        print(f"Calibrating {operator_path.name}...", flush=True)
        records.append(
            await calibrate_operator(
                operator_path, args.runs, args.gpu_sm, args.timeout
            )
        )

    ratios = [record["paired_ratio"] for record in records]
    summary = aggregate_ratios(ratios)
    payload = {
        "gpu_model": args.gpu_model,
        "gpu_form_factor": args.gpu_form,
        "gpu_sm": args.gpu_sm,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "runs_per_operator": args.runs,
        "operators": records,
        **summary,
        "suggested_gate": suggested_gate(summary["noise_p95"]),
        "source": (
            "seed kernels; same-code paired medians of BENCH_LINE e2e, "
            "mirroring commit confirmation"
        ),
    }
    output = args.output or calibration_path(
        args.gpu_model, args.gpu_form
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Wrote {output}")
    return 0


def main() -> int:
    async def _run() -> int:
        try:
            return await _main()
        finally:
            await TCPClient.close_session()

    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
