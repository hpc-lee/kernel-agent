"""Compile and validate every level1-oneshape seed against a hardened driver.

This does not call the LLM and does not modify any operator. It is the
regression gate for the driver hardening / seed fixes.

Usage:
    GPU_SM=sm_86 COMPILE_SERVER_URL=http://localhost:2011 \
    GPU_SERVER_URL=http://localhost:2002 \
    python docs/evidence/check_seeds.py [--concurrency 4]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.adapters import compile_cu, run_gpu_executable  # noqa: E402

DEFAULT_ROOT = Path("/data/lihl/code/kernel-cuda-init/level1-oneshape")


async def check_one(directory: Path, semaphore: asyncio.Semaphore, sm: str):
    async with semaphore:
        driver = directory / "driver.cpp"
        seed = directory / "init.cu"
        if not driver.exists() or not seed.exists():
            return directory.name, "MISSING", []
        binary = None
        try:
            binary = await compile_cu(
                driver, seed, sm, timeout=600, job_name=f"seed-check {directory.name}"
            )
            stdout, stderr = await run_gpu_executable(
                Path(binary), 3600, job_name=f"seed-check {directory.name}"
            )
            scaled = [
                line.strip()
                for line in stdout.splitlines()
                if line.startswith("KB_SCALED")
            ]
            if "failed:" in stdout or "FAIL " in stdout:
                return directory.name, "FAIL", scaled + [
                    line.strip()
                    for line in stdout.splitlines()
                    if line.startswith(("FAIL ", "failed:"))
                ]
            return directory.name, "PASS", scaled
        except Exception as exc:
            return directory.name, "ERROR", [f"{type(exc).__name__}: {str(exc)[:300]}"]
        finally:
            if binary:
                Path(binary).unlink(missing_ok=True)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--sm", default=os.getenv("GPU_SM", "sm_86"))
    args = parser.parse_args()

    directories = sorted(
        d for d in args.root.iterdir() if (d / "driver.cpp").exists()
    )
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    results = await asyncio.gather(
        *(check_one(d, semaphore, args.sm) for d in directories)
    )
    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0, "MISSING": 0}
    for name, status, details in results:
        counts[status] = counts.get(status, 0) + 1
        if status != "PASS":
            print(f"{status:7s} {name}")
            for line in details:
                print(f"        {line}")
    print(
        f"seeds: {counts['PASS']} pass, {counts['FAIL']} fail, "
        f"{counts['ERROR']} error, {counts['MISSING']} missing "
        f"/ {len(results)}"
    )
    return 0 if counts["FAIL"] == 0 and counts["ERROR"] == 0 and counts["MISSING"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
