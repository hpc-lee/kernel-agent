"""Standalone timing-spread measurement on the shared GPU host.

Not part of the agent. Compiles each operator's V0 once, then:

  service mode  - submits the binary through /gpu/binary. Jobs share one
                  queue and are not bound to a card, so the card is taken
                  from the response (P0-1's device field) and results are
                  grouped by it. Two phases: operators one at a time
                  (exclusive) and all four in flight (concurrent).
  local mode    - runs the compiled binary directly with
                  CUDA_VISIBLE_DEVICES=<card>. This is the only way to pin a
                  card without changing the GPU service; it measures the
                  hardware spread, not the service's own scheduling.

Writes one JSONL row per run plus a summary. Run it only when the GPU is
otherwise idle.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The shared services normally live on localhost; the runner exports real
# URLs, which take precedence.
os.environ.setdefault("COMPILE_SERVER_URL", "http://localhost:2011")
os.environ.setdefault("GPU_SERVER_URL", "http://localhost:2002")

from src.agents.adapters import compile_cu, run_gpu_executable  # noqa: E402
from src.agents.protocol import (  # noqa: E402
    e2e_geomean,
    has_passed,
    parse_bench_lines,
)

OPERATORS = [
    "003_Batched_matrix_multiplication",
    "021_Sigmoid",
    "050_conv_standard_2D__square_input__square_kernel",
    "089_cumsum",
]
OPERATOR_ROOT = Path("/data/lihl/code/kernel-cuda-init/level1-oneshape")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def operator_paths(operator: str, experiment: str, model_dir: str):
    out_root = ROOT / "output" / model_dir / experiment / operator
    kernel = out_root / "V0" / "init.cu"
    if not kernel.exists():
        kernel = out_root / "current.cu"
    driver = OPERATOR_ROOT / operator / "driver.cpp"
    if not kernel.exists() or not driver.exists():
        raise SystemExit(f"missing kernel or driver for {operator}: {kernel}, {driver}")
    return driver, kernel


def record(
    rows,
    *,
    operator,
    mode,
    phase,
    run_index,
    device,
    requested_card,
    e2e_ms,
    shapes,
    ok,
    error="",
):
    rows.append(
        {
            "time": now(),
            "operator": operator,
            "mode": mode,
            "phase": phase,
            "run": run_index,
            "device": device,
            "requested_card": requested_card,
            "e2e_ms": e2e_ms,
            "shapes": shapes,
            "ok": ok,
            "error": error or None,
        }
    )


def bench_from_stdout(stdout: str):
    bench = parse_bench_lines(stdout)
    return e2e_geomean(bench), {
        key: float(payload["e2e_ms"]) for key, payload in bench.items()
    }


async def run_service(binary: Path, job: str):
    result = await run_gpu_executable(binary, 3600, job_name=job)
    e2e, shapes = bench_from_stdout(result.stdout)
    return e2e, shapes, getattr(result, "device", None)


async def run_local(binary: Path, card: str, timeout: float = 3600):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(card)
    env.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"timeout after {timeout}s")
    text = stdout.decode("utf-8", "replace")
    if not has_passed(text):
        raise RuntimeError(
            "driver did not pass: " + text[-500:] + stderr.decode()[-500:]
        )
    e2e, shapes = bench_from_stdout(text)
    return e2e, shapes, str(card)


async def service_sweep(binaries, rows, samples, concurrency, phase):
    semaphore = asyncio.Semaphore(concurrency)

    async def one(operator, index):
        async with semaphore:
            try:
                e2e, shapes, device = await run_service(
                    binaries[operator],
                    f"timing {phase} {operator} {index}",
                )
                record(
                    rows,
                    operator=operator,
                    mode="service",
                    phase=phase,
                    run_index=index,
                    device=device,
                    requested_card=None,
                    e2e_ms=e2e,
                    shapes=shapes,
                    ok=True,
                )
            except Exception as exc:
                record(
                    rows,
                    operator=operator,
                    mode="service",
                    phase=phase,
                    run_index=index,
                    device=None,
                    requested_card=None,
                    e2e_ms=None,
                    shapes={},
                    ok=False,
                    error=str(exc),
                )

    if phase == "concurrent":
        # One run of each operator per round: the same mix the regression
        # creates when four operators are in flight.
        for index in range(samples):
            await asyncio.gather(
                *[one(operator, index) for operator in binaries]
            )
    else:
        for operator in binaries:
            for index in range(samples):
                await one(operator, index)


async def local_card_sweep(binaries, rows, cards, per_card, concurrent):
    async def one(operator, card, index):
        try:
            e2e, shapes, device = await run_local(
                binaries[operator], card
            )
            record(
                rows,
                operator=operator,
                mode="local",
                phase="concurrent" if concurrent else "exclusive",
                run_index=index,
                device=device,
                requested_card=card,
                e2e_ms=e2e,
                shapes=shapes,
                ok=True,
            )
        except Exception as exc:
            record(
                rows,
                operator=operator,
                mode="local",
                phase="concurrent" if concurrent else "exclusive",
                run_index=index,
                device=card,
                requested_card=card,
                e2e_ms=None,
                shapes={},
                ok=False,
                error=str(exc),
            )

    if concurrent:
        # One operator per card, all in flight; repeat per_card rounds so the
        # runs are concurrent but not oversubscribed.
        for index in range(per_card):
            await asyncio.gather(
                *[
                    one(operator, cards[i % len(cards)], index)
                    for i, operator in enumerate(binaries)
                ]
            )
        return
    for operator in binaries:
        for card in cards:
            for index in range(per_card):
                await one(operator, card, index)


def spread(values):
    values = sorted(v for v in values if v is not None and v > 0)
    if not values:
        return {}
    p = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {
        "n": len(values),
        "min": values[0],
        "p50": statistics.median(values),
        "p90": p(0.90),
        "p95": p(0.95),
        "max": values[-1],
        "max_over_min": values[-1] / values[0],
    }


def summarize(rows):
    groups = {}
    for row in rows:
        if not row["ok"]:
            continue
        key = (
            row["mode"],
            row["phase"],
            row["operator"],
            row["device"],
        )
        groups.setdefault(key, []).append(row["e2e_ms"])
    out = []
    for (mode, phase, operator, device), values in sorted(groups.items()):
        out.append(
            {
                "mode": mode,
                "phase": phase,
                "operator": operator,
                "device": device,
                "spread": spread(values),
            }
        )
    return out


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("service", "local", "both"), default="both")
    parser.add_argument("--experiment", default="fixed-4ops")
    parser.add_argument("--model-dir", default="deepseek-v4.1-flash")
    parser.add_argument("--sm", default=os.getenv("GPU_SM", "sm_86"))
    parser.add_argument("--samples", type=int, default=40, help="service runs per phase")
    parser.add_argument("--cards", default="0,1,2,3")
    parser.add_argument("--per-card", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    cards = [c.strip() for c in args.cards.split(",") if c.strip()]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(
        args.out
        or ROOT / "docs" / "evidence" / f"timing_shared_gpu_{stamp}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    binaries = {}
    for operator in OPERATORS:
        driver, kernel = operator_paths(operator, args.experiment, args.model_dir)
        print(f"compiling {operator} ...", flush=True)
        binaries[operator] = Path(
            await compile_cu(
                driver,
                kernel,
                args.sm,
                timeout=600,
                job_name=f"timing {operator} {kernel}",
            )
        )

    rows = []
    try:
        if args.mode in ("service", "both"):
            print("service exclusive sweep ...", flush=True)
            await service_sweep(
                binaries, rows, args.samples, 1, "exclusive"
            )
            print("service concurrent sweep ...", flush=True)
            await service_sweep(
                binaries, rows, args.samples, len(binaries), "concurrent"
            )
        if args.mode in ("local", "both"):
            print("local fixed-card sweep ...", flush=True)
            await local_card_sweep(
                binaries, rows, cards, args.per_card, concurrent=False
            )
            print("local concurrent sweep ...", flush=True)
            await local_card_sweep(
                binaries, rows, cards, args.per_card, concurrent=True
            )
    finally:
        for binary in binaries.values():
            binary.unlink(missing_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(rows)
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    failures = [row for row in rows if not row["ok"]]
    print(f"runs: {len(rows)}, failures: {len(failures)}")
    print(f"data: {out_path}")
    print(f"summary: {summary_path}")
    for item in summary:
        s = item["spread"]
        print(
            f"{item['mode']:7s} {item['phase']:10s} {item['operator'][:40]:40s} "
            f"dev={str(item['device']):4s} n={s.get('n', 0):3d} "
            f"p50={s.get('p50', 0):.4f} p95={s.get('p95', 0):.4f} "
            f"max/min={s.get('max_over_min', 0):.4f}"
        )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
