"""Summarize optimization experiments: commits, best time, and where steps went.

Usage:
    python scripts/summarize_experiment.py [--reference FILE] [--roofline FILE] EXPERIMENT_DIR ...

Each EXPERIMENT_DIR is one experiment under output/<model>/ (it holds one
directory per operator). With --reference, a JSON of measured PyTorch eager
(TF32) times per operator (see src/agents/reference.py), the best time is
shown as a multiple of that reference. With --roofline, a JSON written by
scripts/profile_best.py, the best version's speed-of-light reading is shown
next to it. PyTorch eager is a comparison, not an optimum: headroom is judged
from the speed-of-light metric, not from the reference.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

SOL_LABELS = ("Memory throughput (SOL)", "Compute (SM) throughput")


def read_jsonl(path):
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def load_reference(path):
    if not path:
        return {}
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        return {}
    return {row.get("operator"): row.get("median_ms") for row in rows}


def load_roofline(path):
    if not path:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_sol_text(text):
    values = {}
    for label in SOL_LABELS:
        match = re.search(rf"{re.escape(label)}:\s*([0-9.]+)\s*%", text or "")
        if match:
            values[label] = float(match.group(1))
    if not values:
        return {}
    metric, value = max(values.items(), key=lambda item: item[1])
    return {"metric": metric, "sol": value}


def _step_number(path):
    match = re.match(r"step(\d+)", path.name)
    return int(match.group(1)) if match else -1


def sol_reading(folder):
    """The best available speed-of-light reading for one operator folder.

    A stop message reports the current version, so it comes first; then a
    recorded candidate profile and the latest diagnosis prompt.
    """
    for row in read_jsonl(folder / "optimization_log.jsonl"):
        if row.get("outcome") != "stopped":
            continue
        match = re.search(r"([0-9.]+)%", row.get("message") or "")
        if match:
            return {"metric": "SOL", "sol": float(match.group(1))}
    for row in reversed(read_jsonl(folder / "attempts.jsonl")):
        stored = row.get("profile_path")
        if not stored or not (folder / stored).exists():
            continue
        try:
            profile = json.loads((folder / stored).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        reading = _parse_sol_text(profile.get("ncu_summary", ""))
        if reading:
            return reading
    for path in sorted(
        folder.glob("llm_requests/step*_diagnose.txt"),
        key=_step_number,
        reverse=True,
    ):
        reading = _parse_sol_text(path.read_text(encoding="utf-8"))
        if reading:
            return reading
    return {}


def _sol_cell(reading):
    if not isinstance(reading, dict) or reading.get("sol") is None:
        return "-"
    metric = reading.get("metric") or "SOL"
    if "Memory" in metric:
        label = "memory SOL"
    elif "Compute" in metric:
        label = "compute SOL"
    else:
        label = "SOL"
    return f"{label} {float(reading['sol']):.1f}%"


def summarize_operator(folder, gate):
    rows = read_jsonl(folder / "optimization_log.jsonl")
    # Step 0 is the seed commit, not an optimization step. A step that only
    # stopped the operator made no request and is reported separately.
    def _is_stopped(row):
        return row.get("outcome") == "stopped" or (
            row.get("outcome") == "no_candidate"
            and (
                row.get("failure_kind") == "stopped"
                or "stopped before any request" in str(row.get("message") or "")
            )
        )

    stopped = [row["step"] for row in rows if _is_stopped(row)]
    terminal = [
        row
        for row in rows
        if row.get("outcome")
        in ("committed", "no_commit", "no_candidate", "failed")
        and row.get("step", 0) >= 1
        and not _is_stopped(row)
    ]
    commits = [r for r in terminal if r["outcome"] == "committed"]
    no_commit = [r for r in terminal if r["outcome"] == "no_commit"]
    failed = [
        r
        for r in terminal
        if r["outcome"] in ("no_candidate", "failed")
    ]
    versions = read_jsonl(folder / "versions.jsonl")
    seed = next((v["e2e_ms"] for v in versions if v.get("e2e_ms")), None)
    best = min((v["e2e_ms"] for v in versions if v.get("e2e_ms")), default=None)
    speedups = sorted(
        (r["speedup"] for r in no_commit if r.get("speedup")), reverse=True
    )
    edits = read_jsonl(folder / "perf_edits.jsonl")
    summaries = [row for row in edits if row.get("summary")]
    edit_rows = [row for row in edits if not row.get("summary")]
    statuses = Counter(
        row.get("status") for row in read_jsonl(folder / "attempts.jsonl")
    )
    return {
        "steps": len(terminal),
        "commits": len(commits),
        "last_commit_step": max((r["step"] for r in commits), default=0),
        "failed": len(failed),
        "seed_ms": seed,
        "best_ms": best,
        "faster_under_gate": sum(1 for s in speedups if 1.0 <= s < gate),
        "slower": sum(1 for s in speedups if s < 1.0),
        "best_no_commit": speedups[0] if speedups else None,
        "edits": dict(Counter(row.get("outcome") for row in edit_rows)),
        "edit_steps_accepted": sum(
            1 for row in summaries if row.get("stop_reason") == "accepted"
        ),
        "edit_steps": len(summaries),
        "statuses": dict(statuses),
        "stopped": stopped,
    }


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="+", type=Path)
    parser.add_argument(
        "--reference", default="", help="PyTorch eager (TF32) reference times JSON"
    )
    parser.add_argument(
        "--roofline",
        default="",
        help="JSON written by profile_best.py with each best version's SOL reading",
    )
    parser.add_argument("--gate", type=float, default=1.05)
    args = parser.parse_args()
    reference = load_reference(args.reference)
    roofline = load_roofline(args.roofline)

    for experiment in args.experiments:
        operators = sorted(
            path.parent
            for path in experiment.glob("*/optimization_log.jsonl")
        )
        if not operators:
            print(f"{experiment}: no operator results found")
            continue
        print(f"== {experiment}")
        print(
            f"{'operator':<34}{'steps':>6}{'commit':>7}{'last':>5}{'fail':>5}"
            f"{'seed ms':>10}{'best ms':>10}{'vs seed':>9}"
            f"{'vs PyTorch eager (TF32)':>24}{'vs roofline (SOL)':>22}"
            f"{'under gate':>11}{'slower':>7}{'edits kept/dropped':>21}"
        )
        for folder in operators:
            info = summarize_operator(folder, args.gate)
            name = folder.name
            short = name if len(name) <= 33 else name[:30] + "..."
            vs_seed = (
                info["seed_ms"] / info["best_ms"]
                if info["seed_ms"] and info["best_ms"]
                else None
            )
            ref = reference.get(name)
            vs_ref = info["best_ms"] / ref if ref and info["best_ms"] else None
            reading = roofline.get(f"{experiment.name}|{name}")
            if not isinstance(reading, dict):
                reading = sol_reading(folder)
            sol_text = _sol_cell(reading)
            kept = info["edits"].get("kept", 0)
            dropped = sum(
                count
                for outcome, count in info["edits"].items()
                if outcome != "kept"
            )
            edits = f"{kept}/{dropped}" if info["edits"] else "-"
            print(
                f"{short:<34}{info['steps']:>6}{info['commits']:>7}"
                f"{info['last_commit_step']:>5}{info['failed']:>5}"
                f"{fmt(info['seed_ms']):>10}{fmt(info['best_ms']):>10}"
                f"{fmt(vs_seed, 2) + 'x' if vs_seed else '-':>9}"
                f"{fmt(vs_ref, 2) + 'x' if vs_ref else '-':>24}"
                f"{sol_text:>22}"
                f"{info['faster_under_gate']:>11}{info['slower']:>7}{edits:>21}"
            )
            if info["edit_steps"]:
                print(
                    f"{'':<34}performance edits: {info['edit_steps']} step(s), "
                    f"accepted in {info['edit_steps_accepted']}; "
                    f"outcomes {info['edits']}"
                )
            if info["statuses"]:
                print(f"{'':<34}candidate verdicts: {info['statuses']}")
            if info["best_ms"] and ref:
                if info["best_ms"] < ref:
                    sol_value = (
                        reading.get("sol") if isinstance(reading, dict) else None
                    )
                    if sol_value is not None and sol_value < 90:
                        print(
                            f"{'':<34}faster than PyTorch eager (TF32); "
                            f"SOL {sol_value:.1f}%; the reference "
                            "implementation is weak, headroom remains"
                        )
                    else:
                        print(
                            f"{'':<34}at PyTorch eager (TF32) parity; "
                            f"{sol_text}; whether headroom remains depends "
                            "on that metric"
                        )
                else:
                    print(
                        f"{'':<34}slower than PyTorch eager (TF32); "
                        "headroom remains"
                    )
            if info["stopped"]:
                print(
                    f"{'':<34}stopped at step {info['stopped'][0]}: "
                    f"PyTorch eager (TF32) parity; {sol_text}; whether "
                    "headroom remains depends on that metric"
                )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
