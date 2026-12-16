"""Audit (bottleneck, technique) outcomes across experiment logs.

The input is one or more experiment directories (each with one directory
per operator). The output is one row per (bottleneck, technique) with the
number of attempts, validated candidates, commits, the best speedup and
the last step that used it. It is an offline report; it never changes the
knowledge base or a run's menu.

Examples:
    python scripts/audit_knowledge.py output/<model>/<experiment>
    python scripts/audit_knowledge.py output/<model>/* \
        --operator 001 --zero-commit 3 --json /tmp/audit.json
"""
import argparse
import json
import pathlib
from collections import defaultdict

TERMINAL_OUTCOMES = ("committed", "no_commit", "failed")


def read_jsonl(path):
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except ValueError:
            continue


def operator_dirs(experiment):
    root = pathlib.Path(experiment)
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "optimization_log.jsonl").exists():
            yield path


def collect(experiments, operator_filter=""):
    """Aggregate semantic outcomes by (bottleneck, technique)."""
    stats = defaultdict(
        lambda: {
            "attempts": 0,
            "validated": 0,
            "commits": 0,
            "best_speedup": None,
            "best_e2e_ms": None,
            "last_step": 0,
            "operators": set(),
            "experiments": set(),
        }
    )
    for experiment in dict.fromkeys(str(path) for path in experiments):
        for folder in operator_dirs(experiment):
            if operator_filter and operator_filter not in folder.name:
                continue
            for row in read_jsonl(folder / "optimization_log.jsonl"):
                technique = row.get("technique")
                outcome = row.get("outcome")
                if not technique or outcome not in TERMINAL_OUTCOMES:
                    continue
                key = (row.get("bottleneck") or "-", technique)
                entry = stats[key]
                entry["attempts"] += 1
                if outcome in ("committed", "no_commit"):
                    entry["validated"] += 1
                if outcome == "committed":
                    entry["commits"] += 1
                speedup = row.get("speedup")
                if isinstance(speedup, (int, float)) and (
                    entry["best_speedup"] is None
                    or speedup > entry["best_speedup"]
                ):
                    entry["best_speedup"] = float(speedup)
                e2e = row.get("e2e_ms")
                if isinstance(e2e, (int, float)) and (
                    entry["best_e2e_ms"] is None or e2e < entry["best_e2e_ms"]
                ):
                    entry["best_e2e_ms"] = float(e2e)
                step = row.get("step")
                if isinstance(step, int):
                    entry["last_step"] = max(entry["last_step"], step)
                entry["operators"].add(folder.name)
                entry["experiments"].add(pathlib.Path(experiment).name)
    return stats


def summarize(stats):
    rows = []
    for (bottleneck, technique), entry in stats.items():
        rows.append(
            {
                "bottleneck": bottleneck,
                "technique": technique,
                "attempts": entry["attempts"],
                "validated": entry["validated"],
                "commits": entry["commits"],
                "best_speedup": entry["best_speedup"],
                "best_e2e_ms": entry["best_e2e_ms"],
                "last_step": entry["last_step"],
                "operators": len(entry["operators"]),
                "experiments": len(entry["experiments"]),
            }
        )
    rows.sort(
        key=lambda row: (-row["attempts"], row["commits"], row["bottleneck"], row["technique"])
    )
    return rows


def _fmt(value, pattern):
    return pattern.format(value) if value is not None else "-"


def print_rows(rows):
    header = (
        f"{'bottleneck':<32} {'technique':<42} {'att':>4} {'val':>4} "
        f"{'com':>4} {'best':>8} {'last':>4} {'ops':>3}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['bottleneck']:<32} {row['technique']:<42} "
            f"{row['attempts']:>4} {row['validated']:>4} "
            f"{row['commits']:>4} "
            f"{_fmt(row['best_speedup'], '{:.3f}x'):>8} "
            f"{row['last_step']:>4} {row['operators']:>3}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit (bottleneck, technique) outcomes in experiment logs"
    )
    parser.add_argument("experiments", nargs="+")
    parser.add_argument(
        "--operator",
        default="",
        help="only operator directories whose name contains this text",
    )
    parser.add_argument(
        "--zero-commit",
        type=int,
        default=0,
        metavar="N",
        help="also list entries with at least N attempts and no commit",
    )
    parser.add_argument(
        "--json",
        default="",
        help="write the full report to this JSON path",
    )
    args = parser.parse_args(argv)

    stats = collect(args.experiments, args.operator)
    rows = summarize(stats)
    print_rows(rows)
    print(f"\n{len(rows)} (bottleneck, technique) entries")

    zero = [
        row
        for row in rows
        if row["commits"] == 0 and row["attempts"] >= args.zero_commit
    ] if args.zero_commit > 0 else []
    if zero:
        print(
            f"\n== Never committed (>= {args.zero_commit} attempts): "
            f"{len(zero)} entries"
        )
        for row in zero:
            print(
                f"  {row['bottleneck']} / {row['technique']}: "
                f"{row['attempts']} attempts, best {_fmt(row['best_speedup'], '{:.3f}x')}"
            )

    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps(
                {
                    "experiments": [str(path) for path in args.experiments],
                    "operator_filter": args.operator,
                    "rows": rows,
                    "zero_commit": zero,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
