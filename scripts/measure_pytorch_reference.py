"""Measure the PyTorch eager (fp32, TF32 on) reference for the dev operators.

The output JSON follows the schema read by src/agents/reference.py and
scripts/summarize_experiment.py:

    {"gpu", "torch", "cuda", "dtype", "tf32", "rows": [
        {"operator", "shape", "median_ms", "min_ms", "max_ms",
         "warmup", "trials"}]}

Run it on the target GPU (for example H100) to generate the reference
table used by REFERENCE_TIMES_PATH. It never imports the kernel agent and
never compiles a kernel: every timing is a PyTorch eager call. Extend
SPECS for more operators, or pass --spec with the same structure.

Examples:
    python scripts/measure_pytorch_reference.py --list
    python scripts/measure_pytorch_reference.py \
        --output output/reference/pytorch_h100_sm90_tf32.json
"""
import argparse
import json
import pathlib
import re
import statistics

SPECS = [
    {
        "operator": "001_Square_matrix_multiplication",
        "shape": "A[4096,4096] @ B[4096,4096]",
        "kind": "matmul",
        "a": [4096, 4096],
        "b": [4096, 4096],
    },
    {
        "operator": "002_Standard_matrix_multiplication",
        "shape": "A[2048,8192] @ B[8192,4096]",
        "kind": "matmul",
        "a": [2048, 8192],
        "b": [8192, 4096],
    },
    {
        "operator": "021_Sigmoid",
        "shape": "sigmoid(X[4096,393216])",
        "kind": "sigmoid",
        "x": [4096, 393216],
    },
    {
        "operator": "089_cumsum",
        "shape": "cumsum(X[32768,32768], dim=1)",
        "kind": "cumsum",
        "x": [32768, 32768],
        "dim": 1,
    },
]


def sanitize_device(name):
    token = re.sub(r"[^a-z0-9]+", "_", (name or "gpu").lower()).strip("_")
    return token or "gpu"


def default_output(gpu_name):
    return (
        pathlib.Path("output/reference")
        / f"pytorch_{sanitize_device(gpu_name)}_tf32.json"
    )


def measure(kind, spec, warmup, trials):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run this on the target GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if kind == "matmul":
        a = torch.randn(spec["a"], device="cuda", dtype=torch.float32)
        b = torch.randn(spec["b"], device="cuda", dtype=torch.float32)

        def call():
            return torch.matmul(a, b)

    elif kind == "bmm":
        a = torch.randn(spec["a"], device="cuda", dtype=torch.float32)
        b = torch.randn(spec["b"], device="cuda", dtype=torch.float32)

        def call():
            return torch.bmm(a, b)

    elif kind == "sigmoid":
        x = torch.randn(spec["x"], device="cuda", dtype=torch.float32)

        def call():
            return torch.sigmoid(x)

    elif kind == "cumsum":
        x = torch.randn(spec["x"], device="cuda", dtype=torch.float32)
        dim = int(spec.get("dim", 1))

        def call():
            return torch.cumsum(x, dim=dim)

    else:
        raise SystemExit(f"unknown spec kind: {kind}")

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    times = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    return {
        "operator": spec["operator"],
        "shape": spec["shape"],
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "warmup": warmup,
        "trials": trials,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure the PyTorch eager (fp32, TF32 on) reference"
    )
    parser.add_argument("--spec", default="", help="optional spec JSON file")
    parser.add_argument(
        "--output", default="", help="output JSON path (default: output/reference/...)"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--list", action="store_true", help="print the operator specs and exit"
    )
    args = parser.parse_args(argv)

    specs = SPECS
    if args.spec:
        loaded = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
        specs = loaded.get("specs", loaded) if isinstance(loaded, dict) else loaded

    if args.list:
        for spec in specs:
            print(f"{spec['operator']}: {spec['shape']}")
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run this on the target GPU")
    gpu = torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {gpu}")
    print(f"TF32 matmul: {torch.backends.cuda.matmul.allow_tf32}")
    print(f"warmup={args.warmup} trials={args.trials}")

    rows = []
    for spec in specs:
        row = measure(
            spec["kind"], spec, max(1, args.warmup), max(1, args.trials)
        )
        rows.append(row)
        print(
            f"{row['operator']}: median {row['median_ms']:.6f} ms "
            f"(min {row['min_ms']:.6f}, max {row['max_ms']:.6f})"
        )

    report = {
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": "float32",
        "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "rows": rows,
    }
    output = pathlib.Path(args.output) if args.output else default_output(gpu)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"written: {output}")


if __name__ == "__main__":
    main()
