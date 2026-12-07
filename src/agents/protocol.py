"""Source and driver-output protocol parsing."""
import json
import math
import re
from pathlib import Path

from .errors import ProtocolError

__all__ = [
    "find_kernel_names",
    "find_kernel_launch_header",
    "has_passed",
    "parse_bench_e2e_ms",
]


def find_kernel_names(filename: Path) -> list:
    """Find the __global__ kernel names declared or launched in a CUDA file."""
    kernel_code = filename.read_text()
    kernel_names_launches = re.findall(r"__global__ void (\S+)\(", kernel_code)
    kernel_names_decls = re.findall(r"(\w+)(?:<[^>]*>)?\s*<<<", kernel_code)

    kernel_names = list(set(kernel_names_launches) | set(kernel_names_decls))
    kernel_names = list(
        filter(lambda x: not x.startswith("__launch_bounds__"), kernel_names)
    )

    if len(kernel_names) == 0:
        raise ProtocolError(
            f"Failed to find kernel name in:\n{kernel_code}\n "
            "Please define the kernel with __global__ void kernel_name()"
        )
    return kernel_names


def find_kernel_launch_header(code: str) -> str:
    """Find the launch_gpu_implementation declaration in the driver."""
    launch_headers = re.findall(
        r"(void launch_gpu_implementation\(.*?\);)", code, flags=re.DOTALL
    )
    if len(launch_headers) == 0:
        raise ProtocolError(f"Failed to find kernel launch header in:\n{code}")
    if len(launch_headers) > 1:
        raise ProtocolError(
            f"Found multiple kernel launch headers in:\n{code}\n "
            "Please generate only one kernel in the output."
        )
    return launch_headers[0]


def has_passed(stdout: str) -> bool:
    """True when the driver reported all numerical checks passed."""
    return any(
        line.strip() == "passed" or line.strip().startswith("passed:")
        for line in stdout.splitlines()
    )


def parse_bench_e2e_ms(stdout: str) -> float:
    """Return the driver's end-to-end time for its single shape.

    The framework currently supports a single shape only, so exactly one
    BENCH_LINE is required; multiple records are a protocol error rather
    than something to aggregate. Only ``e2e_ms`` is read - shape metadata
    in the driver payload (key/params/bytes/ncu_argv) is ignored.
    """
    values: list[float] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("BENCH_LINE "):
            continue
        try:
            payload = json.loads(line[len("BENCH_LINE "):])
            e2e_ms = float(payload["e2e_ms"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"Invalid BENCH_LINE record: {line}") from exc
        if not math.isfinite(e2e_ms) or e2e_ms <= 0.0:
            raise ProtocolError(f"Invalid e2e_ms in BENCH_LINE record: {line}")
        values.append(e2e_ms)

    if not values:
        raise ProtocolError(
            "The driver produced no BENCH_LINE record; e2e timing is required."
        )
    if len(values) > 1:
        raise ProtocolError(
            "The driver produced multiple BENCH_LINE records; the framework "
            "currently supports a single shape only."
        )
    return values[0]
