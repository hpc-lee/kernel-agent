"""Source and driver-output protocol parsing."""
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from .errors import ProtocolError

__all__ = [
    "base_kernel_symbol",
    "find_kernel_names",
    "find_kernel_names_ncu",
    "find_kernel_launch_header",
    "has_passed",
    "parse_bench_e2e_ms",
]

# Type words that can appear in a demangled entry-point symbol but are never
# kernel names.
_NON_KERNEL_TOKENS = frozenset(
    {
        "void",
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "unsigned",
        "signed",
        "auto",
        "const",
        "static",
        "__global__",
        "__device__",
        "__launch_bounds__",
    }
)


def _cuobjdump_bin() -> str:
    found = shutil.which("cuobjdump")
    if found:
        return found
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "cuobjdump")
    candidates.append(Path("/usr/local/cuda/bin/cuobjdump"))
    candidates.append(Path("/usr/local/cuda-11.8/bin/cuobjdump"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "cuobjdump not found (looked on PATH, CUDA_HOME, "
        "/usr/local/cuda and /usr/local/cuda-11.8)"
    )


def _itanium_last_identifier(value: str) -> str:
    """Last top-level name component of a mangled ``_Z`` symbol."""
    text = value[2:] if value.startswith("_Z") else value
    if text.startswith("N"):
        text = text[1:]
    names = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isdigit():
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            length = int(text[i:j])
            start = j
            end = j + length
            if length <= 0 or end > len(text):
                break
            names.append(text[start:end])
            i = end
            continue
        if ch in "IEPRKV":
            break
        i += 1
    return names[-1] if names else ""


def base_kernel_symbol(name: str) -> str:
    """Reduce a mangled or demangled symbol to its bare kernel identifier."""
    value = (name or "").strip()
    if not value:
        return ""
    if value.startswith("_Z"):
        return _itanium_last_identifier(value)
    if "(" in value:
        value = value[: value.rfind("(")]
    value = value.replace("(anonymous namespace)::", "")
    value = re.sub(r"<.*>", "", value)
    parts = [part for part in value.split("::") if part.strip()]
    if not parts:
        return ""
    last = parts[-1].strip()
    tokens = last.split()
    return tokens[-1] if tokens else ""


def _demangle(symbols: list[str]) -> list[str]:
    cxxfilt = shutil.which("c++filt")
    if not cxxfilt or not symbols:
        return list(symbols)
    try:
        result = subprocess.run(
            [cxxfilt],
            input="\n".join(symbols) + "\n",
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except Exception:
        return list(symbols)
    demangled = result.stdout.splitlines()
    if len(demangled) != len(symbols):
        return list(symbols)
    return demangled


def find_kernel_names_ncu(executable: Path, timeout: float = 120) -> list[str]:
    """Kernel entry symbols read from the compiled binary with cuobjdump.

    This is the NCU ``-k`` source of truth: source-side regexes miss
    ``__launch_bounds__`` forms, launches through local variables,
    ``cudaLaunchKernelEx`` and CUTLASS's ``Kernel``.
    """
    cuobjdump = _cuobjdump_bin()
    result = subprocess.run(
        [cuobjdump, "-symbols", str(executable)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"cuobjdump -symbols failed for {executable}: "
            f"{result.stderr.strip()[-2000:]}"
        )
    raw_symbols = []
    for line in result.stdout.splitlines():
        if "STO_ENTRY" not in line:
            continue
        fields = line.split()
        if fields:
            raw_symbols.append(fields[-1])
    names = []
    for raw, demangled in zip(raw_symbols, _demangle(raw_symbols)):
        name = base_kernel_symbol(demangled or raw)
        if not name or name.lower() in _NON_KERNEL_TOKENS:
            continue
        if name not in names:
            names.append(name)
    if not names:
        raise RuntimeError(
            f"no STO_ENTRY kernel symbols found in {executable}"
        )
    return sorted(names)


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
