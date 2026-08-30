from pathlib import Path
import asyncio
import re

from ...config import GPUType

# allows for monkeypatching commands during testing
from . import commands as commands

__all__ = [
    "find_kernel_names_ncu",
    "find_kernel_names",
    "get_elapsed_cycles_ncu_log",
    "find_kernel_launch_header",
]


async def find_kernel_names_ncu(
    executable: Path, source_path: Path, timeout: int
) -> list[str]:
    """Find the kernel names by listing the binary's __global__ symbols and
    intersecting them with the kernels declared in the source code.

    The binary lives on this machine (same host as the compile server), so
    cuobjdump runs locally. The old approach (running NCU with an invalid -k
    and parsing its "Available Kernels:" list) no longer works: current NCU
    versions print no such list.
    """
    kernels_in_source = find_kernel_names(source_path)
    if not kernels_in_source:
        raise RuntimeError(f"No kernels found in the source code:\n{source_path}")

    # cuobjdump -symbols lists STB_GLOBAL symbols (mangled); demangle with
    # c++filt and strip the parameter signature, e.g.
    #   _Z12saxpy_kernelPfPKffi -> saxpy_kernel(float*, ...) -> saxpy_kernel
    cmd = (
        f"cuobjdump -symbols {executable} "
        f"| grep STB_GLOBAL | awk '{{print $NF}}' | c++filt"
    )
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    stdout_text = stdout.decode()
    stderr_text = stderr.decode()

    binary_kernel_names = {
        line.split("(")[0].strip()
        for line in stdout_text.splitlines()
        if line.strip()
    }
    if not binary_kernel_names:
        raise RuntimeError(
            f"Failed to find kernel symbols in binary:\n"
            f" stdout: {stdout_text}\n stderr: {stderr_text}"
        )

    # Intersection of binary symbols and source-declared kernels (sorted for
    # determinism).
    kernel_names = sorted(set(binary_kernel_names) & set(kernels_in_source))
    if not kernel_names:
        raise RuntimeError(
            f"Failed to find kernels present in both the executable and the source code:\n"
            f" Source code kernels: {kernels_in_source}\n Binary kernels: {binary_kernel_names}"
        )

    return kernel_names


def find_kernel_names(filename: Path) -> list:
    """Find the kernel names from a given cuda file.

    Args:
        filename: The filename of the kernel code.

    Returns:
        The kernel names.
    """
    kernel_code = filename.read_text()
    # kernel may also be launched from a cuda function, so
    # try parsing the kernel name from the kernel declaration
    kernel_names_launches = re.findall(r"__global__ void (\S+)\(", kernel_code)
    kernel_names_decls = re.findall(r"(\w+)(?:<[^>]*>)?\s*<<<", kernel_code)

    kernel_names = list(set(kernel_names_launches) | set(kernel_names_decls))

    # filter out names with __launch_bounds__ at the prefix because
    # these are launch definitions not names
    kernel_names = list(
        filter(lambda x: not x.startswith("__launch_bounds__"), kernel_names)
    )

    if len(kernel_names) == 0:
        raise RuntimeError(
            f"Failed to find kernel name in:\n{kernel_code}\n Please define the kernel with __global__ void kernel_name()"
        )
    return kernel_names


def get_elapsed_cycles_ncu_log(ncu_log: str) -> int:
    """Sum the elapsed cycles over ALL kernel launches in a given ncu log.

    Matches the details CSV path (profile_details), which accumulates every
    "Elapsed Cycles" row, so baseline and candidate measurements use the same
    aggregation even with multiple kernels or repeated launches.
    Supports both table format and CSV format.
    """
    # Try multiple patterns to match different NCU output formats
    patterns = [
        # Table format: "Elapsed Cycles                cycle        12675"
        r"Elapsed Cycles\s+\w+\s+(\d[\d,]*)",
        # CSV format: "Elapsed Cycles,cycle,12675" or "Elapsed Cycles: 12675"
        r"Elapsed Cycles[,\s:]+(?:cycle[,\s]+)?(\d[\d,]*)",
        # Fallback: any format with "Elapsed Cycles" followed by digits
        r"Elapsed Cycles.*?(\d[\d,]*)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, ncu_log, re.IGNORECASE | re.MULTILINE)
        if matches:
            try:
                return sum(int(m.replace(",", "")) for m in matches)
            except ValueError:
                continue

    raise RuntimeError(
        f"Failed to find elapsed cycles in NCU log. Patterns tried: {len(patterns)}"
    )


def find_kernel_launch_header(code: str) -> str:
    """Find the kernel launch header in a given code.

    Args:
        code: The code.

    Returns:
        The kernel launch header.
    """
    launch_headers = re.findall(
        r"(void launch_gpu_implementation\(.*?\);)", code, flags=re.DOTALL
    )
    if len(launch_headers) == 0:
        raise RuntimeError(f"Failed to find kernel launch header in:\n{code}")
    if len(launch_headers) > 1:
        raise RuntimeError(
            f"Found multiple kernel launch headers in:\n{code}\n Please generate only one kernel in the output."
        )
    return launch_headers[0]
