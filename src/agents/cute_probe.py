"""Compile a minimal CuTe mainloop with the installed CUTLASS headers.

The runtime index only proves that a declaration exists; it cannot prove
that the installed CUTLASS can compile the CuTe host/device path for the
target.  CUTLASS 3.5-3.8 declare ``cast_smem_ptr_to_uint`` device-only,
which breaks the host pass; 3.9+ uses ``CUTE_HOST_DEVICE``.  That mismatch
only shows up in a real nvcc invocation.  The probe
compiles a 20-line mainloop in normal (host+device) mode so that mismatch is
caught before a card is injected into the prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from loguru import logger

from . import cute_index

CACHE_DIR = cute_index.CACHE_DIR / "probe"
_NVCC_FALLBACK = Path("/usr/local/cuda/bin/nvcc")
_TIMEOUT_S = 180

_PROBE_TEMPLATE = """\
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/gemm.hpp>
{arch_include}
using namespace cute;

__global__ void probe(float* a, float* b, float* c) {{
  using Atom = {atom};
  auto sA = make_tensor(make_smem_ptr(a), make_layout(make_shape(Int<{m}>{{}}, Int<{k}>{{}})));
  auto sB = make_tensor(make_smem_ptr(b), make_layout(make_shape(Int<{n}>{{}}, Int<{k}>{{}})));
  auto sC = make_tensor(make_smem_ptr(c), make_layout(make_shape(Int<{m}>{{}}, Int<{n}>{{}})));
  auto tiled_mma = make_tiled_mma(Atom{{}});
  auto thr_mma = tiled_mma.get_slice(threadIdx.x);
  auto tCrA = thr_mma.partition_A(sA);
  auto tCrB = thr_mma.partition_B(sB);
  auto tCrC = thr_mma.partition_fragment_C(sC);
  gemm(tiled_mma, tCrA, tCrB, tCrC);
}}
"""

# The first atom of each allowlisted family.  SM100/SM120 atoms are class
# templates without defaults, so their constructible form is spelled out.
_DEFAULT_ATOM = {
    "sm80": "SM80_16x8x8_F32TF32TF32F32_TN",
    "sm90": "SM90_64x128x8_F32TF32TF32_SS_TN",
    "sm100": (
        "SM100_MMA_TF32_SS<float, float, float, 64, 128, "
        "UMMA::Major::K, UMMA::Major::K>"
    ),
    "sm120": "SM120_16x8x32_TN<float, float, float>",
}
_DEFAULT_SHAPE = {
    "sm80": (16, 8, 8),
    "sm90": (64, 128, 8),
    "sm100": (64, 128, 8),
    "sm120": (16, 8, 32),
}
_ARCH_INCLUDE = {
    "sm80": "#include <cute/arch/mma_sm80.hpp>\n",
    "sm90": (
        "#include <cute/arch/mma_sm90_gmma.hpp>\n"
        "#include <cute/atom/mma_traits_sm90_gmma.hpp>\n"
    ),
    "sm100": "#include <cute/arch/mma_sm100_umma.hpp>\n",
    "sm120": "#include <cute/arch/mma_sm120.hpp>\n",
}


def _arch(sm: str) -> str:
    if sm in ("sm_80", "sm_86", "sm_89"):
        return "sm80"
    if sm in ("sm_90", "sm_90a"):
        return "sm90"
    if sm == "sm_100a":
        return "sm100"
    if sm == "sm_120":
        return "sm120"
    return "sm80"


def _probe_source(sm: str) -> str:
    arch = _arch(sm)
    m, n, k = _DEFAULT_SHAPE[arch]
    return _PROBE_TEMPLATE.format(
        arch_include=_ARCH_INCLUDE[arch],
        atom=_DEFAULT_ATOM[arch],
        m=m,
        n=n,
        k=k,
    )


def _nvcc_path() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    if _NVCC_FALLBACK.exists():
        return str(_NVCC_FALLBACK)
    return None


def _nvcc_version(nvcc: str) -> str:
    try:
        result = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    for line in (result.stdout or "").splitlines():
        if line.strip():
            return line.strip()
    return "unknown"


def _clean_line(line: str) -> str:
    line = line.strip()
    # Strip only the leading absolute directory prefix; slashes inside the
    # diagnostic text (``host/device``) must survive.
    return re.sub(r"^(?:/[^/\s:()]+)+/", "", line)


def _first_error(stderr: str) -> str:
    lines = (stderr or "").splitlines()
    for line in lines:
        if "error" in line.lower():
            return _clean_line(line)
    for line in lines:
        if line.strip():
            return _clean_line(line)
    return "nvcc failed without a diagnostic"


def _write_cache(path: Path, error: str | None) -> None:
    try:
        path.write_text(
            json.dumps({"error": error}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning(f"Could not cache the CuTe probe result: {exc}")


def probe(include_dir: str, sm: str) -> str | None:
    """Compile the minimal CuTe mainloop; return the first error or None."""
    nvcc = _nvcc_path()
    if nvcc is None:
        logger.warning(
            "nvcc not found; skipping the CuTe capability probe"
        )
        return None
    version = _nvcc_version(nvcc)
    key = hashlib.sha256(
        f"{version}\n{include_dir}\n{sm}".encode("utf-8")
    ).hexdigest()[:16]
    cache = Path(CACHE_DIR)
    cached = cache / f"probe_{key}.json"
    try:
        data = json.loads(cached.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data.get("error")
    except (OSError, ValueError):
        pass
    source = cache / f"probe_{key}.cu"
    output = cache / f"probe_{key}.o"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        source.write_text(_probe_source(sm), encoding="utf-8")
    except OSError as exc:
        logger.warning(f"Could not write the CuTe probe source: {exc}")
        return None
    try:
        result = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                f"-arch={sm}",
                "-I",
                str(include_dir),
                "-c",
                str(source),
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        error = f"probe could not run: {exc}"
        _write_cache(cached, error)
        return error
    if result.returncode == 0:
        _write_cache(cached, None)
        return None
    error = _first_error(result.stderr)
    _write_cache(cached, error)
    return error
