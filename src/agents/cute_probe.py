"""Compile a minimal CuTe mainloop with the installed CUTLASS headers.

The runtime index only proves that a declaration exists; it cannot prove
that the installed CUTLASS can compile the CuTe host/device path for the
target.  CUTLASS 3.5.x cannot instantiate make_fragment_A/B and
partition_fragment_A/B in the host pass (cast_smem_ptr_to_uint is
device-only there).  The partition_A -> partition_fragment_C -> gemm
skeleton works.  Avoid the four make_fragment/partition_fragment_A/B forms.
That limitation only shows up in a real nvcc invocation.  The probe
compiles a small mainloop in normal (host+device) mode so it is caught
before a card is injected into the prompt.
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
# Bump when the probe source changes so stale cached results are ignored.
_PROBE_REVISION = "2"

_PROBE_FULL = """\
#include <cute/tensor.hpp>
{arch_include}
using namespace cute;

__global__ void probe({element}* a, {element}* b, float* c) {{
  using Atom = {atom};
  auto sA = make_tensor(make_smem_ptr(a), {layout}{{}});
  auto sB = make_tensor(make_smem_ptr(b), {layout}{{}});
  auto sC = make_tensor(make_smem_ptr(c), make_layout(make_shape(Int<{m}>{{}}, Int<{n}>{{}})));
  auto tiled_mma = make_tiled_mma(Atom{{}});
  auto thr_mma = tiled_mma.get_slice(threadIdx.x);
  auto tCrA = thr_mma.partition_A(sA);
  auto tCrB = thr_mma.partition_B(sB);
  auto tCrC = thr_mma.partition_fragment_C(sC);
  gemm(tiled_mma, tCrA, tCrB, tCrC);
}}
"""

# tcgen05 has no small compilable mainloop here: instantiate the atom type
# and make_tiled_mma only.  This is a header-availability probe, not a
# main-path probe.
_PROBE_TYPES = """\
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
{arch_include}
using namespace cute;

__global__ void probe() {{
  using Atom = {atom};
  // Header-availability probe: the tcgen05 main path is not exercised.
  auto tiled_mma = make_tiled_mma(Atom{{}});
  (void)tiled_mma;
}}
"""

_PROBE_CONFIG = {
    "sm80": {
        "atom": "SM80_16x8x8_F32TF32TF32F32_TN",
        "element": "tfloat32_t",
        "layout": "GMMA::Layout_K_SW128_Atom<tfloat32_t>",
        "shape": (16, 8),
        "include": "#include <cute/atom/mma_traits_sm90_gmma.hpp>\n",
        "full": True,
    },
    "sm90": {
        "atom": "SM90_64x128x8_F32TF32TF32_SS_TN<>",
        "element": "tfloat32_t",
        "layout": "GMMA::Layout_K_SW128_Atom<tfloat32_t>",
        "shape": (64, 128),
        "include": "#include <cute/atom/mma_traits_sm90_gmma.hpp>\n",
        "full": True,
    },
    "sm100": {
        "atom": (
            "SM100_MMA_TF32_SS<float, float, float, 64, 128, "
            "UMMA::Major::K, UMMA::Major::K>"
        ),
        "include": "#include <cute/arch/mma_sm100_umma.hpp>\n",
        "full": False,
    },
    "sm120": {
        "atom": "SM120_16x8x32_TN<float, float, float>",
        "include": "#include <cute/arch/mma_sm120.hpp>\n",
        "full": False,
    },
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
    config = _PROBE_CONFIG[_arch(sm)]
    if not config["full"]:
        return _PROBE_TYPES.format(
            arch_include=config["include"],
            atom=config["atom"],
        )
    m, n = config["shape"]
    return _PROBE_FULL.format(
        arch_include=config["include"],
        element=config["element"],
        layout=config["layout"],
        atom=config["atom"],
        m=m,
        n=n,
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
    # diagnostic text (``host/device``) must survive, and the file:line
    # prefix must stay visible.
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
        f"{_PROBE_REVISION}\n{version}\n{include_dir}\n{sm}".encode("utf-8")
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
