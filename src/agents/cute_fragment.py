"""Runtime availability of the header-only ka CuTe GEMM fragments.

Each fragment is compiled with the target host's nvcc against the installed
CUTLASS.  Availability is cached per include root, header mtime, nvcc
version and SM; the prompt API text is read from the header's fixed
``KA-API-BEGIN``/``KA-API-END`` block so it cannot drift from the code.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from loguru import logger

from . import cute_index

REPO_ROOT = Path(__file__).resolve().parents[2]
INCLUDE_DIR = REPO_ROOT / "include"
HEADER = INCLUDE_DIR / "ka" / "ka_cute.hpp"
CACHE_DIR = cute_index.CACHE_DIR.parent / "fragments"
_TIMEOUT_S = 180
_PROBE_REVISION = "1"

FRAGMENTS = {
    "ka_gemm_stage1": (64, 64, 16, 1),
    "ka_gemm_pipeline": (128, 128, 32, 4),
}
_PROBE = """\
#include <ka/ka_cute.hpp>
int main() {{
  ka::GemmParams p{{}};
  ka::launch<ka::Cfg<{tm}, {tn}, {tk}, {stages},
                     cutlass::half_t, ka::Epilogue::Linear>>(
      p, nullptr);
  return 0;
}}
"""


def _nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    fallback = Path("/usr/local/cuda/bin/nvcc")
    return str(fallback) if fallback.exists() else None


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


def _cache_key(include: Path, sm: str) -> str:
    mtime = HEADER.stat().st_mtime_ns if HEADER.exists() else 0
    nvcc = _nvcc()
    version = _nvcc_version(nvcc) if nvcc else "no-nvcc"
    return hashlib.sha1(
        f"{_PROBE_REVISION}|{include}|{INCLUDE_DIR}|{mtime}|"
        f"{version}|{sm}".encode("utf-8")
    ).hexdigest()[:16]


def _first_error(stderr: str) -> str:
    for line in (stderr or "").splitlines():
        if "error" in line.lower():
            return line.strip()
    for line in (stderr or "").splitlines():
        if line.strip():
            return line.strip()
    return "nvcc failed without a diagnostic"


def _compile_fragment(
    nvcc: str,
    include: Path,
    sm: str,
    cache: Path,
    key: str,
    fragment_id: str,
) -> str:
    tm, tn, tk, stages = FRAGMENTS[fragment_id]
    source = cache / f"probe_{key}_{fragment_id}.cu"
    output = cache / f"probe_{key}_{fragment_id}.o"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        source.write_text(
            _PROBE.format(tm=tm, tn=tn, tk=tk, stages=stages),
            encoding="utf-8",
        )
    except OSError as exc:
        return f"could not write probe source: {exc}"
    try:
        result = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                f"-arch={sm}",
                "-I",
                str(INCLUDE_DIR),
                "-I",
                str(include),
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
        return f"probe could not run: {exc}"
    if result.returncode == 0:
        return "ok"
    return _first_error(result.stderr)


def usable(sm: str) -> dict[str, str]:
    """``{fragment_id: "ok" | first_error}`` for the target host."""
    try:
        include = cute_index.discover_include()
    except cute_index.CuteIndexError as exc:
        message = str(exc)
        return {fragment_id: message for fragment_id in FRAGMENTS}
    nvcc = _nvcc()
    if nvcc is None:
        message = "nvcc not found"
        return {fragment_id: message for fragment_id in FRAGMENTS}
    key = _cache_key(include, sm)
    cache = Path(CACHE_DIR) / key
    cached = cache / "index.json"
    try:
        data = json.loads(cached.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(
            data.get("statuses"), dict
        ):
            statuses = data["statuses"]
            if all(fragment_id in statuses for fragment_id in FRAGMENTS):
                return {
                    fragment_id: str(statuses[fragment_id])
                    for fragment_id in FRAGMENTS
                }
    except (OSError, ValueError):
        pass
    statuses = {}
    for fragment_id in FRAGMENTS:
        statuses[fragment_id] = _compile_fragment(
            nvcc, include, sm, cache, key, fragment_id
        )
    try:
        cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(
            json.dumps({"statuses": statuses}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning(f"Could not cache the fragment probe: {exc}")
    return statuses


def fragment_api() -> str:
    """The prompt-facing API block from ka_cute.hpp."""
    try:
        text = HEADER.read_text(encoding="utf-8")
    except OSError:
        return ""
    lines = text.splitlines()
    start = None
    end = None
    for index, line in enumerate(lines):
        if "KA-API-BEGIN" in line:
            start = index + 1
        elif "KA-API-END" in line:
            end = index
            break
    if start is None or end is None or end <= start:
        return ""
    block = []
    for line in lines[start:end]:
        stripped = line.strip()
        if stripped.startswith("// "):
            stripped = stripped[3:]
        elif stripped.startswith("//"):
            stripped = stripped[2:]
        block.append(stripped)
    return "\n".join(block).strip()


def gemm_technique(name: str) -> bool:
    """Whether the technique maps to the CuTe mma/copy atom family."""
    from . import cute_api

    families = cute_api.TECHNIQUE_FAMILIES.get(name, ())
    return bool(set(families) & {"mma_atom", "copy_atom"})
