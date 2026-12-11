"""Runtime CuTe API index extracted from the installed CUTLASS headers.

Nothing architecture-specific is checked into the repository: the index is
built on the machine that compiles the kernels, so a 3.5.1 host simply never
sees an SM100/SM120 symbol.  ``CUTLASS_INCLUDE`` selects the headers and
``/usr/include`` is the system default.

The scan is cached on disk under the user cache directory, keyed by the
include path, every ``cute/**/*.hpp`` mtime, the ``cutlass/version.h``
contents, and the allowlist.  An in-process ``lru_cache`` sits in front of
that file.  The cache is only an accelerator: it is never repository content.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from loguru import logger

class CuteIndexError(RuntimeError):
    """The installed CUTLASS headers cannot be located."""


SYSTEM_INCLUDE = Path("/usr/include")
CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    / "kernel-agent"
    / "cute_index"
)

_ARCH_PREFIXES = (
    ("SM80_", "sm80"),
    ("SM90_", "sm90"),
    ("SM100_", "sm100"),
    ("SM120_", "sm120"),
)


def _arch(name: str) -> str:
    for prefix, arch in _ARCH_PREFIXES:
        if name.startswith(prefix):
            return arch
    return "generic"


def _family(header: str, name: str) -> str:
    """Directory-driven family; an SM-prefixed symbol is always an atom."""
    if _arch(name) != "generic":
        stem = Path(header).stem
        if stem.startswith("copy"):
            return "copy_atom"
        if stem.startswith("mma"):
            return "mma_atom"
        return "mma_atom" if "MMA" in name else "copy_atom"
    parts = Path(header).parts
    if "algorithm" in parts:
        return "algorithm"
    return "core"


def _type_pattern(name: str) -> re.Pattern:
    return re.compile(
        rf"^\s*(?:struct|class|using|typedef)\s+{re.escape(name)}\b"
    )


def _function_patterns(name: str) -> list[re.Pattern]:
    # File-scope declarations start the line; member declarations are
    # indented.  Calls such as ``tiled.get_slice(...)`` do not start the
    # stripped line with the name, so they cannot masquerade as signatures.
    return [
        re.compile(rf"^{re.escape(name)}\s*\("),
        re.compile(rf"^\s*{re.escape(name)}\s*\("),
    ]


_TERMINATORS = (";", "{", "}", ":", "*/")
_SIGNATURE_PREFIX = re.compile(r"^[\w\s<>,:*&=\.]+$")


def _in_template_block(lines: list[str], index: int) -> bool:
    """Walk back over a template header/constraint to its ``template <``."""
    probe = index
    while probe >= 0 and index - probe <= 12:
        stripped = lines[probe].strip()
        if stripped.startswith("template <"):
            return True
        if not stripped or stripped.startswith("//"):
            probe -= 1
            continue
        if stripped.endswith((";", "{", "}")):
            return False
        probe -= 1
    return False


def _declaration_context(lines: list[str], index: int) -> bool:
    """Whether the line at ``index`` starts a declaration, not a call.

    A call site usually has an expression on the previous line (``return
    cute::make_tuple(``, ``auto x =``), while a declaration follows a
    completed construct (``;``/``{``/``}``/``:``/``*/``) or a signature
    prefix such as a return type and the ``template <...>`` line above it.
    """
    probe = index - 1
    while probe >= 0:
        stripped = lines[probe].strip()
        if not stripped:
            probe -= 1
            continue
        if stripped.startswith(("template <", "#")):
            return True
        if stripped.endswith(_TERMINATORS):
            return True
        if stripped.endswith(">") and _in_template_block(lines, probe):
            return True
        if stripped.startswith(("//", "/*", "*")):
            probe -= 1
            continue
        if _SIGNATURE_PREFIX.fullmatch(stripped):
            probe -= 1
            continue
        return False
    return True


def _signature(code: str, atom: bool) -> str:
    line = code.split("//", 1)[0].strip()
    if atom:
        for stop in ("{", ";"):
            if stop in line:
                line = line.split(stop, 1)[0]
    elif line.endswith("{"):
        line = line[:-1].rstrip()
    return " ".join(line.split())


def _find(name: str, loaded: list[tuple[Path, list[str]]]):
    atom = _arch(name) != "generic"
    patterns = (
        [_type_pattern(name)] if atom else _function_patterns(name)
    )
    ordered = sorted(
        loaded, key=lambda item: (item[0].stem != name, str(item[0]))
    )
    for pattern in patterns:
        for path, lines in ordered:
            for index, line in enumerate(lines):
                code = line.split("//", 1)[0]
                if not code.strip():
                    continue
                match = pattern.search(code)
                if not match:
                    continue
                if not atom and not _declaration_context(lines, index):
                    continue
                # The signature first line: type declarations are
                # single-line in both trees; a continued struct/using is
                # still best represented by its first line.
                signature = _signature(lines[index], atom=atom)
                if signature:
                    return signature, path
    return None, None


def _scan_headers(include: Path, allowlist: tuple[str, ...]) -> list[dict]:
    loaded: list[tuple[Path, list[str]]] = []
    for path in sorted(include.glob("cute/**/*.hpp")):
        try:
            lines = path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
        except OSError:
            continue
        loaded.append((path, lines))
    entries: list[dict] = []
    for name in allowlist:
        signature, path = _find(name, loaded)
        if signature is None:
            continue
        header = path.relative_to(include).as_posix()
        entries.append(
            {
                "name": name,
                "signature": signature,
                "header": header,
                "arch": _arch(name),
                "family": _family(header, name),
            }
        )
    return entries


def _cache_key(include: Path, allowlist: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(str(include).encode("utf-8"))
    for path in sorted(include.glob("cute/**/*.hpp")):
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            continue
        digest.update(path.relative_to(include).as_posix().encode("utf-8"))
        digest.update(str(mtime).encode("ascii"))
    try:
        digest.update((include / "cutlass" / "version.h").read_bytes())
    except OSError:
        digest.update(b"unknown-version")
    digest.update("\n".join(allowlist).encode("utf-8"))
    return digest.hexdigest()[:16]


def _write_cache(path: Path, entries: list[dict]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(entries, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(path)
    except OSError as exc:
        logger.warning(f"Could not write the CuTe index cache: {exc}")


@lru_cache(maxsize=8)
def _index(
    include_str: str,
    key: str,
    cache_dir_str: str,
    allowlist: tuple[str, ...],
) -> tuple[dict, ...]:
    cache_path = Path(cache_dir_str) / f"cute_index_{key}.json"
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return tuple(entry for entry in raw if isinstance(entry, dict))
    except (OSError, ValueError):
        pass
    entries = _scan_headers(Path(include_str), allowlist)
    _write_cache(cache_path, entries)
    return tuple(entries)


@lru_cache(maxsize=4)
def _discover(env_include: str, system_include: str) -> Path:
    candidates = []
    if env_include:
        candidates.append(Path(env_include))
    candidates.append(Path(system_include))
    for candidate in candidates:
        if (candidate / "cute").is_dir():
            return candidate
    raise CuteIndexError(
        "CUTLASS headers not found (checked CUTLASS_INCLUDE and "
        f"{system_include}). Set CUTLASS_INCLUDE to the CUTLASS include "
        "directory: export CUTLASS_INCLUDE=<cutlass source root>/include"
    )


def discover_include() -> Path:
    """The installed CUTLASS include root; raises when it is absent."""
    return _discover(
        os.environ.get("CUTLASS_INCLUDE", ""), str(SYSTEM_INCLUDE)
    )


def build_index(allowlist) -> list[dict]:
    """Extract or load the runtime index for the installed CUTLASS."""
    include = discover_include()
    allowlist = tuple(allowlist)
    key = _cache_key(include, allowlist)
    cached = _index(str(include), key, str(CACHE_DIR), allowlist)
    return [dict(entry) for entry in cached]
