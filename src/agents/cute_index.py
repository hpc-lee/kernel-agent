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
# Bump when the extracted schema/semantics change, so old disk caches are
# not reused.
_INDEX_REVISION = "3"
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


def _full_signature(lines: list[str], index: int, start: int) -> str:
    """The declaration through its balanced closing parenthesis."""
    buf = lines[index].split("//", 1)[0][start:]
    depth = buf.count("(") - buf.count(")")
    nxt = index + 1
    while depth > 0 and nxt < len(lines) and nxt <= index + 12:
        piece = lines[nxt].split("//", 1)[0].strip()
        buf += " " + piece
        depth += piece.count("(") - piece.count(")")
        nxt += 1
    if depth == 0:
        depth = 0
        for pos, char in enumerate(buf):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return " ".join(buf[: pos + 1].split())
    return " ".join(buf.split())


def _param_count(full: str) -> int:
    """Top-level comma count in the parameter list, plus one if non-empty."""
    start = full.find("(")
    if start < 0:
        return 0
    round_ = angle = square = brace = 0
    commas = 0
    content = False
    for char in full[start + 1 :]:
        if char == "(":
            round_ += 1
        elif char == ")":
            if round_ == 0:
                break
            round_ -= 1
        elif char == "<":
            angle += 1
        elif char == ">":
            if angle > 0:
                angle -= 1
        elif char == "[":
            square += 1
        elif char == "]":
            if square > 0:
                square -= 1
        elif char == "{":
            brace += 1
        elif char == "}":
            if brace > 0:
                brace -= 1
        elif not (angle or square or brace):
            if char == ",":
                commas += 1
            elif not char.isspace():
                content = True
    return 0 if not content and commas == 0 else commas + 1


def _join_template(lines: list[str], start: int) -> str:
    parts = []
    probe = start
    while probe < len(lines) and probe - start <= 12:
        piece = lines[probe].split("//", 1)[0].strip()
        if piece:
            parts.append(piece)
        if piece.endswith(">"):
            break
        probe += 1
    return " ".join(" ".join(parts).split())


def _template_info(lines: list[str], index: int) -> tuple[bool, str]:
    """The template header directly above a declaration, if any."""
    probe = index - 1
    while probe >= 0 and index - probe <= 12:
        stripped = lines[probe].split("//", 1)[0].strip()
        if not stripped:
            probe -= 1
            continue
        if stripped.startswith("template <"):
            return True, _join_template(lines, probe)
        if stripped.endswith((";", "{", "}")):
            return False, ""
        if stripped.startswith(("/*", "*")):
            probe -= 1
            continue
        if _SIGNATURE_PREFIX.fullmatch(stripped):
            probe -= 1
            continue
        return False, ""
    return False, ""


def _collect(name: str, loaded: list[tuple[Path, list[str]]]):
    """Declarations for one name: one type, or up to three overloads."""
    atom = _arch(name) != "generic"
    patterns = (
        [_type_pattern(name)] if atom else _function_patterns(name)
    )
    limit = 1 if atom else 3
    ordered = sorted(
        loaded, key=lambda item: (item[0].stem != name, str(item[0]))
    )
    results = []
    seen = set()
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
                display = _signature(lines[index], atom=atom)
                if not display:
                    continue
                full = _full_signature(lines, index, match.start())
                key = " ".join(full.split())
                if key in seen:
                    continue
                seen.add(key)
                is_template, template_params = _template_info(lines, index)
                results.append(
                    {
                        "display": display,
                        "params": _param_count(full),
                        "path": path,
                        "line": index + 1,
                        "is_template": is_template,
                        "template_params": template_params,
                    }
                )
                if len(results) >= limit:
                    return results
        if results:
            # Prefer the file-scope declaration: the indented pattern would
            # otherwise add member overloads/call sites for the same name.
            return results
    return results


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
        found = _collect(name, loaded)
        if not found:
            continue
        first = found[0]
        header = first["path"].relative_to(include).as_posix()
        entries.append(
            {
                "name": name,
                "signature": first["display"],
                "signatures": [item["display"] for item in found],
                "signature_params": [item["params"] for item in found],
                "header": header,
                "line": first["line"],
                "arch": _arch(name),
                "family": _family(header, name),
                "is_template": first["is_template"],
                "template_params": first["template_params"],
            }
        )
    return entries


def _cache_key(include: Path, allowlist: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(_INDEX_REVISION.encode("ascii"))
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


def families() -> list[int]:
    """Architecture families present in the runtime index, e.g. ``[80, 90]``.

    The family comes from the ``arch`` tag assigned while scanning the
    installed headers (``SM100_...`` becomes ``sm100``).  Building the index
    again is an in-process cache hit, so no header is rescanned.  A host
    with CUTLASS 3.5.1 exposes only 80/90; a 4.9 host exposes 80/90/100/120.
    """
    # Imported lazily: cute_api imports this module, so a module-level import
    # would be circular.
    from .cute_api import ALLOWLIST

    found = set()
    for entry in build_index(ALLOWLIST):
        match = re.fullmatch(r"sm(\d+)", str(entry.get("arch", "")))
        if match:
            found.add(int(match.group(1)))
    return sorted(found)
