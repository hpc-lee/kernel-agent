"""Mine usage examples from the host's installed CUTLASS tree.

Nothing is checked in: the index and fragments are built from
``<CUTLASS_INCLUDE>/..`` and cached under
``~/.cache/kernel-agent/cute_examples``.  A host without examples is a
no-op (logged, never an exception), so the generation prompt degrades to
the strategy text plus the card.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from loguru import logger

from . import cute_index

CACHE_DIR = cute_index.CACHE_DIR.parent / "cute_examples"
_MAX_FILES = 400
_MAX_LINES = 60
# Bump when the fragment strategy changes so an old cached fragment cannot
# bypass the new selection rules.
_FRAGMENT_REVISION = "2"
_MAX_INCLUDES = 5
_SIGNATURE_LINES = 4
_ATOM = re.compile(r"\bSM\d+_[A-Za-z0-9_]+\b")
# Only headers that describe CuTe/CUTLASS/CUDA itself; tutorial wrappers
# (cstdio, thrust, ...) are noise in a call-shape anchor.
_INCLUDE = re.compile(
    r'^\s*#\s*include\s*[<"](?:cute/|cutlass/|cuda_|cuda/)'
)
_KEY_CALL = re.compile(
    r"make_tiled_mma|partition_A|partition_B|partition_fragment_C|"
    r"gemm\(|copy\(|cp_async|mbarrier|tma",
    re.I,
)
_PROTECTED_CALL = re.compile(r"make_tiled_mma|gemm\(", re.I)
_DROPPABLE_CALL = re.compile(r"copy\(|cp_async|mbarrier", re.I)
# Lines that only exist to run or print a tutorial, never to define the
# device computation.  They are removed before the fragment is injected.
_STRIP_LINE = re.compile(
    r"\bprintf\b|\bprint\s*\(|\bstd::cout\b|<<<|>>>|"
    r"^\s*int\s+main\s*\(",
)
_NO_REFERENCE = "no usage reference on this host"
_SCAN_SUBDIRS = ("examples/cute", "test/unit/cute", "examples")


def _include_root() -> Path | None:
    try:
        include = cute_index.discover_include()
    except cute_index.CuteIndexError:
        return None
    return include.parent


def _collect_files(root: Path) -> tuple[list[Path], bool]:
    """Sorted example files under the three candidate roots, capped."""
    found: dict[str, Path] = {}
    for rel in _SCAN_SUBDIRS:
        base = root / rel
        if not base.is_dir():
            continue
        for pattern in ("*.cu", "*.hpp"):
            for path in base.rglob(pattern):
                try:
                    found[path.relative_to(root).as_posix()] = path
                except ValueError:
                    continue
    ordered = [found[name] for name in sorted(found)]
    if len(ordered) > _MAX_FILES:
        logger.warning(
            f"cute examples: {len(ordered)} files found; indexing the first "
            f"{_MAX_FILES} by path"
        )
        return ordered[:_MAX_FILES], True
    return ordered, False


def _index_key(root: Path, files: list[Path]) -> str:
    mtimes = []
    for path in files:
        try:
            mtimes.append(path.stat().st_mtime_ns)
        except OSError:
            pass
    newest = max(mtimes) if mtimes else 0
    return hashlib.sha1(
        f"{root}|{newest}|{len(files)}".encode("utf-8")
    ).hexdigest()[:16]


def _match_delimiter(
    text: str, open_pos: int, opener: str, closer: str
) -> int | None:
    """Index of the matching closer, ignoring comments and strings."""
    depth = 0
    i = open_pos
    while i < len(text):
        char = text[i]
        if char == "/" and i + 1 < len(text):
            if text[i + 1] == "/":
                newline = text.find("\n", i + 2)
                if newline < 0:
                    return None
                i = newline + 1
                continue
            if text[i + 1] == "*":
                end = text.find("*/", i + 2)
                if end < 0:
                    return None
                i = end + 2
                continue
        if char in "\"'":
            quote = char
            i += 1
            while i < len(text):
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _signature(text: str, start: int) -> tuple[int, int] | None:
    """``(open_paren, body_brace)`` for the declaration at ``start``.

    Attribute parentheses such as ``__launch_bounds__(...)`` are skipped:
    only the parameter list is followed by the function body's ``{``.
    """
    i = start
    while i < len(text):
        char = text[i]
        if char in "\"'":
            quote = char
            i += 1
            while i < len(text):
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if char == "(":
            close = _match_delimiter(text, i, "(", ")")
            if close is None:
                return None
            probe = close + 1
            while probe < len(text) and text[probe].isspace():
                probe += 1
            for keyword in ("const", "noexcept", "override", "final"):
                if text.startswith(keyword, probe):
                    probe += len(keyword)
                    while probe < len(text) and text[probe].isspace():
                        probe += 1
            if probe < len(text) and text[probe] == "{":
                return i, probe
            i = close + 1
            continue
        if char == "{":
            return None
        i += 1
    return None


def _global_functions(text: str) -> list[dict]:
    """``__global__`` functions with 1-based line ranges."""
    functions = []
    for match in re.finditer(r"__global__\b", text):
        found = _signature(text, match.end())
        if found is None:
            continue
        open_paren, brace = found
        close = _match_delimiter(text, brace, "{", "}")
        if close is None:
            continue
        before = text[match.end() : open_paren]
        names = re.findall(r"[A-Za-z_]\w*", before)
        if not names:
            continue
        name = names[-1]
        if name in {"void", "static", "inline", "const"}:
            continue
        functions.append(
            {
                "name": name,
                "start": text.count("\n", 0, match.start()) + 1,
                "end": text.count("\n", 0, close) + 1,
            }
        )
    return functions


def _entry(root: Path, path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return {
        "path": path.relative_to(root).as_posix(),
        "atoms": sorted(set(_ATOM.findall(text))),
        "functions": _global_functions(text),
        "has_tiled_mma": "make_tiled_mma" in text,
        "has_partition": (
            "partition_A" in text or "partition_B" in text
        ),
        "has_gemm": "gemm(" in text,
    }


def _load_index(root: Path) -> tuple[list[dict], str | None]:
    files, truncated = _collect_files(root)
    if not files:
        return [], None
    key = _index_key(root, files)
    cache = Path(CACHE_DIR) / key / "index.json"
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(
            data.get("entries"), list
        ):
            return data["entries"], key
    except (OSError, ValueError):
        pass
    entries = []
    for path in files:
        entry = _entry(root, path)
        if entry is not None:
            entries.append(entry)
    payload = {
        "root": str(root),
        "key": key,
        "file_count": len(files),
        "truncated": truncated,
        "entries": entries,
    }
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(cache)
    except OSError as exc:
        logger.warning(f"Could not write the cute example index: {exc}")
    return entries, key


def _arch_number(sm: str) -> int | None:
    match = re.fullmatch(r"sm_(\d+)[a-z]?", (sm or "").strip().lower())
    return int(match.group(1)) if match else None


def _family_from_atoms(atoms, arch: int) -> int | None:
    decade = arch // 10
    found = set()
    for atom in atoms:
        match = re.match(r"SM(\d+)_", atom)
        if match:
            number = int(match.group(1))
            # Same decade and not newer than the target.
            if number // 10 == decade and number <= arch:
                found.add(number)
    return max(found) if found else None


def _choose_family(
    sm: str,
    entries: list[dict],
    family: int | None,
    atoms: set[str] | None,
) -> int | None:
    if family is not None:
        return family
    arch = _arch_number(sm)
    if arch is None:
        return None
    if atoms:
        chosen = _family_from_atoms(atoms, arch)
        if chosen is not None:
            return chosen
    everything = [
        atom for entry in entries for atom in entry.get("atoms", ())
    ]
    return _family_from_atoms(everything, arch)


def _score(entry: dict, family: int) -> tuple[int, list[str]]:
    prefix = f"SM{family}_"
    same = [
        atom for atom in entry.get("atoms", ()) if atom.startswith(prefix)
    ]
    other = [
        atom
        for atom in entry.get("atoms", ())
        if re.match(r"SM\d+_", atom) and not atom.startswith(prefix)
    ]
    score = 0
    if same:
        score += 3
    if entry.get("has_tiled_mma"):
        score += 2
    if entry.get("has_partition"):
        score += 2
    if entry.get("has_gemm"):
        score += 3
    if other and not same:
        score -= 4
    if "tutorial" in entry.get("path", "").lower():
        score += 1
    return score, same


def _fragment_cache(
    key: str,
    family: int,
    sm: str,
    atoms: set[str] | None,
) -> Path:
    digest = hashlib.sha1(
        f"{_FRAGMENT_REVISION}|{key}|{family}|{sm}|"
        f"{','.join(sorted(atoms or ()))}".encode("utf-8")
    ).hexdigest()[:16]
    return Path(CACHE_DIR) / key / f"fragment_{digest}.json"


def _extract(
    root: Path,
    entry: dict,
    family: int,
    same: list[str],
    atoms: set[str] | None,
    key: str,
    sm: str,
) -> tuple[str, str] | None:
    cache = _fragment_cache(key, family, sm, atoms)
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("text"):
            return data["text"], data.get("provenance", "")
    except (OSError, ValueError):
        pass
    path = root / entry["path"]
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    functions = entry.get("functions") or []
    if not functions:
        return None

    def line_of(atom: str) -> int | None:
        position = text.find(atom)
        if position < 0:
            return None
        return text.count("\n", 0, position) + 1

    def holds(function: dict, atom: str) -> bool:
        line = line_of(atom)
        return (
            line is not None
            and function["start"] <= line <= function["end"]
        )

    # The anchor is a same-family usage example, potentially with a
    # different tile size; it is a call-shape reference, not a copyable
    # implementation.
    function = None
    for atom in atoms or ():
        if atom not in text:
            continue
        function = next(
            (item for item in functions if holds(item, atom)), None
        )
        if function is not None:
            break
    if function is None:
        for atom in same:
            if atom not in text:
                continue
            function = next(
                (item for item in functions if holds(item, atom)),
                None,
            )
            if function is not None:
                break
    if function is None and (
        entry.get("has_tiled_mma") or entry.get("has_gemm")
    ):
        function = max(
            functions,
            key=lambda item: (
                item["end"] - item["start"],
                -item["start"],
            ),
        )
    if function is None:
        return None
    lines = text.splitlines()
    total = len(lines)
    includes = [
        line.strip() for line in lines if _INCLUDE.match(line)
    ][:_MAX_INCLUDES]
    fstart, fend = function["start"], function["end"]
    # The signature is always kept (at most four lines) and marked
    # protected so neither cap loop can drop it.
    intervals = [
        (
            fstart,
            min(fend, fstart + _SIGNATURE_LINES - 1),
            True,
            False,
        )
    ]
    for line_no in range(fstart, fend + 1):
        if not _KEY_CALL.search(lines[line_no - 1]):
            continue
        start = max(fstart, line_no - 3)
        end = min(fend, line_no + 3)
        block = "\n".join(lines[start - 1 : end])
        protected = bool(_PROTECTED_CALL.search(block))
        droppable = bool(_DROPPABLE_CALL.search(block)) and not protected
        intervals.append((start, end, protected, droppable))
    body_text = "\n".join(lines[fstart - 1 : fend])
    # A real tutorial may construct its TiledMMA in the host wrapper
    # outside the __global__; include that call shape when the body has
    # none, so the anchor still shows how the atom becomes a tiled MMA.
    for token, pattern in (
        ("make_tiled_mma", re.compile("make_tiled_mma")),
        ("gemm(", re.compile(r"gemm\(")),
    ):
        if token in body_text:
            continue
        file_hits = [
            number
            for number in range(1, total + 1)
            if pattern.search(lines[number - 1])
        ]
        if file_hits:
            line_no = file_hits[0]
            intervals.append(
                (
                    max(1, line_no - 3),
                    min(total, line_no + 3),
                    True,
                    False,
                )
            )
    merged = []
    for start, end, _, _ in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
        else:
            merged.append((start, end))
    classified = []
    for start, end in merged:
        block = "\n".join(lines[start - 1 : end])
        protected = bool(_PROTECTED_CALL.search(block))
        droppable = bool(_DROPPABLE_CALL.search(block)) and not protected
        classified.append((start, end, protected, droppable))

    def render(items):
        output = list(includes)
        for start, end, _, _ in items:
            output.append("  // ...")
            output.extend(lines[start - 1 : end])
        return [
            line for line in output if not _STRIP_LINE.search(line)
        ]

    # Budget: first drop copy/cp_async/mbarrier windows, then other
    # non-protected windows; never drop gemm( or make_tiled_mma.
    while len(render(classified)) > _MAX_LINES:
        drop = next(
            (
                index
                for index in range(len(classified) - 1, -1, -1)
                if classified[index][3] and not classified[index][2]
            ),
            None,
        )
        if drop is None:
            break
        classified.pop(drop)
    while len(render(classified)) > _MAX_LINES:
        drop = next(
            (
                index
                for index in range(len(classified) - 1, -1, -1)
                if not classified[index][2]
            ),
            None,
        )
        if drop is None:
            break
        classified.pop(drop)
    if len(render(classified)) > _MAX_LINES:
        focused = []
        for start, end, protected, _ in classified:
            if not protected:
                continue
            key_lines = [
                number
                for number in range(start, end + 1)
                if _PROTECTED_CALL.search(lines[number - 1])
            ]
            if key_lines:
                for number in key_lines:
                    focused.append(
                        (max(1, number - 1), min(total, number + 1))
                    )
            else:
                focused.append((start, min(end, start + 3)))
        merged = []
        for start, end in sorted(focused):
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (
                    merged[-1][0],
                    max(merged[-1][1], end),
                )
            else:
                merged.append((start, end))
        classified = [
            (start, end, True, False) for start, end in merged
        ]
    kept = render(classified)
    if len(kept) > _MAX_LINES:
        logger.warning(
            "cute example fragment still exceeds the line cap; keeping "
            "the protected gemm/make_tiled_mma calls"
        )
    fragment = "\n".join(kept)
    provenance = (
        f"{entry['path']}:{function['start']}-{function['end']}"
    )
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(
                {"text": fragment, "provenance": provenance},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning(f"Could not cache the cute example fragment: {exc}")
    return fragment, provenance


def reference_for(
    sm: str,
    atoms: set[str] | None = None,
    family: int | None = None,
) -> tuple[str, str]:
    """Best installed example for ``sm``; ``("", "")`` when there is none.

    ``atoms`` and ``family`` normally come from the card (so the anchor
    matches the family the card offers).  A requested atom is a preference,
    not a filter: the same family with another tile size is a valid anchor.
    Without them the family is derived from the target's decade and the
    atoms present in the example tree.
    """
    root = _include_root()
    if root is None:
        logger.info(_NO_REFERENCE)
        return "", ""
    entries, key = _load_index(root)
    if not entries or key is None:
        logger.info(_NO_REFERENCE)
        return "", ""
    chosen_family = _choose_family(sm, entries, family, atoms)
    if chosen_family is None:
        logger.info(_NO_REFERENCE)
        return "", ""
    ranked = []
    for entry in entries:
        score, same = _score(entry, chosen_family)
        if same:
            ranked.append((-score, entry["path"], entry, same))
    if not ranked:
        logger.info(_NO_REFERENCE)
        return "", ""
    ranked.sort(key=lambda item: (item[0], item[1]))
    for _, _, entry, same in ranked:
        extracted = _extract(
            root, entry, chosen_family, same, atoms, key, sm
        )
        if extracted is not None:
            return extracted
    logger.info(_NO_REFERENCE)
    return "", ""
