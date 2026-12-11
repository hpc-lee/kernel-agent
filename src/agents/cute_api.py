"""Per-architecture CuTe API cards rendered from the runtime host index."""
from __future__ import annotations

import difflib
import re
from pathlib import Path

from . import cute_index
from .cute_index import CuteIndexError

# Architecture-independent allowlist.  The runtime index only contains the
# names that actually exist in the installed CUTLASS headers; an SM100/SM120
# name is simply absent on a 3.5.1 host.
ALLOWLIST = (
    # Structure and layout algebra.
    "make_tensor",
    "make_layout",
    "make_shape",
    "make_stride",
    "make_gmem_ptr",
    "make_smem_ptr",
    "make_rmem_ptr",
    "make_tiled_mma",
    "make_tiled_copy",
    "make_fragment_like",
    "make_identity_tensor",
    "make_coord",
    "local_tile",
    "local_partition",
    "tile_to_shape",
    "zipped_divide",
    "composition",
    "complement",
    "logical_divide",
    "size",
    "shape",
    "stride",
    "layout",
    "get_slice",
    "get_thread_slice",
    # Tensor algorithms.
    "gemm",
    "copy",
    "clear",
    "fill",
    "axpby",
    "prefetch",
    # TiledMMA/TiledCopy partitioning (core).
    "partition_A",
    "partition_B",
    "partition_C",
    "partition_fragment_C",
    # Atoms.
    "SM80_16x8x8_F32TF32TF32F32_TN",
    "SM80_16x8x4_F32TF32TF32F32_TN",
    "SM80_CP_ASYNC_CACHEALWAYS",
    "SM80_CP_ASYNC_CACHEGLOBAL",
    "SM90_64x128x8_F32TF32TF32_SS_TN",
    "SM90_64x128x16_F32F16F16_SS",
    "SM90_64x128x16_F32BF16BF16_SS",
    "SM90_TMA_LOAD",
    "SM90_TMA_LOAD_MULTICAST",
    "SM90_TMA_STORE",
    "SM100_MMA_TF32_SS",
    "SM100_MMA_F16BF16_SS",
    "SM100_MMA_F8F6F4_SS",
    "SM100_TMA_LOAD",
    "SM100_TMA_2SM_LOAD",
    "SM120_16x8x32_TN",
)

# Technique -> selected families.  "swizzle" selects the single core entry
# named swizzle; all other tokens name a family.
TECHNIQUE_FAMILIES = {
    "wgmma_async": ("mma_atom", "algorithm"),
    "tensor_core_utilization": ("mma_atom", "algorithm"),
    "ampere_3xtf32_gemm": ("mma_atom", "algorithm"),
    "cp_async_pipelining": ("copy_atom", "algorithm"),
    "double_buffering": ("copy_atom", "algorithm"),
    "tma_swizzle_bank_conflicts": ("copy_atom",),
    "shared_memory_tiled_swizzle": ("core", "algorithm"),
    "memory_coalescing_optimization": ("core", "algorithm"),
    "register_blocking": ("core", "algorithm"),
    # Names that carry a ### CuTe mapping section in the knowledge base.
    "warp_specialization": ("mma_atom", "copy_atom"),
    "tma_async_copy": ("copy_atom",),
    "thread_block_cluster": ("copy_atom",),
    "mma_sync_instructions": ("mma_atom", "algorithm"),
    "cluster_geometry_tuning": ("copy_atom",),
    "async_pipeline_sync_reduction": ("copy_atom", "algorithm"),
    "tcgen05_blackwell": ("mma_atom", "copy_atom"),
    "sm90_gemm_tma_warpspecialized": (
        "mma_atom", "copy_atom", "algorithm"
    ),
    "sm90_gemm_cpasync_warpspecialized": (
        "mma_atom", "copy_atom", "algorithm"
    ),
    "sm100_gemm_tcgen05_mainline": (
        "mma_atom", "copy_atom", "algorithm"
    ),
    "tma_multicast_swizzle": ("copy_atom",),
    "cluster_coordination": ("copy_atom",),
}

_MAX_LINES = 45
_MAX_CHARS = 6000
_SIGNATURE_LIMIT = 150

# Members of ThrMMA / TiledCopy: they are called on the object, never as a
# free function, so a bare declaration would mislead the model.
_MEMBER_METHODS = {
    "partition_A": (
        "- thr_mma.partition_A(tensorA) -> partitioned smem tensor  "
        "[member of ThrMMA]"
    ),
    "partition_B": (
        "- thr_mma.partition_B(tensorB) -> partitioned smem tensor  "
        "[member of ThrMMA]"
    ),
    "partition_C": (
        "- thr_mma.partition_C(tensorC) -> partitioned smem tensor  "
        "[member of ThrMMA]"
    ),
    "get_slice": (
        "- thr_copy.get_slice(tid) -> per-thread view  [member of TiledCopy]"
    ),
    "get_thread_slice": (
        "- thr_copy.get_thread_slice(tid) -> per-thread view  "
        "[member of TiledCopy]"
    ),
}

# Cut-off priority: the renderer discards from the end, so layout algebra
# (last) goes before atoms, algorithms, partition helpers, and skeletons.
_SKELETON_NAMES = {
    "make_tiled_mma",
    "make_tiled_copy",
    "make_tensor",
    "make_layout",
    "make_smem_ptr",
    "make_gmem_ptr",
    "get_slice",
}

# Short semantics for the atoms that appear most often in a card.  Atoms
# without a note fall back to their declaration line.
_ATOM_NOTES = {
    "SM80_16x8x8_F32TF32TF32F32_TN": (
        "tf32, m16n8k8, A row-major B col-major"
    ),
    "SM80_16x8x4_F32TF32TF32F32_TN": "tf32, m16n8k4",
    "SM80_CP_ASYNC_CACHEALWAYS": "cp.async gmem->smem, 16B per thread",
    "SM80_CP_ASYNC_CACHEGLOBAL": "cp.async gmem->smem, 16B, bypass L1",
    "SM90_64x128x8_F32TF32TF32_SS_TN": (
        "tf32, m64n128k8, A row-major B col-major, shared-shared"
    ),
    "SM90_64x128x16_F32F16F16_SS": "fp16/bf16, m64n128k16",
    "SM90_64x128x16_F32BF16BF16_SS": "bf16, m64n128k16",
    "SM90_TMA_LOAD": "bulk tensor load gmem->smem, needs mbarrier",
    "SM90_TMA_STORE": "bulk tensor store smem->gmem",
    "SM100_MMA_TF32_SS": "tcgen05 tf32, single-SM, shared-shared",
    "SM100_MMA_F16BF16_SS": "tcgen05 fp16/bf16, single-SM",
    "SM100_TMA_2SM_LOAD": "bulk tensor load for 2-SM pairs",
    "SM120_16x8x32_TN": "tf32, m16n8k32",
}


def _arch_number(sm: str) -> int | None:
    """``sm_103a`` -> 103, ``sm_90`` -> 90, anything else -> None."""
    match = re.fullmatch(r"sm_(\d+)[a-z]?", (sm or "").strip().lower())
    return int(match.group(1)) if match else None


def compatible_arches(sm: str) -> frozenset[str]:
    """Arch tags the installed CUTLASS offers for ``sm``.

    A family is compatible only when it is the same generation as the
    target: ``f // 10 == arch // 10``.  Cross-generation fallback is
    deliberately rejected because the lower family's atoms may not exist
    on the newer target (wgmma, for example, is unavailable from sm_100).
    Thus sm_103a uses sm100 and sm_121a uses sm120, while sm_130a gets no
    family (sm120 is a different generation) even when sm120 is installed.

    The families are runtime data, not a checked-in SM table.  A 3.5.1
    host declares only 80/90, so sm_103a gets no atom family at all; a 4.9
    host declares 80/90/100/120.  If a future CUTLASS adds an SM130
    family, sm_130a automatically uses sm130.
    """
    arch = _arch_number(sm)
    if arch is None:
        return frozenset({"generic"})
    eligible = [
        f for f in cute_index.families() if f // 10 == arch // 10
    ]
    if not eligible:
        return frozenset({"generic"})
    return frozenset({"generic", f"sm{max(eligible)}"})


def _clip_signature(signature: str) -> str:
    """Trim a long signature at a completed ')' or '>', never mid-template.

    A declaration that continues past its first line ends in ',' or '(';
    mark that explicitly so the reader does not take it for the whole
    parameter list.
    """
    signature = signature.rstrip()
    if len(signature) > _SIGNATURE_LIMIT:
        window = signature[:_SIGNATURE_LIMIT]
        cut = max(window.rfind(")"), window.rfind(">"))
        if cut >= 0:
            return signature[: cut + 1] + " ..."
    if signature.endswith((",", "(")):
        return signature.rstrip(",(").rstrip() + " ..."
    return signature


def _split_template_params(raw: str) -> list[str]:
    text = raw or ""
    start = text.find("<")
    end = text.rfind(">")
    if start < 0 or end <= start:
        return []
    inner = text[start + 1 : end]
    params = []
    depth = 0
    current = []
    for char in inner:
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            if depth > 0:
                depth -= 1
        if char == "," and depth == 0:
            params.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        params.append(tail)
    return [param for param in params if param]


def atom_form(entry: dict) -> tuple[str, str]:
    """Constructible spelling of an atom, plus an optional binding note."""
    name = entry["name"]
    if not entry.get("is_template"):
        return name, ""
    params = _split_template_params(entry.get("template_params", ""))
    if params and all("=" in param for param in params):
        return f"{name}<>", ""
    if name.startswith("SM80_CP_ASYNC_CACHE"):
        return (
            f"{name}<uint128_t>",
            "half_t/float trigger a static_assert",
        )
    if (
        name.startswith("SM90_")
        and not name.endswith(("_TN", "_NT"))
        and name.endswith(("_SS", "_RS"))
    ):
        return f"{name}<GMMA::Major::K, GMMA::Major::K>", ""
    header = entry.get("header") or ""
    note = (
        f"template parameters have no default - check {header}"
        if header
        else "template parameters have no default"
    )
    return f"{name}<...>", note


def _render_atom(entry: dict) -> str:
    name = entry["name"]
    form, extra = atom_form(entry)
    note = _ATOM_NOTES.get(name) or f"struct {name}"
    if extra:
        note += "; " + extra
    header = entry.get("header")
    return f"- {form}: {note}  [{header}]" if header else f"- {form}: {note}"


def _render_lines(entry: dict) -> list[str]:
    name = entry["name"]
    if name in _MEMBER_METHODS:
        return [_MEMBER_METHODS[name]]
    if entry.get("family") in ("mma_atom", "copy_atom"):
        return [_render_atom(entry)]
    signatures = entry.get("signatures") or [entry.get("signature", "")]
    counts = entry.get("signature_params") or [0] * len(signatures)
    order = sorted(
        range(len(signatures)), key=lambda index: counts[index], reverse=True
    )
    return [
        f"- {name}: {_clip_signature(signatures[index])}"
        for index in order
    ]


def _cutoff_priority(entry: dict) -> int:
    name = entry.get("name", "")
    family = entry.get("family")
    if name in _SKELETON_NAMES:
        return 0
    if name.startswith(("partition_", "make_fragment_")):
        return 1
    if family in ("mma_atom", "copy_atom"):
        return 2
    if family == "algorithm":
        return 3
    return 4


def _card_header(sm: str) -> str:
    lines = [
        f"Target SM: {sm}. Only declarations valid for this target are "
        "listed.",
        "These are the exact declarations available in the installed "
        "CUTLASS/CuTe; use these names and signatures.",
        "This card lists the most-used declarations, not the whole library "
        "- other CUTLASS/CuTe headers remain allowed.",
    ]
    if sm == "sm_90":
        lines.append(
            "sm_90 without the 'a' suffix cannot use the wgmma atoms; "
            "they require sm_90a."
        )
        lines.append(
            "TMA and thread-block cluster are available from sm_90 on."
        )
    return "\n".join(lines) + "\n"


def _selected(entry: dict, families: set[str]) -> bool:
    return entry.get("family") in families


def _no_atom_hint(
    sm: str, arch: int | None, family: int | None
) -> str:
    """Explain why no atom was rendered, naming the installed families."""
    if family is not None and arch is not None and family != arch:
        return (
            f"No CuTe atom family named exactly sm_{arch} was found; "
            f"the installed CUTLASS only declares the sm{family} family."
        )
    if arch is not None and family is None:
        installed = cute_index.families()
        if installed:
            names = ", ".join(f"sm{f}" for f in installed)
            noun = "family" if len(installed) == 1 else "families"
            return (
                f"No CuTe atom family named exactly sm_{arch} was found; "
                f"the installed CUTLASS only declares the {names} {noun}."
            )
    return (
        f"No CuTe atom is available for {sm} in the installed CUTLASS; "
        "keep the PTX form for this target."
    )


def card_for(sm: str, techniques: list[str]) -> str:
    """Render the host-index declarations relevant to one technique.

    Atoms for other architectures are never rendered.  The skeleton
    constructors (make_tiled_mma/make_tensor and the partition helpers) are
    part of every card because atom entries are unusable without them.  The
    result is capped at 45 lines / 6000 characters.  A technique with no
    mapping, or an empty runtime index, renders nothing.
    """
    families: set[str] = set()
    for technique in techniques or []:
        families.update(TECHNIQUE_FAMILIES.get(technique, ()))
    if not families:
        return ""
    families.add("core")
    entries = cute_index.build_index(ALLOWLIST)
    if not entries:
        return ""
    compatible = compatible_arches(sm)
    arch = _arch_number(sm)
    family = next(
        (
            int(tag[2:])
            for tag in compatible
            if tag.startswith("sm") and tag[2:].isdigit()
        ),
        None,
    )
    viable = [
        entry
        for entry in entries
        if entry.get("arch") in compatible
        and entry.get("name")
        and entry.get("signature")
    ]
    chosen = [entry for entry in viable if _selected(entry, families)]
    chosen.sort(key=_cutoff_priority)
    lines = _card_header(sm).rstrip("\n").splitlines() + [""]
    header_count = len(lines)
    used = sum(len(line) + 1 for line in lines)
    entry_lines = 0
    stop = False
    for entry in chosen:
        if stop:
            break
        for line in _render_lines(entry):
            if (
                len(lines) >= _MAX_LINES
                or used + len(line) + 1 > _MAX_CHARS
            ):
                stop = True
                break
            lines.append(line)
            used += len(line) + 1
            entry_lines += 1
    atom_requested = bool(families & {"mma_atom", "copy_atom"})
    has_atom = any(
        entry.get("family") in ("mma_atom", "copy_atom")
        for entry in viable
    )
    hint_added = False
    hints = []
    if atom_requested and not has_atom:
        hints.append(_no_atom_hint(sm, arch, family))
    for hint in hints:
        while len(lines) > header_count and (
            len(lines) >= _MAX_LINES
            or used + len(hint) + 1 > _MAX_CHARS
        ):
            used -= len(lines.pop()) + 1
            entry_lines -= 1
        lines.append(hint)
        used += len(hint) + 1
        hint_added = True
    if entry_lines == 0 and not hint_added:
        return ""
    return "\n".join(lines)


def atom_entries(sm: str | None = None) -> list[dict]:
    """Atom entries from the runtime index, optionally for one target."""
    compatible = compatible_arches(sm) if sm is not None else None
    entries = []
    for entry in cute_index.build_index(ALLOWLIST):
        if entry.get("family") not in ("mma_atom", "copy_atom"):
            continue
        if compatible is not None and entry.get("arch") not in compatible:
            continue
        entries.append(entry)
    return entries


def _location(entry: dict) -> str:
    header = entry.get("header") or ""
    line = entry.get("line")
    if not header:
        return ""
    return f"  [{header}:{line}]" if line else f"  [{header}]"


def _declaration_line(entry: dict, name: str) -> str:
    signature = entry.get("signature") or ""
    return f"- {name}: {signature}{_location(entry)}".rstrip()


def declarations_for(
    symbols, sm: str, limit: int = 40
) -> str:
    """Exact declarations for the symbols in a compiler error.

    Only declarations usable on ``sm`` are considered.  A missing symbol
    gets a close match from the same installed index, so the repair prompt
    contains a real name instead of a guess.  The result is capped at
    ``limit`` lines.
    """
    wanted = []
    for symbol in symbols or []:
        name = str(symbol).split("::")[-1].strip()
        if name and name not in wanted:
            wanted.append(name)
    if not wanted:
        return ""
    entries = cute_index.build_index(ALLOWLIST)
    compatible = compatible_arches(sm)
    usable = [
        entry
        for entry in entries
        if entry.get("arch") in compatible and entry.get("name")
    ]
    by_name = {}
    for entry in usable:
        by_name.setdefault(entry["name"], entry)
    lines = []
    for name in wanted:
        entry = by_name.get(name)
        if entry is not None:
            lines.append(_declaration_line(entry, name))
            continue
        close = difflib.get_close_matches(
            name, sorted(by_name), n=1, cutoff=0.6
        )
        if close:
            suggestion = by_name[close[0]]
            lines.append(
                f"- {name}: not found; closest {close[0]}: "
                f"{suggestion.get('signature', '')}"
                f"{_location(suggestion)}"
            )
        else:
            lines.append(
                f"- {name}: not found in the installed CUTLASS for {sm}"
            )
    return "\n".join(lines[: max(0, limit)])


_KB_ROOT = Path(__file__).resolve().parents[2] / "knowledge_base"


def _document_names(root: Path) -> set[str]:
    names: set[str] = set()
    for directory in ("strategies", "combinations"):
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.md")):
            if path.name.lower() != "readme.md":
                names.add(path.stem)
    return names


def _mapped_document_names(root: Path) -> set[str]:
    names: set[str] = set()
    for directory in ("strategies", "combinations"):
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.md")):
            if "### CuTe mapping" in path.read_text(encoding="utf-8"):
                names.add(path.stem)
    return names


def validate_doc_coverage(root) -> None:
    """Mapped documents and technique keys must name real documents."""
    root = Path(root)
    documents = _document_names(root)
    missing = sorted(_mapped_document_names(root) - set(TECHNIQUE_FAMILIES))
    unknown = sorted(set(TECHNIQUE_FAMILIES) - documents)
    problems = []
    if missing:
        problems.append(
            "CuTe mapping documents without a technique mapping: "
            + ", ".join(missing)
        )
    if unknown:
        problems.append(
            "technique mappings without a document: " + ", ".join(unknown)
        )
    if problems:
        raise RuntimeError("; ".join(problems))


if _KB_ROOT.is_dir():
    validate_doc_coverage(_KB_ROOT)
