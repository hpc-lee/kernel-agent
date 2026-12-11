"""Per-architecture CuTe API cards rendered from the runtime host index."""
from __future__ import annotations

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
    "partition_fragment_A",
    "partition_fragment_B",
    "partition_fragment_C",
    "make_fragment_A",
    "make_fragment_B",
    "make_fragment_C",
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

# Target SM -> the arch tags whose entries it may use.  An atom tagged for a
# different arch is never rendered.
_COMPATIBLE_ARCHES = {
    "sm_80": frozenset({"generic", "sm80"}),
    "sm_86": frozenset({"generic", "sm80"}),
    "sm_89": frozenset({"generic", "sm80"}),
    "sm_90": frozenset({"generic", "sm90"}),
    "sm_90a": frozenset({"generic", "sm90"}),
    "sm_100a": frozenset({"generic", "sm100"}),
    "sm_120": frozenset({"generic", "sm120"}),
}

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
    "partition_fragment_A": (
        "- thr_mma.partition_fragment_A(tensorA) -> accumulator-fragment "
        "layout  [member of ThrMMA]"
    ),
    "partition_fragment_B": (
        "- thr_mma.partition_fragment_B(tensorB) -> accumulator-fragment "
        "layout  [member of ThrMMA]"
    ),
    "make_fragment_A": (
        "- thr_mma.make_fragment_A(tensorA) -> register fragment  "
        "[member of ThrMMA]"
    ),
    "make_fragment_B": (
        "- thr_mma.make_fragment_B(tensorB) -> register fragment  "
        "[member of ThrMMA]"
    ),
    "make_fragment_C": (
        "- thr_mma.make_fragment_C(tensorC) -> accumulator fragment  "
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
    "SM90_64x128x16_F32F16F16_SS": (
        "fp16/bf16, m64n128k16; template args have no default - write "
        "SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{}"
    ),
    "SM90_TMA_LOAD": "bulk tensor load gmem->smem, needs mbarrier",
    "SM90_TMA_STORE": "bulk tensor store smem->gmem",
    "SM100_MMA_TF32_SS": "tcgen05 tf32, single-SM, shared-shared",
    "SM100_MMA_F16BF16_SS": "tcgen05 fp16/bf16, single-SM",
    "SM100_TMA_2SM_LOAD": "bulk tensor load for 2-SM pairs",
    "SM120_16x8x32_TN": "tf32, m16n8k32",
}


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


def _needs_major_hint(name: str) -> bool:
    """SM90 atoms without a _TN/_NT suffix have no default majors."""
    return (
        name.startswith("SM90_")
        and not name.endswith(("_TN", "_NT"))
        and name.endswith(("_SS", "_RS"))
    )


def _render_line(entry: dict) -> str:
    name = entry["name"]
    if name in _MEMBER_METHODS:
        return _MEMBER_METHODS[name]
    if entry.get("family") in ("mma_atom", "copy_atom"):
        note = _ATOM_NOTES.get(name) or f"struct {name}"
        if _needs_major_hint(name) and (
            "requires explicit GMMA::Major" not in note
            and "template args have no default" not in note
        ):
            note += "  requires explicit GMMA::Major template arguments"
        header = entry.get("header")
        return f"- {name}: {note}  [{header}]" if header else f"- {name}: {note}"
    return f"- {name}: {_clip_signature(entry['signature'])}"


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
            "sm_90 without the 'a' suffix cannot use the wgmma/TMA atoms; "
            "they require sm_90a."
        )
    return "\n".join(lines) + "\n"


def _selected(entry: dict, families: set[str]) -> bool:
    return entry.get("family") in families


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
    compatible = _COMPATIBLE_ARCHES.get(sm, frozenset({"generic"}))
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
    for entry in chosen:
        if len(lines) >= _MAX_LINES:
            break
        line = _render_line(entry)
        if used + len(line) + 1 > _MAX_CHARS:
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
    if atom_requested and not has_atom:
        hint = (
            f"No CuTe atom is available for {sm} in the installed CUTLASS; "
            "keep the PTX form for this target."
        )
        while len(lines) > header_count and (
            len(lines) >= _MAX_LINES
            or used + len(hint) + 1 > _MAX_CHARS
        ):
            used -= len(lines.pop()) + 1
            entry_lines -= 1
        lines.append(hint)
        hint_added = True
    if entry_lines == 0 and not hint_added:
        return ""
    return "\n".join(lines)


def first_atom(sm: str) -> str:
    """First usable atom name for the target, or empty when none is known."""
    compatible = _COMPATIBLE_ARCHES.get(sm, frozenset({"generic"}))
    for entry in cute_index.build_index(ALLOWLIST):
        if (
            entry.get("arch") in compatible
            and entry.get("family") in ("mma_atom", "copy_atom")
            and entry.get("name")
        ):
            return str(entry["name"])
    return ""


def available_atoms(sm: str) -> set[str]:
    """Atom names usable on the target according to the runtime index."""
    compatible = _COMPATIBLE_ARCHES.get(sm, frozenset({"generic"}))
    return {
        str(entry["name"])
        for entry in cute_index.build_index(ALLOWLIST)
        if entry.get("arch") in compatible
        and entry.get("family") in ("mma_atom", "copy_atom")
        and entry.get("name")
    }


_KB_ROOT = Path(__file__).resolve().parents[2] / "knowledge_base"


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
    """Every document with a CuTe mapping must have a technique mapping."""
    missing = sorted(
        _mapped_document_names(Path(root)) - set(TECHNIQUE_FAMILIES)
    )
    if missing:
        raise RuntimeError(
            "CuTe mapping documents without a technique mapping: "
            + ", ".join(missing)
        )


if _KB_ROOT.is_dir():
    validate_doc_coverage(_KB_ROOT)
