"""Per-architecture CuTe API cards rendered from the runtime host index."""
from __future__ import annotations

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
    "swizzle",
    "size",
    "shape",
    "stride",
    "layout",
    "get_slice",
    "get_thread_slice",
    "set_smem_size",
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
    "tma_swizzle_bank_conflicts": ("copy_atom", "swizzle"),
    "shared_memory_tiled_swizzle": ("core", "algorithm"),
    "memory_coalescing_optimization": ("core", "algorithm"),
    "register_blocking": ("core", "algorithm"),
}

_FAMILY_ORDER = ("mma_atom", "copy_atom", "algorithm", "core")
_MAX_LINES = 45
_MAX_CHARS = 6000


def _selected(entry: dict, families: set[str]) -> bool:
    family = entry.get("family")
    if family == "core":
        return "core" in families or (
            "swizzle" in families and entry.get("name") == "swizzle"
        )
    return family in families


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
    priority = {
        family: index for index, family in enumerate(_FAMILY_ORDER)
    }
    chosen.sort(
        key=lambda entry: priority.get(entry.get("family"), len(_FAMILY_ORDER))
    )
    lines: list[str] = []
    used = 0
    for entry in chosen:
        if len(lines) >= _MAX_LINES:
            break
        line = f"- {entry['name']}: {entry['signature']}"
        if used + len(line) + 1 > _MAX_CHARS:
            break
        lines.append(line)
        used += len(line) + 1
    atom_requested = bool(families & {"mma_atom", "copy_atom"})
    has_atom = any(
        entry.get("family") in ("mma_atom", "copy_atom")
        for entry in viable
    )
    if atom_requested and not has_atom:
        hint = (
            f"No CuTe atom is available for {sm} in the installed CUTLASS; "
            "keep the PTX form for this target."
        )
        while lines and (
            len(lines) >= _MAX_LINES
            or used + len(hint) + 1 > _MAX_CHARS
        ):
            used -= len(lines.pop()) + 1
        lines.append(hint)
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
