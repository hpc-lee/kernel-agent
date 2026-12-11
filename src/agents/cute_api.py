"""Per-architecture CuTe API cards for the generation prompt."""
from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

DEFAULT_CARDS_PATH = (
    Path(__file__).resolve().parents[2]
    / "knowledge_base"
    / "cute"
    / "api_cards.json"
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
_TECHNIQUE_FAMILIES = {
    "wgmma_async": ("mma_atom", "partition", "algorithm"),
    "tensor_core_utilization": ("mma_atom", "partition", "algorithm"),
    "ampere_3xtf32_gemm": ("mma_atom", "partition", "algorithm"),
    "cp_async_pipelining": ("copy_atom", "algorithm", "partition"),
    "double_buffering": ("copy_atom", "algorithm", "partition"),
    "tma_swizzle_bank_conflicts": ("copy_atom", "swizzle"),
    "shared_memory_tiled_swizzle": ("core", "algorithm"),
    "memory_coalescing_optimization": ("core", "algorithm"),
    "register_blocking": ("core", "algorithm"),
}

_FAMILY_ORDER = ("mma_atom", "copy_atom", "partition", "algorithm", "core")
_MAX_LINES = 45
_MAX_CHARS = 6000


def load_cards(path) -> dict:
    """Read the card index; an absent or malformed file yields {}."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(f"CuTe API cards unavailable ({path}): {exc}")
        return {}
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        logger.warning(f"CuTe API cards malformed ({path})")
        return {}
    return raw


def _selected(entry: dict, families: set[str]) -> bool:
    family = entry.get("family")
    if family == "core":
        return "core" in families or (
            "swizzle" in families and entry.get("name") == "swizzle"
        )
    return family in families


def card_for(sm: str, techniques: list[str]) -> str:
    """Render the compatible, technique-relevant declarations for one step.

    Ordering puts atoms first, then partition and algorithm entries, and the
    generic core declarations last.  The result is capped at 45 lines /
    6000 characters; an absent card file makes the prompt section disappear.
    """
    families: set[str] = set()
    for technique in techniques or []:
        families.update(_TECHNIQUE_FAMILIES.get(technique, ()))
    if not families:
        return ""
    # The skeleton constructors are needed by every CuTe technique: without
    # make_tiled_mma/make_tensor the atom and partition entries are unusable.
    families.update({"core", "partition"})
    cards = load_cards(DEFAULT_CARDS_PATH)
    compatible = _COMPATIBLE_ARCHES.get(sm, frozenset({"generic"}))
    chosen = [
        entry
        for entry in cards.get("entries", [])
        if isinstance(entry, dict)
        and entry.get("arch") in compatible
        and _selected(entry, families)
        and entry.get("name")
        and entry.get("signature")
    ]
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
    return "\n".join(lines)


def first_atom(sm: str) -> str:
    """First usable atom name for the target, or empty when none is known."""
    cards = load_cards(DEFAULT_CARDS_PATH)
    compatible = _COMPATIBLE_ARCHES.get(sm, frozenset({"generic"}))
    for entry in cards.get("entries", []):
        if not isinstance(entry, dict):
            continue
        if (
            entry.get("arch") in compatible
            and entry.get("family") in ("mma_atom", "copy_atom")
            and entry.get("name")
        ):
            return str(entry["name"])
    return ""
