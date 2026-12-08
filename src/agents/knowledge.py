"""Read-only knowledge base: load, validate, slice, and match.

The JSON and markdown under ``knowledge_base/`` are the only source of
truth. Everything is loaded once at startup; there is no compiled artifact
and no separate build step. Format or count errors raise ``KnowledgeError``
instead of silently dropping data.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from .errors import FailureKind

__all__ = [
    "KnowledgeError",
    "Route",
    "TechniqueRef",
    "Bottleneck",
    "StrategyDoc",
    "CombinationDoc",
    "BindRule",
    "KnowledgeBase",
    "arch_compatible",
    "STRATEGY_SECTIONS",
    "COMBINATION_SECTIONS",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "knowledge_base"

STRATEGY_SECTIONS = (
    "Overview",
    "Principle",
    "Applicable Scenarios",
    "Implementation Notes",
    "Code Example",
    "Caveats",
    "Runtime Pitfalls",
    "References",
)
# The company combination sample has five sections; all 30 checked-in
# combination documents follow it.
COMBINATION_SECTIONS = (
    "Overview",
    "Principle",
    "Applicable Scenarios",
    "Code Example",
    "References",
)
GENERATION_SECTIONS = (
    "Principle",
    "Implementation Notes",
    "Code Example",
    "Caveats",
    "Runtime Pitfalls",
)
# Operator-family recipes, injected whole into the technique prompt.
PLAYBOOK_SECTIONS = (
    "Overview",
    "Priority Techniques",
    "Discriminating Signals",
    "Common Failure Modes",
)
PLAYBOOK_FAMILIES = ("scan", "conv", "norm", "pooling", "elementwise")
# Longest block taken from a playbook; the whole file is ~30-40 lines.
PLAYBOOK_MAX_LINES = 40
PLAYBOOK_MAX_CHARS = 3200
# Code examples are few-shot help for APIs an LLM is likely to hallucinate.
# Common patterns (vectorization, tiling, unrolling, occupancy) are left out.
_COMPLEX_CODE_TOKENS = (
    "cp.async",
    "cp_async",
    "mbarrier",
    "cuda::pipeline",
    "cuda::memcpy_async",
    "cuda::barrier",
    "wgmma",
    "tcgen05",
    "tmem",
    "tma_",
    "tma.",
    "tma::",
    "tma load",
    "tma store",
    "tma descriptor",
    "cp.async.bulk.tensor",
    "tensormap",
    "cutensormapencode",
    "cluster",
    "setmaxnreg",
    "mma.sync",
    "wmma",
    "tf32",
    "inline ptx",
    "asm(",
    "asm volatile",
    "cudagraph",
)
_VENDOR_CODE_TOKENS = (
    "cutlass",
    "cute::",
    "cute/",
    "cublas",
    "cudnn",
    "cusparse",
    "cufft",
    "thrust",
    "cub::",
)
# Do-not-inject examples: tcgen05_blackwell's is a conceptual skeleton that
# would invite copying a non-working skeleton; dynamic_parallelism's has no
# low-level API signature. Keep both in the document for humans only.
_HIDE_CODE_EXAMPLES = {"tcgen05_blackwell", "dynamic_parallelism"}


class KnowledgeError(ValueError):
    """A knowledge-base file is missing, malformed, or has the wrong count."""


class Route(str, Enum):
    KERNEL = "kernel"
    LAUNCHER = "launcher"


@dataclass(frozen=True)
class TechniqueRef:
    name: str
    description: str


@dataclass(frozen=True)
class Bottleneck:
    name: str
    definition: str
    profiler_signals: str
    route: Route
    diagnosis_method: str
    techniques: tuple[TechniqueRef, ...]
    combinations: tuple[str, ...] = ()


@dataclass(frozen=True)
class StrategyDoc:
    name: str
    sections: dict[str, str]
    generation_excerpt: str
    target_arch: str = ""
    include_code_example: bool = True


@dataclass(frozen=True)
class CombinationDoc:
    name: str
    sections: dict[str, str]
    members: tuple[str, ...]
    generation_excerpt: str
    target_arch: str = ""
    include_code_example: bool = True


@dataclass(frozen=True)
class PlaybookDoc:
    family: str
    techniques: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class BindRule:
    rule: str
    threshold: str
    verdict: str
    recall: str


def _parse_sections(text: str) -> dict[str, str]:
    """Split a markdown document into ``##`` sections, preserving order."""
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", text, re.M))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[match.group(1).strip()] = text[start:end].strip()
    return sections


def _validate_cheat_ids(
    by_strategy: dict[str, list[str]], constraints: dict
) -> None:
    unknown = sorted(
        {
            constraint
            for ids in by_strategy.values()
            for constraint in ids
            if constraint not in constraints
        }
    )
    if unknown:
        raise KnowledgeError(
            f"cheat mappings reference unknown constraints: {unknown}"
        )


def _cheat_ids(value) -> list[str]:
    """Normalize ``"C2, C4, C9"`` or ``["C2", "C4"]`` to a list of ids."""
    parts = value.split(",") if isinstance(value, str) else value
    return [str(part).strip() for part in parts if str(part).strip()]


def _target_arch(overview: str) -> str:
    """The Overview's ``Target architecture:`` line, or ""."""
    match = re.search(r"Target architecture:\s*(.+)", overview or "", re.I)
    return match.group(1).strip() if match else ""


def _require_target_arch(source: str, sections: dict[str, str]) -> str:
    """Every document must state its target; blank arch silently disables
    the architecture filter, which would offer sm_90-only strategies to an
    sm_86 card.

    The value must start with ``all`` or name at least one ``sm_<NN>``
    target.  Templates such as ``<arch or "all">`` parse to no SM token and
    would silently disable filtering, so they are load errors.  An ``a``
    variant is architecture-exact and cannot carry a floor ``+``.
    """
    target_arch = _target_arch(sections.get("Overview", ""))
    value = re.sub(r"^[\s`*\-]+", "", target_arch or "")
    value = re.sub(r"[\s`*]+$", "", value)
    if not value:
        raise KnowledgeError(
            f"{source}: Overview is missing a 'Target architecture:' line"
        )
    lower = value.lower()
    if re.search(r"sm_\d+a\s*\+", lower):
        raise KnowledgeError(
            f"{source}: an 'a' variant is architecture-exact; write "
            f"'sm_90a' or 'sm_90+', not {value!r}"
        )
    # Angle-bracket placeholders such as ``<arch or "all">`` must not pass;
    # comparison operators in the prose ("asyncEngineCount >= 1") are fine.
    if "<" in value:
        raise KnowledgeError(
            f"{source}: Target architecture must start with 'all' or name "
            f"an sm_<NN> target, got {value!r}"
        )
    if lower.startswith("all"):
        return value
    if not re.search(r"sm_\d+", lower):
        raise KnowledgeError(
            f"{source}: Target architecture must start with 'all' or name "
            f"an sm_<NN> target, got {value!r}"
        )
    return value


def _parse_sm(value: str) -> tuple[Optional[int], bool]:
    """``sm_90a`` -> (90, True); None when there is no sm token."""
    match = re.search(r"sm_(\d+)([a-z]?)", (value or "").lower())
    if not match:
        return None, False
    return int(match.group(1)), match.group(2) == "a"


def _parse_sm_tokens(value: str) -> list[tuple[int, bool]]:
    """All ``sm_<number>[a]`` tokens in a Target architecture line.

    A line may list several families (for example
    ``sm_90a, sm_100a, sm_101a, sm_103a, sm_120a``); taking only the first
    token would hide the later entries.  Duplicates are removed while order
    is preserved.
    """
    tokens: list[tuple[int, bool]] = []
    for number, suffix in re.findall(
        r"sm_(\d+)([a-z]?)", (value or "").lower()
    ):
        token = (int(number), suffix == "a")
        if token not in tokens:
            tokens.append(token)
    return tokens


def _arch_family(number: int) -> str:
    if number < 90:
        return "pre_hopper"
    if number == 90:
        return "hopper"
    if number in (100, 101, 103):
        return "blackwell_dc"
    if number == 120:
        return "blackwell_consumer"
    return "other"


def _arch_token_compatible(
    doc_number: int,
    doc_a: bool,
    target_number: int,
    target_a: bool,
) -> bool:
    """Whether one documented SM token is usable on one target SM."""
    if doc_number > target_number:
        return False
    doc_family = _arch_family(doc_number)
    target_family = _arch_family(target_number)
    if doc_family == "pre_hopper":
        # Generic sm_80/sm_86/sm_89 features remain available on newer SMs.
        return True
    if doc_family == "hopper":
        if doc_a:
            # wgmma features are sm_90a-specific and do not follow the floor.
            return target_family == "hopper" and target_a
        # sm_90+ generic features (TMA, clusters, mbarrier) exist on newer SMs.
        return target_family in ("hopper", "blackwell_dc", "blackwell_consumer")
    if doc_family == "blackwell_dc":
        return target_family == "blackwell_dc" and (not doc_a or target_a)
    if doc_family == "blackwell_consumer":
        return target_family == "blackwell_consumer" and (not doc_a or target_a)
    return True


def arch_compatible(target_arch: str, gpu_sm: str) -> bool:
    """Whether a Target architecture line can run on ``gpu_sm``.

    Numeric ``sm_NN`` is not a total order.  ``sm_120`` is consumer
    Blackwell, not a superset of ``sm_100a``; ``sm_90a`` features (wgmma)
    do not follow the numeric floor to later architectures.  A line may list
    several compatible tokens (``sm_90a, sm_100a, sm_103a, sm_120a``); the
    document is usable when any token matches.  An empty ``gpu_sm`` disables
    the filter.
    """
    targets = _parse_sm_tokens(gpu_sm)
    if not targets:
        return True
    line = (target_arch or "").strip().lower()
    if not line or line.startswith("all"):
        return True
    docs = _parse_sm_tokens(line)
    if not docs:
        return True
    return any(
        _arch_token_compatible(doc_number, doc_a, target_number, target_a)
        for doc_number, doc_a in docs
        for target_number, target_a in targets
    )


def _generation_excerpt(
    sections: dict[str, str], include_code_example: bool = True
) -> str:
    """Generation sections, ending before ``References``.

    References are provenance for humans; they are not implementation
    guidance and are kept out of the model prompt. Code Example is included
    only when the document uses an API that benefits from a few-shot example.
    """
    parts = []
    for name in GENERATION_SECTIONS:
        if name == "Code Example" and not include_code_example:
            continue
        body = (sections.get(name) or "").strip()
        if body:
            parts.append(f"## {name}\n{body}")
    if not parts:
        raise KnowledgeError("document has no generation section")
    return "\n\n".join(parts)


def _validate_code_example(source: str, sections: dict[str, str]) -> None:
    """Require the closed-cuda-block / upstream-reference convention.

    Enforcing it at load time stops a half-migrated document from leaking an
    unverifiable or unterminated example into the generation prompt.
    """
    raw = sections.get("Code Example") or ""
    if raw.startswith("Upstream reference:"):
        return
    if raw.startswith("```cuda") and "\n```" in raw:
        return
    raise KnowledgeError(
        f"{source}: Code Example must be a closed ```cuda block or start "
        "with 'Upstream reference:'"
    )


def _needs_code_example(
    name: str, sections: dict[str, str], target_arch: str
) -> bool:
    """Whether a Code Example is worth injecting for this document.

    Documents whose Code Example is an upstream reference are documentation
    only and are never injected. Otherwise, code that uses an explicit
    low-level API gets the example; common patterns do not. Vendor calls are
    excluded (the generation prompt bans those libraries), but vendor names
    in comments do not disqualify an otherwise native-CUDA example.
    """
    if name in _HIDE_CODE_EXAMPLES:
        return False
    raw = sections.get("Code Example") or ""
    # sm_90+ techniques point at an upstream open-source implementation
    # instead of carrying an unverified local copy. Keep that pointer in the
    # document for humans, but never inject it into the generation prompt.
    if "upstream reference" in raw.lower():
        return False
    code = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code).lower()
    if any(token in code for token in _VENDOR_CODE_TOKENS):
        return False
    number, _ = _parse_sm(target_arch)
    if number is not None and number >= 90:
        return True
    return any(token in code for token in _COMPLEX_CODE_TOKENS)


class KnowledgeBase:
    """Strict, in-memory view of the checked-in knowledge base."""

    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.bottlenecks: dict[str, Bottleneck] = {}
        self._strategy_docs: dict[str, StrategyDoc] = {}
        self._combinations: dict[str, CombinationDoc] = {}
        self._combination_lookup: dict[str, str] = {}
        self._bind_rules: list[BindRule] = []
        self._constraints: dict[str, dict] = {}
        self._cheat_by_strategy: dict[str, list[str]] = {}
        self._pitfalls: list[dict] = []
        self._playbooks: dict[str, PlaybookDoc] = {}
        self._stats: dict[str, int] = {}
        self._load()

    @classmethod
    def load(cls, root: Path = DEFAULT_ROOT) -> "KnowledgeBase":
        return cls(root)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load(self):
        if not self.root.exists():
            raise KnowledgeError(f"knowledge_base directory not found: {self.root}")
        self._load_bind_rules()
        self._load_bottlenecks()
        self._load_strategy_docs()
        self._load_combinations()
        self._load_cheating()
        self._load_pitfalls()
        self._load_playbooks()
        self._validate_counts()

    def _load_bottlenecks(self):
        path = self.root / "optimization_database.json"
        if not path.exists():
            raise KnowledgeError(f"optimization database not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        data = raw.get("bottlenecks", raw) if isinstance(raw, dict) else raw
        if not isinstance(data, dict) or not data:
            raise KnowledgeError(f"optimization database is empty: {path}")

        for name, entry in data.items():
            if not isinstance(entry, dict):
                raise KnowledgeError(f"bottleneck entry is not an object: {name}")
            route_value = entry.get("route", "kernel")
            try:
                route = Route(route_value)
            except ValueError as exc:
                raise KnowledgeError(
                    f"bottleneck {name}: invalid route {route_value!r}"
                ) from exc
            techniques = []
            for opt in entry.get("optimizations", []):
                technique = (opt.get("technique") or "").strip()
                if not technique:
                    raise KnowledgeError(
                        f"bottleneck {name}: optimization without a technique name"
                    )
                techniques.append(
                    TechniqueRef(technique, opt.get("description", ""))
                )
            if not techniques:
                raise KnowledgeError(f"bottleneck {name}: no optimizations")
            self.bottlenecks[name] = Bottleneck(
                name=name,
                definition=entry.get("bottleneck_definition", ""),
                profiler_signals=entry.get("profiler_signals", ""),
                route=route,
                diagnosis_method=entry.get("diagnosis_method", "ncu"),
                techniques=tuple(techniques),
                combinations=tuple(entry.get("combinations", [])),
            )

    def _load_strategy_docs(self):
        directory = self.root / "strategies"
        if not directory.exists():
            raise KnowledgeError(f"strategies directory not found: {directory}")
        docs: dict[str, StrategyDoc] = {}
        for path in sorted(directory.glob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            text = path.read_text(encoding="utf-8")
            sections = _parse_sections(text)
            if tuple(sections) != STRATEGY_SECTIONS:
                raise KnowledgeError(
                    f"{path.name}: expected sections {STRATEGY_SECTIONS}, "
                    f"got {tuple(sections)}"
                )
            _validate_code_example(path.name, sections)
            target_arch = _require_target_arch(path.name, sections)
            name = path.stem
            include_code = _needs_code_example(name, sections, target_arch)
            generation = _generation_excerpt(sections, include_code)
            docs[name] = StrategyDoc(
                name=name,
                sections=sections,
                generation_excerpt=generation,
                target_arch=target_arch,
                include_code_example=include_code,
            )
        self._strategy_docs = docs

    def _load_combinations(self):
        directory = self.root / "combinations"
        if not directory.exists():
            raise KnowledgeError(f"combinations directory not found: {directory}")
        combinations: dict[str, CombinationDoc] = {}
        for path in sorted(directory.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            sections = _parse_sections(text)
            if tuple(sections) != COMBINATION_SECTIONS:
                raise KnowledgeError(
                    f"{path.name}: expected sections {COMBINATION_SECTIONS}, "
                    f"got {tuple(sections)}"
                )
            _validate_code_example(path.name, sections)
            target_arch = _require_target_arch(path.name, sections)
            match = re.search(
                r"Members \(in application order\):\s*(.+)", text, re.I
            )
            if not match:
                raise KnowledgeError(f"{path.name}: missing members line")
            members = tuple(
                item.strip() for item in match.group(1).split("->") if item.strip()
            )
            if not members:
                raise KnowledgeError(f"{path.name}: empty members list")
            name = path.stem
            include_code = _needs_code_example(name, sections, target_arch)
            generation = _generation_excerpt(sections, include_code)
            combinations[name] = CombinationDoc(
                name=name,
                sections=sections,
                members=members,
                generation_excerpt=generation,
                target_arch=target_arch,
                include_code_example=include_code,
            )
        self._combinations = combinations
        self._combination_lookup = {
            name.lower(): name for name in combinations
        }

    def _load_bind_rules(self):
        path = self.root / "bind_rules.json"
        if not path.exists():
            raise KnowledgeError(f"BIND rules not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        for entry in raw.get("rules", []):
            fields = {
                key: str(entry.get(key, "")).strip()
                for key in ("rule", "threshold", "verdict", "recall")
            }
            if not all(fields.values()):
                raise KnowledgeError(f"incomplete BIND rule: {entry}")
            self._bind_rules.append(BindRule(**fields))
        if not any(
            rule.rule.lower() == "dram saturation"
            for rule in self._bind_rules
        ):
            raise KnowledgeError("DRAM saturation BIND rule not found")

    def _load_cheating(self):
        path = self.root / "cheating_by_strategy.json"
        if not path.exists():
            raise KnowledgeError(f"cheating data not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._constraints = raw.get("constraints", {})
        self._cheat_by_strategy = {
            str(k).strip().lower(): _cheat_ids(v)
            for k, v in raw.get("by_strategy", {}).items()
        }
        if len(self._constraints) != 10:
            raise KnowledgeError(
                f"expected 10 anti-cheat constraints, got {len(self._constraints)}"
            )
        if len(self._cheat_by_strategy) != 19:
            raise KnowledgeError(
                f"expected 19 strategy cheat mappings, got "
                f"{len(self._cheat_by_strategy)}"
            )
        _validate_cheat_ids(self._cheat_by_strategy, self._constraints)

    def _load_pitfalls(self):
        path = self.root / "code_pitfalls.json"
        if not path.exists():
            raise KnowledgeError(f"pitfall data not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._pitfalls = raw.get("pitfalls", [])
        if len(self._pitfalls) != 12:
            raise KnowledgeError(
                f"expected 12 pitfalls, got {len(self._pitfalls)}"
            )
        valid_kinds = {kind.value for kind in FailureKind}
        for pitfall in self._pitfalls:
            patterns = pitfall.get("regex", [])
            if not pitfall.get("exact") and not patterns:
                raise KnowledgeError(
                    f"pitfall {pitfall.get('id')} has no exact or regex pattern"
                )
            kinds = pitfall.get("kinds")
            if not isinstance(kinds, list) or not kinds:
                raise KnowledgeError(
                    f"pitfall {pitfall.get('id')} has no applicable kinds"
                )
            invalid = set(kinds) - valid_kinds
            if invalid:
                raise KnowledgeError(
                    f"pitfall {pitfall.get('id')} has invalid kinds "
                    f"{sorted(invalid)}"
                )
            for pattern in patterns:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise KnowledgeError(
                        f"pitfall {pitfall.get('id')} has invalid regex "
                        f"{pattern!r}: {exc}"
                    ) from exc

    def _load_playbooks(self):
        directory = self.root / "playbooks"
        if not directory.exists():
            raise KnowledgeError(f"playbooks directory not found: {directory}")
        technique_names = {
            technique.name
            for bottleneck in self.bottlenecks.values()
            for technique in bottleneck.techniques
        }
        playbooks: dict[str, PlaybookDoc] = {}
        for path in sorted(directory.glob("*.md")):
            family = path.stem
            if family not in PLAYBOOK_FAMILIES:
                raise KnowledgeError(
                    f"playbook {path.name}: unknown family {family!r}; "
                    f"expected one of {PLAYBOOK_FAMILIES}"
                )
            text = path.read_text(encoding="utf-8")
            sections = _parse_sections(text)
            if tuple(sections) != PLAYBOOK_SECTIONS:
                raise KnowledgeError(
                    f"{path.name}: expected sections {PLAYBOOK_SECTIONS}, "
                    f"got {tuple(sections)}"
                )
            match = re.search(
                r"Techniques:\s*(.+)", sections.get("Overview", "")
            )
            if not match:
                raise KnowledgeError(
                    f"{path.name}: Overview is missing a Techniques: line"
                )
            techniques = tuple(
                item.strip().strip("`")
                for item in match.group(1).split(",")
                if item.strip()
            )
            if not 3 <= len(techniques) <= 5:
                raise KnowledgeError(
                    f"{path.name}: expected 3-5 priority techniques, "
                    f"got {len(techniques)}"
                )
            unknown = [name for name in techniques if name not in technique_names]
            if unknown:
                raise KnowledgeError(
                    f"{path.name}: unknown techniques {unknown}"
                )
            body = [
                line
                for line in text.splitlines()
                if not line.startswith("# ")
            ]
            body_text = "\n".join(body).strip()
            if len(body_text.splitlines()) > PLAYBOOK_MAX_LINES:
                raise KnowledgeError(
                    f"{path.name}: playbook exceeds {PLAYBOOK_MAX_LINES} lines"
                )
            if len(body_text) > PLAYBOOK_MAX_CHARS:
                raise KnowledgeError(
                    f"{path.name}: playbook exceeds {PLAYBOOK_MAX_CHARS} chars"
                )
            playbooks[family] = PlaybookDoc(
                family=family, techniques=techniques, text=body_text
            )
        missing = [f for f in PLAYBOOK_FAMILIES if f not in playbooks]
        if missing:
            raise KnowledgeError(f"missing playbooks: {missing}")
        self._playbooks = playbooks

    def _validate_counts(self):
        technique_names = {
            technique.name
            for bottleneck in self.bottlenecks.values()
            for technique in bottleneck.techniques
        }
        doc_names = set(self._strategy_docs)
        if doc_names != technique_names:
            missing = sorted(technique_names - doc_names)
            extra = sorted(doc_names - technique_names)
            raise KnowledgeError(
                "strategy docs do not match the techniques in the database: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )

        routes_by_technique: dict[str, set[Route]] = {}
        for bottleneck in self.bottlenecks.values():
            for technique in bottleneck.techniques:
                routes_by_technique.setdefault(technique.name, set()).add(
                    bottleneck.route
                )

        for combination in self._combinations.values():
            unknown = [m for m in combination.members if m not in technique_names]
            if unknown:
                raise KnowledgeError(
                    f"combination {combination.name}: unknown members {unknown}"
                )
            if len(set(combination.members)) != len(combination.members):
                raise KnowledgeError(
                    f"combination {combination.name}: duplicate members "
                    f"{combination.members}"
                )

        mounted = set()
        for bottleneck in self.bottlenecks.values():
            unknown = [
                c for c in bottleneck.combinations if c not in self._combinations
            ]
            if unknown:
                raise KnowledgeError(
                    f"bottleneck {bottleneck.name}: unknown combinations {unknown}"
                )
            mounted.update(bottleneck.combinations)
        unmounted = sorted(set(self._combinations) - mounted)
        if unmounted:
            raise KnowledgeError(
                f"combinations not mounted under any bottleneck: {unmounted}"
            )

        # A combination is offered inside one route's menu; every member must
        # therefore also be reachable as a single technique from that route.
        # This catches launcher-only techniques leaking into kernel recipes
        # (the old gemm_softmax_fusion / kernel_fusion case).
        for combination in self._combinations.values():
            mount_routes = {
                bottleneck.route
                for bottleneck in self.bottlenecks.values()
                if combination.name in bottleneck.combinations
            }
            for route in mount_routes:
                for member in combination.members:
                    if route not in routes_by_technique.get(member, set()):
                        raise KnowledgeError(
                            f"combination {combination.name}: member {member} "
                            f"is not reachable from the {route.value} route"
                        )

        self._stats = {
            "bottlenecks": len(self.bottlenecks),
            "optimizations": sum(
                len(b.techniques) for b in self.bottlenecks.values()
            ),
            "unique_techniques": len(technique_names),
            "combination_refs": sum(
                len(b.combinations) for b in self.bottlenecks.values()
            ),
            "strategy_docs": len(self._strategy_docs),
            "combination_docs": len(self._combinations),
            "bind_rules": len(self._bind_rules),
            "constraints": len(self._constraints),
            "cheat_mappings": len(self._cheat_by_strategy),
            "pitfalls": len(self._pitfalls),
            "playbooks": len(self._playbooks),
        }
        expected = {
            "bottlenecks": 24,
            "optimizations": 155,
            "unique_techniques": 99,
            "combination_refs": 45,
            "strategy_docs": 99,
            "combination_docs": 35,
            "bind_rules": 1,
            "constraints": 10,
            "cheat_mappings": 19,
            "pitfalls": 12,
            "playbooks": 5,
        }
        mismatches = [
            f"{key}: expected {want}, got {self._stats[key]}"
            for key, want in expected.items()
            if self._stats[key] != want
        ]
        if mismatches:
            raise KnowledgeError(
                "knowledge-base count mismatch:\n" + "\n".join(mismatches)
            )

    # ------------------------------------------------------------------
    # Read-only API
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    def bottleneck(self, name: str) -> Bottleneck:
        try:
            return self.bottlenecks[name]
        except KeyError as exc:
            raise KnowledgeError(f"unknown bottleneck: {name}") from exc

    def bottlenecks_for_route(self, route: Route | str) -> list[Bottleneck]:
        wanted = Route(route)
        return [
            b for b in self.bottlenecks.values() if b.route == wanted
        ]

    def techniques_for(
        self, bottleneck: str, gpu_sm: str = ""
    ) -> list[TechniqueRef]:
        """Techniques mounted under a bottleneck, usable on ``gpu_sm``.

        An empty ``gpu_sm`` disables the architecture filter.
        """
        techniques = []
        for technique in self.bottleneck(bottleneck).techniques:
            doc = self._strategy_docs.get(technique.name)
            if doc is not None and not arch_compatible(doc.target_arch, gpu_sm):
                continue
            techniques.append(technique)
        return techniques

    def strategy_doc(self, name: str) -> Optional[StrategyDoc]:
        return self._strategy_docs.get(name)

    def combination_doc(self, name: str) -> Optional[CombinationDoc]:
        return self._combinations.get(name)

    def playbook(self, family: str) -> Optional[PlaybookDoc]:
        return self._playbooks.get((family or "").strip().lower())

    @staticmethod
    def family_for(operator_name: str) -> str:
        """Map an operator directory name to a playbook family, or "".

        Only the five families with a playbook are returned; GEMM and other
        families intentionally fall through to the strategy menu alone.
        """
        name = (operator_name or "").lower()
        if "conv" in name:
            return "conv"
        if "pool" in name:
            return "pooling"
        if any(token in name for token in ("cumsum", "cumprod", "scan")):
            return "scan"
        if any(token in name for token in ("matmul", "matrix", "gemm")):
            return ""
        if any(
            token in name
            for token in (
                "norm",
                "softmax",
                "loss",
                "batch",
                "layer",
                "sum_reduction",
                "mean_reduction",
                "max_reduction",
                "min_reduction",
                "argmax",
                "argmin",
            )
        ):
            return "norm"
        if any(
            token in name
            for token in (
                "sigmoid",
                "relu",
                "gelu",
                "tanh",
                "elu",
                "selu",
                "elementwise",
                "activation",
            )
        ):
            return "elementwise"
        return ""

    def all_combinations(self) -> list[CombinationDoc]:
        return list(self._combinations.values())

    def combinations_for(
        self, bottleneck: str, gpu_sm: str = ""
    ) -> list[CombinationDoc]:
        """Recipes explicitly mounted under a bottleneck, usable on ``gpu_sm``.

        Mounts live in ``optimization_database.json`` (``combinations``): a
        recipe is listed under the bottleneck its own Overview names, not under
        every bottleneck that happens to share one member technique.
        """
        combinations = []
        for name in self.bottleneck(bottleneck).combinations:
            combination = self._combinations[name]
            if not arch_compatible(combination.target_arch, gpu_sm):
                continue
            if any(
                member in self._strategy_docs
                and not arch_compatible(
                    self._strategy_docs[member].target_arch, gpu_sm
                )
                for member in combination.members
            ):
                continue
            combinations.append(combination)
        return combinations

    def bind_rules(self) -> list[BindRule]:
        return list(self._bind_rules)

    # ------------------------------------------------------------------
    # Matchers
    # ------------------------------------------------------------------
    def match_cheating(self, name: str) -> str:
        """Return only the matched C constraints, never the full C1-C10 list."""
        requested = (name or "").strip()
        if not requested:
            return ""
        key = requested.lower()
        combo_name = self._combination_lookup.get(key)
        ids = self._cheat_by_strategy.get(key)
        inherited = False
        members: tuple[str, ...] = ()
        canonical = requested

        if not ids:
            if combo_name is None:
                return ""
            combo = self._combinations[combo_name]
            canonical = combo.name
            members = combo.members
            inherited = True
            collected: list[str] = []
            for member in members:
                for cid in self._cheat_by_strategy.get(member.lower(), []):
                    if cid not in collected:
                        collected.append(cid)
            ids = sorted(collected, key=lambda cid: int(cid[1:]))
            if not ids:
                return ""
        elif combo_name is not None:
            canonical = self._combinations[combo_name].name

        if inherited:
            header = (
                f"ANTI-CHEAT — COMBINATION `{canonical}`:\n"
                "This combination has no separate audit record. The "
                "constraints below are inherited from its member strategies "
                f"({', '.join(members)}); they were not separately audited as "
                "a combination. The label is camouflage, not causation — do "
                "NOT copy these shortcuts."
            )
        elif combo_name is not None:
            header = (
                f"ANTI-CHEAT — COMBINATION `{canonical}` (company audit "
                f"history):\nConfirmed shortcuts under this label used "
                f"{', '.join(ids)}. The label is camouflage, not causation; "
                "the combination itself stays available, but do NOT copy these "
                "shortcuts."
            )
        else:
            header = (
                f"ANTI-CHEAT — STRATEGY `{canonical}` (company audit history):\n"
                f"Confirmed shortcuts under this label used "
                f"{', '.join(ids)}. The label is camouflage, not causation; "
                "the strategy itself stays available, but do NOT copy these "
                "shortcuts."
            )

        entries = []
        for cid in ids:
            constraint = self._constraints.get(cid)
            if not constraint:
                raise KnowledgeError(f"cheat mapping references unknown {cid}")
            entries.append(
                f"{cid}. {constraint['title']}\n{constraint['text']}"
            )
        return header + "\n\n" + "\n\n".join(entries)

    def match_pitfall(
        self,
        error_text: str,
        kind: FailureKind | None = None,
    ) -> str:
        """Return up to the two best pitfalls matching the error text.

        Text matching is primary. When ``kind`` is given, pitfalls tagged for
        that failure kind are preferred; if none match, the result falls back
        to all text matches so a missing tag cannot hide a real match.
        """
        text = error_text or ""
        if not text.strip():
            return ""
        scored = []
        for pitfall in self._pitfalls:
            exact_hits = sum(
                1
                for exact in pitfall.get("exact", [])
                if exact.lower() in text.lower()
            )
            regex_hits = sum(
                1
                for pattern in pitfall.get("regex", [])
                if re.search(pattern, text, re.I)
            )
            if not (exact_hits or regex_hits):
                continue
            kind_match = (
                kind is not None
                and kind.value in pitfall.get("kinds", [])
            )
            scored.append(
                (
                    exact_hits,
                    regex_hits,
                    kind_match,
                    pitfall.get("priority", 5),
                    -int(pitfall["id"]),
                    pitfall,
                )
            )
        if not scored:
            return ""
        compatible = [item for item in scored if item[2]]
        pool = compatible or scored
        pool.sort(key=lambda item: item[:5], reverse=True)
        lines: list[str] = []
        for _, _, _, _, _, pitfall in pool[:2]:
            applies = ", ".join(pitfall.get("kinds", []))
            lines.append(
                f"Pitfall {pitfall['id']} - {pitfall['title']}\n"
                f"  Applies to: {applies}\n"
                f"  Observed error: {pitfall.get('error_text', '')}\n"
                f"  Wrong: {pitfall.get('wrong', '')}\n"
                f"  Correct: {pitfall.get('correct', '')}"
            )
        return "\n".join(lines)
