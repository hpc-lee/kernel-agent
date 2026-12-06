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
    "RiskProfile",
    "SynergyRow",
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
GENERATION_STARTS = {
    "principle",
    "implementation notes",
    "code example",
    "skeleton code",
    "how they fit together",
}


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
class RiskProfile:
    n: str
    numerics: str
    compile: str
    cuda: str
    adjx: str


@dataclass(frozen=True)
class SynergyRow:
    bottleneck: str
    technique: str
    n: str
    commit: str
    raw: str
    adjx: str
    log_share: str
    ev: str
    adjx_value: float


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


@dataclass(frozen=True)
class CombinationDoc:
    name: str
    sections: dict[str, str]
    members: tuple[str, ...]
    generation_excerpt: str
    risk: Optional[RiskProfile]
    target_arch: str = ""


@dataclass(frozen=True)
class BindRule:
    rule: str
    threshold: str
    verdict: str
    recall: str


def _table_rows(text: str) -> list[list[str]]:
    """Return the cells of every markdown table row in *text*."""
    rows = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [
            c.replace("**", "").strip()
            for c in line.strip().strip("|").split("|")
        ]
        if not cells or all(set(c) <= set("-: ") for c in cells):
            continue
        rows.append(cells)
    return rows


def _parse_sections(text: str) -> dict[str, str]:
    """Split a markdown document into ``##`` sections, preserving order."""
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", text, re.M))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[match.group(1).strip()] = text[start:end].strip()
    return sections


def _cheat_ids(value) -> list[str]:
    """Normalize ``"C2, C4, C9"`` or ``["C2", "C4"]`` to a list of ids."""
    parts = value.split(",") if isinstance(value, str) else value
    return [str(part).strip() for part in parts if str(part).strip()]


def _target_arch(overview: str) -> str:
    """The Overview's ``Target architecture:`` line, or ""."""
    match = re.search(r"Target architecture:\s*(.+)", overview or "", re.I)
    return match.group(1).strip() if match else ""


def _parse_sm(value: str) -> tuple[Optional[int], bool]:
    """``sm_90a`` -> (90, True); None when there is no sm token."""
    match = re.search(r"sm_(\d+)([a-z]?)", (value or "").lower())
    if not match:
        return None, False
    return int(match.group(1)), match.group(2) == "a"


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


def arch_compatible(target_arch: str, gpu_sm: str) -> bool:
    """Whether a Target architecture line can run on ``gpu_sm``.

    Numeric ``sm_NN`` is not a total order.  ``sm_120`` is consumer
    Blackwell, not a superset of ``sm_100a``; ``sm_90a`` features (wgmma,
    setmaxnreg) do not follow the numeric floor to later architectures.  An
    empty ``gpu_sm`` disables the filter.
    """
    target_num, target_a = _parse_sm(gpu_sm)
    if target_num is None:
        return True
    line = (target_arch or "").strip().lower()
    if not line or line.startswith("all"):
        return True
    doc_num, doc_a = _parse_sm(line)
    if doc_num is None:
        return True
    if doc_num > target_num:
        return False
    doc_family = _arch_family(doc_num)
    target_family = _arch_family(target_num)
    if doc_family == "pre_hopper":
        # Generic sm_80/sm_86/sm_89 features remain available on newer SMs.
        return True
    if doc_family == "hopper":
        if doc_a:
            # wgmma / setmaxnreg are sm_90a-specific.
            return target_family == "hopper" and target_a
        # sm_90+ generic features (TMA, clusters, mbarrier) exist on newer SMs.
        return target_family in ("hopper", "blackwell_dc", "blackwell_consumer")
    if doc_family == "blackwell_dc":
        return target_family == "blackwell_dc" and (not doc_a or target_a)
    if doc_family == "blackwell_consumer":
        return target_family == "blackwell_consumer"
    return True


def _generation_excerpt(text: str) -> str:
    """Generation sections, ending before ``References``.

    References are provenance for humans; they are not implementation
    guidance and are kept out of the model prompt.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match and match.group(1).strip().lower() in GENERATION_STARTS:
            start = i
            break
    if start is None:
        raise KnowledgeError("document has no generation section")
    end = len(lines)
    for i in range(start + 1, len(lines)):
        match = re.match(r"^##\s+(.+?)\s*$", lines[i])
        if match and match.group(1).strip().lower() == "references":
            end = i
            break
    excerpt = "\n".join(lines[start:end]).strip()
    if not excerpt:
        raise KnowledgeError("document has no generation section")
    return excerpt


class KnowledgeBase:
    """Strict, in-memory view of the checked-in knowledge base."""

    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.bottlenecks: dict[str, Bottleneck] = {}
        self._strategy_docs: dict[str, StrategyDoc] = {}
        self._combinations: dict[str, CombinationDoc] = {}
        self._combination_lookup: dict[str, str] = {}
        self._synergy: list[SynergyRow] = []
        self._strategy_risks: dict[str, RiskProfile] = {}
        self._combination_risks: dict[str, RiskProfile] = {}
        self._bind_rules: list[BindRule] = []
        self._constraints: dict[str, dict] = {}
        self._cheat_by_strategy: dict[str, list[str]] = {}
        self._pitfalls: list[dict] = []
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
        self._load_reference_stats()
        self._load_bottlenecks()
        self._load_strategy_docs()
        self._load_combinations()
        self._load_cheating()
        self._load_pitfalls()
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
            generation = _generation_excerpt(text)
            name = path.stem
            docs[name] = StrategyDoc(
                name=name,
                sections=sections,
                generation_excerpt=generation,
                target_arch=_target_arch(sections.get("Overview", "")),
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
            generation = _generation_excerpt(text)
            name = path.stem
            combinations[name] = CombinationDoc(
                name=name,
                sections=sections,
                members=members,
                generation_excerpt=generation,
                risk=self._combination_risks.get(name),
                target_arch=_target_arch(sections.get("Overview", "")),
            )
        self._combinations = combinations
        self._combination_lookup = {
            name.lower(): name for name in combinations
        }

    def _load_reference_stats(self):
        reference = self.root / "reference"
        if not reference.exists():
            raise KnowledgeError(f"reference directory not found: {reference}")

        synergy_path = reference / "technique_synergy.md"
        if not synergy_path.exists():
            raise KnowledgeError(f"synergy table not found: {synergy_path}")
        for cells in _table_rows(synergy_path.read_text(encoding="utf-8")):
            if len(cells) < 8:
                raise KnowledgeError(f"malformed synergy row: {cells}")
            if cells[0].lower() == "bottleneck":
                continue
            bottleneck, technique, n, commit, raw, adjx, log_share, ev = cells[:8]
            try:
                adjx_value = float(adjx)
            except ValueError as exc:
                raise KnowledgeError(
                    f"invalid synergy adjx for {bottleneck} x {technique}: {adjx!r}"
                ) from exc
            self._synergy.append(
                SynergyRow(
                    bottleneck=bottleneck,
                    technique=technique,
                    n=n,
                    commit=commit,
                    raw=raw,
                    adjx=adjx,
                    log_share=log_share,
                    ev=ev,
                    adjx_value=adjx_value,
                )
            )

        stats_path = reference / "strategy_combination_statistics.md"
        if not stats_path.exists():
            raise KnowledgeError(f"risk statistics not found: {stats_path}")
        stats_text = stats_path.read_text(encoding="utf-8")
        self._strategy_risks = self._parse_risk_section(
            stats_text, r"^## 2\. 策略风险画像.*?(?=^## |\Z)", "策略"
        )
        self._combination_risks = self._parse_risk_section(
            stats_text, r"^## 3\. 组合风险画像.*?(?=^## |\Z)", "组合"
        )

        bottleneck_path = reference / "bottleneck_statistics.md"
        if not bottleneck_path.exists():
            raise KnowledgeError(f"bottleneck statistics not found: {bottleneck_path}")
        bottleneck_text = bottleneck_path.read_text(encoding="utf-8")
        bind_match = re.search(
            r"^## 1\. .*?(?=^## |\Z)", bottleneck_text, re.M | re.S
        )
        if not bind_match:
            raise KnowledgeError("BIND section (## 1.) not found")
        for cells in _table_rows(bind_match.group(0)):
            if len(cells) < 5:
                raise KnowledgeError(f"malformed BIND row: {cells}")
            if cells[0].lower() == "rule":
                continue
            self._bind_rules.append(BindRule(*cells[:4]))

    @staticmethod
    def _parse_risk_section(text, pattern, header_label):
        match = re.search(pattern, text, re.M | re.S)
        if not match:
            raise KnowledgeError(f"risk section not found: {header_label}")
        risks = {}
        for cells in _table_rows(match.group(0)):
            if len(cells) < 6:
                raise KnowledgeError(f"malformed risk row: {cells}")
            if cells[0] == header_label:
                continue
            name, n, numerics, compile_fail, cuda, adjx = cells[:6]
            risks[name] = RiskProfile(n, numerics, compile_fail, cuda, adjx)
        return risks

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
                "strategy docs do not match the 102 techniques: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for combination in self._combinations.values():
            unknown = [m for m in combination.members if m not in technique_names]
            if unknown:
                raise KnowledgeError(
                    f"combination {combination.name}: unknown members {unknown}"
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
            "synergy": len(self._synergy),
            "strategy_risks": len(self._strategy_risks),
            "combination_risks": len(self._combination_risks),
            "bind_rules": len(self._bind_rules),
            "constraints": len(self._constraints),
            "cheat_mappings": len(self._cheat_by_strategy),
            "pitfalls": len(self._pitfalls),
        }
        expected = {
            "bottlenecks": 19,
            "optimizations": 139,
            "unique_techniques": 102,
            "combination_refs": 38,
            "strategy_docs": 102,
            "combination_docs": 30,
            "synergy": 39,
            "strategy_risks": 85,
            "combination_risks": 21,
            "bind_rules": 3,
            "constraints": 10,
            "cheat_mappings": 19,
            "pitfalls": 12,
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

    def synergy_for(self, bottleneck: str) -> list[SynergyRow]:
        rows = [row for row in self._synergy if row.bottleneck == bottleneck]
        return sorted(rows, key=lambda row: row.adjx_value, reverse=True)

    def position_rows(self) -> list[SynergyRow]:
        return list(self._synergy)

    def risk(self, name: str) -> Optional[RiskProfile]:
        return self._strategy_risks.get(name) or self._combination_risks.get(name)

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
