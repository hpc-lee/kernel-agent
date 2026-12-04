"""
Read-only CUDA optimization knowledge base.

The database is loaded from ``knowledge_base/optimization_database.json``.
The normalized internal schema is::

    {
      "<bottleneck_name>": {
        "bottleneck_definition": "<what this bottleneck means>",
        "profiler_signals": "<NCU signals and/or code evidence>",
        "diagnosis_method": "code" | "code+ncu" | "ncu",
        "route": "kernel" | "launcher",
        "optimizations": [
          {"technique": "...", "description": "...", "document": "<optional md>"},
          ...
        ]
      }
    }

Prompt text and selection code never hardcode category names; every menu is
rendered from this mapping. When the upstream schema changes, adapt
``_normalize_database`` (the single schema hook) and keep the rest unchanged.
An optional top-level ``"bottlenecks"`` / ``"combinations"`` wrapper and an
optional per-strategy ``"document"`` field are already supported.

Strategy selection is two-stage:
1. Give the LLM the route, diagnosis method, evidence, and bottleneck menu ->
   it picks the bottleneck.
2. Give the LLM the bottleneck's strategy menu (including cross-bottleneck
   strategies) -> it picks ONE strategy.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import config
from .utils import llm_request_retry


class OptimizationDatabase:
    """Read-only optimization knowledge base with two-stage LLM selection."""

    IMPLEMENTATION_SECTION_TITLES = {
        "implementation notes",
        "code example",
        "skeleton code",
        "how they fit together",
    }

    def __init__(
        self,
        database_path: Optional[Path] = None,
        history_path: Optional[Path] = None,
        proposal_dir: Optional[Path] = None,
        logger=None,
    ):
        repo_root = Path(__file__).resolve().parents[2]
        self.database_path = Path(
            database_path or repo_root / "knowledge_base" / "optimization_database.json"
        )
        # Directory with per-strategy markdown documents
        # (knowledge_base/strategies/<technique>.md).
        self.strategies_dir = self.database_path.parent / "strategies"
        # Directory with combined-strategy markdown documents
        # (knowledge_base/combinations/<name>.md).
        self.combinations_dir = self.database_path.parent / "combinations"
        # LLM-proposed bottlenecks/strategies for this operator.
        # Saved under the operator output directory, e.g.
        # output/<model>/<experiment>/<operator>/proposals/.
        self.proposal_dir = Path(proposal_dir) if proposal_dir else None
        # Definitions for custom bottlenecks proposed during this run.
        self._custom_bottleneck_defs: Dict[str, str] = {}
        # On-disk selection history (folder/selection_history.txt).
        self.history_path = history_path
        self.logger = logger

        # Measured company statistics (knowledge_base/reference/*.md).
        self.reference_dir = self.database_path.parent / "reference"
        self.synergy_stats: Dict[Tuple[str, str], Dict] = {}
        self.strategy_risks: Dict[str, Dict] = {}
        self.combination_risks: Dict[str, Dict] = {}
        # Rendered straight from bottleneck_statistics.md (company backtest):
        # strong BIND rules and the operator-type diagnosis mix.
        self.bind_rules: str = ""
        self.type_priors: str = ""

        # {bottleneck_name: normalized entry}; see the module docstring.
        self.bottlenecks: Dict[str, Dict] = {}
        # Strategy documents embedded in the JSON (optional).
        self.inline_strategy_docs: Dict[str, str] = {}
        # Combinations embedded in the JSON (optional).
        self._inline_combinations: Dict[str, str] = {}
        self._load_database()

        # {combination_name: markdown text}. Combined strategies are equal
        # candidates next to the single techniques in the technique stage.
        self.combinations: Dict[str, str] = {}
        self._load_combinations()
        self._load_reference_stats()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_database(self):
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"Optimization database not found: {self.database_path}"
            )

        raw = json.loads(self.database_path.read_text(encoding="utf-8"))
        if not raw:
            raise ValueError(f"Optimization database is empty: {self.database_path}")

        self.bottlenecks, self._inline_combinations = self._normalize_database(raw)

        for value in self.bottlenecks.values():
            for opt in value.get("optimizations", []):
                doc = opt.get("document") or opt.get("strategy_document")
                if doc:
                    self.inline_strategy_docs[opt["technique"]] = doc

        num_opts = sum(
            len(v.get("optimizations", [])) for v in self.bottlenecks.values()
        )
        if self.logger:
            self.logger.info(
                f"Loaded optimization database: {len(self.bottlenecks)} bottlenecks, "
                f"{num_opts} optimizations from {self.database_path}"
            )

    @staticmethod
    def _normalize_database(data: dict) -> Tuple[Dict[str, Dict], Dict[str, str]]:
        """Normalize an upstream schema to (bottlenecks, combinations).

        This is the single schema hook: tomorrow's JSON can be adapted here
        without touching prompt construction or selection logic.
        """
        if isinstance(data, dict) and isinstance(data.get("bottlenecks"), dict):
            return data["bottlenecks"], data.get("combinations", {}) or {}
        return data, {}

    def _load_combinations(self):
        """Load embedded combinations, then markdown files (md wins on name)."""
        self.combinations = dict(self._inline_combinations)
        if self.combinations_dir.exists():
            for md_path in sorted(self.combinations_dir.glob("*.md")):
                self.combinations[md_path.stem] = md_path.read_text(encoding="utf-8")
        if self.logger:
            self.logger.info(
                f"Loaded {len(self.combinations)} combined strategies "
                f"({len(self._inline_combinations)} embedded)"
            )

    # ------------------------------------------------------------------
    # Measured company statistics (optional reference markdown)
    # ------------------------------------------------------------------
    @staticmethod
    def _table_rows(text: str) -> List[List[str]]:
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

    def _load_reference_stats(self):
        """Load risk/synergy tables from knowledge_base/reference if present."""
        if not self.reference_dir.exists():
            return

        synergy_path = self.reference_dir / "technique_synergy.md"
        if synergy_path.exists():
            for cells in self._table_rows(synergy_path.read_text(encoding="utf-8")):
                if len(cells) < 8 or cells[0] == "bottleneck":
                    continue
                bottleneck, technique, n, commit, raw, adjx, log_share, ev = cells[:8]
                try:
                    adjx_value = float(adjx)
                except ValueError:
                    continue
                self.synergy_stats[(bottleneck, technique)] = {
                    "n": n,
                    "commit": commit,
                    "raw": raw,
                    "adjx": adjx,
                    "log_share": log_share,
                    "ev": ev,
                    "adjx_value": adjx_value,
                }

        bottleneck_path = self.reference_dir / "bottleneck_statistics.md"
        if bottleneck_path.exists():
            bottleneck_text = bottleneck_path.read_text(encoding="utf-8")
            bind_match = re.search(
                r"^## 1\. .*?(?=^## |\Z)", bottleneck_text, re.M | re.S
            )
            if bind_match:
                bind_lines = []
                for cells in self._table_rows(bind_match.group(0)):
                    if len(cells) < 5 or cells[0].lower() == "rule":
                        continue
                    rule, threshold, verdict, recall, evidence = cells[:5]
                    bind_lines.append(
                        f"- {rule}: IF {threshold} THEN {verdict} "
                        f"(validated recall {recall}; {evidence})"
                    )
                self.bind_rules = "\n".join(bind_lines)
            type_match = re.search(
                r"^## 3\. .*?(?=^## |\Z)", bottleneck_text, re.M | re.S
            )
            if type_match:
                self.type_priors = "\n".join(
                    line.strip().replace("**", "")
                    for line in type_match.group(0).splitlines()
                    if line.strip().startswith("- ")
                )

        stats_path = self.reference_dir / "strategy_combination_statistics.md"
        if stats_path.exists():
            text = stats_path.read_text(encoding="utf-8")
            sections = (
                (r"^## 2\. 策略风险画像.*?(?=^## |\Z)", self.strategy_risks),
                (r"^## 3\. 组合风险画像.*?(?=^## |\Z)", self.combination_risks),
            )
            for pattern, target in sections:
                match = re.search(pattern, text, re.M | re.S)
                if not match:
                    continue
                for cells in self._table_rows(match.group(0)):
                    if len(cells) < 6 or cells[0] in ("策略", "组合"):
                        continue
                    name, n, numerics, compile_fail, cuda_error, adjx = cells[:6]
                    target[name] = {
                        "n": n,
                        "numerics": numerics,
                        "compile": compile_fail,
                        "cuda": cuda_error,
                        "adjx": adjx,
                    }

        if self.logger:
            self.logger.info(
                f"Loaded measured statistics: {len(self.synergy_stats)} synergy "
                f"pairs, {len(self.strategy_risks)} strategy risks, "
                f"{len(self.combination_risks)} combination risks"
            )

    @staticmethod
    def _raw_value(stats: Dict) -> float:
        """Parse the raw-gain cell (e.g. ``1.27x``) to a float; 0 on failure."""
        try:
            return float(str(stats.get("raw", "")).rstrip("x"))
        except ValueError:
            return 0.0

    def _render_synergy(self, bottleneck: str) -> str:
        """Measured (bottleneck x technique) priors for the prompt."""
        rows = [
            (technique, stats)
            for (name, technique), stats in self.synergy_stats.items()
            if name == bottleneck
        ]
        if not rows:
            return ""
        rows.sort(key=lambda item: item[1]["adjx_value"], reverse=True)
        lines = [
            "MEASURED (bottleneck x technique) PRIORS (adjx > 1.00 beats the "
            "same-position baseline; EV = expected excess gain per selection):"
        ]
        for technique, stats in rows:
            tag = ""
            if stats["adjx_value"] >= 1.02:
                tag = " [TRUE LEVER]"
            elif stats["adjx_value"] < 1.0 and self._raw_value(stats) > 1.05:
                tag = " [POSITION TRAP: raw gain looks better than adjusted]"
            lines.append(
                f"- {technique}: n={stats['n']}, commit={stats['commit']}, "
                f"adjx={stats['adjx']}, log-share={stats['log_share']}, "
                f"EV={stats['ev']}{tag}"
            )
        return "\n".join(lines)

    def _render_bottleneck_priors(self) -> str:
        """Company backtest rules + operator-type priors for the bottleneck prompt."""
        if not (self.bind_rules or self.type_priors):
            return ""
        parts = [
            "HISTORICAL STATISTICS ANCHOR (company backtest, advisory): strong "
            "signatures BIND the choice inside their validated regions; outside "
            "them these rules only rank candidates."
        ]
        if self.bind_rules:
            parts.append("BIND RULES:\n" + self.bind_rules)
        if self.type_priors:
            parts.append(
                "OPERATOR-TYPE DIAGNOSIS MIX (reference only; the NCU metrics "
                "already carry most of this signal):\n" + self.type_priors
            )
        return "\n\n".join(parts)

    def _render_position_guidance(self) -> str:
        """Position guidance derived from the measured synergy table.

        No technique or bottleneck name is hardcoded: true levers are the
        pairs with adjx >= 1.02; position traps are pairs whose raw gain is
        attractive (raw > 1.05x) but whose position-adjusted gain is below
        the same-position baseline (adjx < 1.00).
        """
        if not self.synergy_stats:
            return ""
        levers = sorted(
            (
                (f"{b} x {t}", s)
                for (b, t), s in self.synergy_stats.items()
                if s["adjx_value"] >= 1.02
            ),
            key=lambda item: item[1]["adjx_value"],
            reverse=True,
        )[:8]
        traps = sorted(
            (
                (f"{b} x {t}", s)
                for (b, t), s in self.synergy_stats.items()
                if s["adjx_value"] < 1.0 and self._raw_value(s) > 1.05
            ),
            key=lambda item: item[1]["adjx_value"],
        )[:6]
        lines = [
            "POSITION GUIDANCE (measured): the V1 median gain is 6.5x; only "
            "structural rewrites (tensor cores, layout transformation, fusion) "
            "match it. Fine-grained tuning (vectorization, integer arithmetic, "
            "instruction scheduling) belongs at V5+ where the baseline is "
            "1.05-1.08x."
        ]
        if levers:
            lines.append(
                "True levers (adjx >= 1.02, still beats the same-position "
                "baseline): "
                + "; ".join(f"{name} (adjx {s['adjx']}, EV {s['ev']})" for name, s in levers)
            )
        if traps:
            lines.append(
                "Position traps (raw gain > 1.05x but adjx < 1.00; do NOT pick "
                "them at V1-V2): "
                + "; ".join(f"{name} (raw {s['raw']}, adjx {s['adjx']})" for name, s in traps)
            )
        return "\n".join(lines)

    @staticmethod
    def _render_risk_line(name: str, risks: Dict[str, Dict]) -> str:
        """One indented measured-risk line for a strategy or combination."""
        risk = risks.get(name)
        if not risk:
            return ""
        adjx = f", adjx={risk['adjx']}" if risk["adjx"] not in ("", "—") else ""
        return (
            f"    measured risk: n={risk['n']}, numerics-fail={risk['numerics']}, "
            f"compile-fail={risk['compile']}, cuda-error={risk['cuda']}{adjx}"
        )

    # ------------------------------------------------------------------
    # Strategy document format / LLM proposals
    # ------------------------------------------------------------------
    @classmethod
    def split_strategy_document(cls, doc: str) -> Tuple[str, str]:
        """Split a strategy/combination document into selection/generation parts.

        Canonical strategy format (company sample)::

            # <name>
            ## Overview
            ## Principle
            ## Applicable Scenarios
            ## Implementation Notes
            ## Code Example
            ## Caveats
            ## Runtime Pitfalls
            ## References

        Canonical combination format::

            # <name>
            ## Overview
            ## Principle
            ## Applicable Scenarios
            ## Code Example
            ## References

        Selection gets everything before the implementation section;
        generation gets the implementation section and everything after it.
        The implementation heading set is shared by both formats.
        """
        if not doc.strip():
            return "", ""
        lines = doc.splitlines()
        for i, line in enumerate(lines):
            match = re.match(r"^##\s+(.+?)\s*$", line)
            if (
                match
                and match.group(1).strip().lower()
                in cls.IMPLEMENTATION_SECTION_TITLES
            ):
                return (
                    "\n".join(lines[:i]).strip(),
                    "\n".join(lines[i:]).strip(),
                )
        # Unformatted document: give the whole text to both consumers.
        return doc.strip(), doc.strip()

    @staticmethod
    def _clean_name(name: Optional[str]) -> Optional[str]:
        """Normalize an LLM-provided name; treat 'none'-like values as absent."""
        if not name:
            return None
        value = name.strip().strip("`\"'")
        if not value or value.lower() in ("none", "n/a", "unknown", "null"):
            return None
        return value

    @staticmethod
    def _parse_block(text: str, field: str) -> Optional[str]:
        """Parse a possibly multi-line ``<FIELD>: value`` block."""
        lines = (text or "").splitlines()
        marker = field + ":"
        for i, line in enumerate(lines):
            if line.strip().startswith(marker):
                first = line.split(":", 1)[1].strip()
                body = [first] if first else []
                for nxt in lines[i + 1:]:
                    if re.match(r"^[A-Z][A-Z0-9_]*\s*:", nxt.strip()):
                        break
                    body.append(nxt)
                value = "\n".join(body).strip()
                return value or None
        return None

    def _save_proposal(self, kind: str, payload: dict):
        """Append an LLM proposal under the operator's proposals/ directory."""
        if self.proposal_dir is None:
            if self.logger:
                self.logger.warning(
                    f"No proposal_dir configured; dropping {kind} proposal"
                )
            return
        target_dir = self.proposal_dir / "proposals"
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{kind}.jsonl"
        record = {
            "time": datetime.now().isoformat(),
            "kind": kind,
            "model": self._model_name(),
            **payload,
        }
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if self.logger:
                self.logger.info(f"Saved {kind} proposal to {path}")
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"Failed to save {kind} proposal: {exc}")

    def _render_strategy_menu(self, opts) -> str:
        """Render strategies with the selection excerpt of each document."""
        lines = []
        for opt in opts:
            name = opt["technique"]
            lines.append(f"  - {name}: {opt['description']}")
            risk = self._render_risk_line(name, self.strategy_risks)
            if risk:
                lines.append(risk)
            doc = self.get_strategy_document(name)
            if not doc:
                continue
            selection_part, _ = self.split_strategy_document(doc)
            if selection_part:
                lines.append("    Selection excerpt:")
                lines.extend("      " + line for line in selection_part.splitlines())
        return "\n".join(lines)

    def _render_combinations_for_selection(self) -> str:
        """Render combined strategies with their selection excerpts."""
        lines = []
        for name, doc in self.combinations.items():
            lines.append(f"  - {name}: {self._combination_summary(name)}")
            risk = self._render_risk_line(name, self.combination_risks)
            if risk:
                lines.append(risk)
            selection_part, _ = self.split_strategy_document(doc)
            if selection_part:
                lines.append("    Selection excerpt:")
                lines.extend("      " + line for line in selection_part.splitlines())
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Strategy selection (two-stage: bottleneck -> technique)
    # ------------------------------------------------------------------
    async def select_optimization(
        self,
        ncu_log: str,
        code: str,
        driver_code: str,
        selection_history: Optional[List[str]] = None,
        gpu_info: str = "",
        bottleneck_candidates: Optional[List[str]] = None,
        diagnosis_hint: str = "",
        route: str = "",
        include_combinations: bool = True,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Pick ONE optimization strategy.

        Stage 1: identify the bottleneck from the NCU summary + code + driver.
        Stage 2: pick one strategy within that bottleneck.

        There is no blacklist: *selection_history* (previous bottleneck /
        technique / outcome entries) is shown to the LLM and it decides
        freely what to do next. When *selection_history* is None it is loaded
        from the on-disk history file instead.
        Returns ``(bottleneck, technique, description)`` or
        ``(None, None, None)`` when the deterministic fallback exhausts the
        database. *description* is the strategy markdown document when
        available, else the LLM reasoning, else the short database description.
        """
        if selection_history is None:
            selection_history = self._load_history()
        history_text = self._render_history(selection_history)
        gpu_section = (
            f"\nTARGET GPU HARDWARE:\n```\n{gpu_info}\n```\n"
            if gpu_info.strip()
            else ""
        )

        bottleneck = await self._select_bottleneck(
            ncu_log,
            code,
            driver_code,
            history_text,
            gpu_section,
            bottleneck_candidates,
            diagnosis_hint,
            route,
        )

        technique, desc = await self._select_technique(
            ncu_log,
            code,
            driver_code,
            bottleneck,
            history_text,
            gpu_section,
            include_combinations,
            diagnosis_hint,
            route,
        )
        if technique is None:
            return None, None, None
        return bottleneck, technique, desc

    async def _select_bottleneck(
        self,
        ncu_log: str,
        code: str,
        driver_code: str,
        history_text: str,
        gpu_section: str,
        bottleneck_candidates: Optional[List[str]] = None,
        diagnosis_hint: str = "",
        route: str = "",
    ) -> Optional[str]:
        """LLM picks the bottleneck category for the current route."""
        all_names = list(self.bottlenecks.keys())
        names = [n for n in (bottleneck_candidates or []) if n in self.bottlenecks]
        if not names:
            names = all_names

        history_section = self._history_section(history_text)

        if route == "launcher":
            role = (
                "You are a GPU performance analyst diagnosing HOST-SIDE overhead. "
                "The kernel accounts for a small share of end-to-end time, so the "
                "optimization target is the launcher / host call path, not the kernel."
            )
            route_rules = (
                "- The defect is in the host-side call path, not inside the kernel.\n"
                "- Consider per-call setup, argument marshalling, allocations, "
                "stream/event handling, synchronization, and redundant copies.\n"
                "- ONLY the launcher-side categories listed below are valid; "
                "do not select a kernel-internal category."
            )
            ncu_section = ""
        else:
            role = (
                "You are a GPU performance analyst diagnosing a KERNEL bottleneck. "
                "The kernel dominates end-to-end time; the detailed NCU profile of "
                "the most time-consuming kernel is provided."
            )
            route_rules = (
                "- Ground the choice in the NCU metrics and the kernel code.\n"
                "- Identify the dominant stall/saturation signal that explains the "
                "measured kernel time.\n"
                "- All remaining categories are listed; code-review categories may "
                "be chosen from source evidence, NCU-required categories need the "
                "specific metrics.\n"
                "- Do not select a host/launcher category."
            )
            ncu_section = f"""
NCU PROFILE (top kernel):
```
{ncu_log}
```
"""

        priors_section = (
            self._render_bottleneck_priors() if route != "launcher" else ""
        )
        priors_section = f"\n{priors_section}\n" if priors_section else ""

        prompt = f"""
{role}

MEASURED EVIDENCE:
{diagnosis_hint or "- (not provided)"}
{ncu_section}{priors_section}
CURRENT KERNEL CODE:
```cuda
{code}
```

TEST HARNESS (driver.cpp):
```cpp
{driver_code}
```
{history_section}{gpu_section}
SELECTION RULES:
- Choose exactly ONE category from AVAILABLE BOTTLENECK CATEGORIES.
- Use the measured evidence first, then the kernel code.
{route_rules}
- DIAGNOSIS METHODS:
  * CODE-REVIEW: decide by reading the source; cite the exact code pattern.
  * CODE + NCU: cite both the source pattern and the specific NCU metric.
  * NCU-REQUIRED: quote the specific NCU metrics; if the profile is empty or
    does not show them, do not choose these categories.
- If no category fits perfectly, choose the closest one; do not invent a name.

AVAILABLE BOTTLENECK CATEGORIES:
{self._render_bottleneck_menu(names)}

If none of the categories fits the evidence, propose a new bottleneck instead
of forcing an existing one:
PROPOSED_BOTTLENECK: <short snake_case name>
PROPOSAL_REASON: <2-4 sentences: measured signals, why existing categories
fail, and what should be optimized>

Respond STRICTLY in this format (no other text):
SELECTED_BOTTLENECK: <bottleneck name>
"""

        if self._llm_available():
            if self.logger:
                self.logger.info("Stage 1: asking LLM to classify the bottleneck...")
            try:
                response = await llm_request_retry(
                    messages=[{"role": "user", "content": prompt}],
                    model=self._model_name(),
                    logger=self.logger,
                    max_retries=3,
                )
                text = response.generations[0] if response.generations else ""
                name = self._parse_field(text, "SELECTED_BOTTLENECK")
                matched = self._match_name(names, name)
                if matched:
                    if self.logger:
                        self.logger.info(f"Stage 1 done: bottleneck = {matched}")
                    return matched

                # The LLM may propose a category that is not in the KB.
                proposed = self._clean_name(
                    self._parse_field(text, "PROPOSED_BOTTLENECK")
                )
                if proposed:
                    matched_proposal = self._match_name(all_names, proposed)
                    if matched_proposal:
                        return matched_proposal
                    reason = self._parse_block(text, "PROPOSAL_REASON") or ""
                    self._custom_bottleneck_defs[proposed] = reason
                    self._save_proposal(
                        "bottlenecks",
                        {
                            "name": proposed,
                            "reason": reason,
                            "route": route,
                            "evidence": diagnosis_hint,
                            "code_head": code[:4000],
                        },
                    )
                    if self.logger:
                        self.logger.info(
                            f"Stage 1 proposal: new bottleneck = {proposed}"
                        )
                    return proposed

                # No predefined category matched. Custom diagnoses are only
                # accepted when no routed menu was supplied; otherwise the
                # route's menu is authoritative.
                if name and not bottleneck_candidates:
                    return name
                if self.logger:
                    self.logger.warning(
                        f"LLM bottleneck '{name}' not in the routed menu; "
                        f"using {names[0]}"
                    )
            except Exception as exc:
                if self.logger:
                    self.logger.warning(f"LLM bottleneck selection failed: {exc}")

        # Deterministic fallback: first bottleneck in the database.
        return names[0]

    async def _select_technique(
        self,
        ncu_log: str,
        code: str,
        driver_code: str,
        bottleneck: str,
        history_text: str,
        gpu_section: str,
        include_combinations: bool = True,
        diagnosis_hint: str = "",
        route: str = "",
    ) -> Tuple[Optional[str], Optional[str]]:
        """LLM picks ONE strategy within the identified bottleneck."""
        if bottleneck in self.bottlenecks:
            all_opts = self.bottlenecks[bottleneck].get("optimizations", [])
            bottleneck_def = self.bottlenecks[bottleneck].get("bottleneck_definition", "")
        else:
            # LLM-defined bottleneck: no predefined strategies - offer all.
            all_opts = [
                o for b in self.bottlenecks.values() for o in b.get("optimizations", [])
            ]
            bottleneck_def = self._custom_bottleneck_defs.get(
                bottleneck, "Custom bottleneck identified by the analysis LLM."
            )
        if not all_opts:
            return None, None
        # Deduplicate cross-listed strategies (same technique under several
        # bottlenecks) so the menu has one entry per strategy name.
        seen_names = set()
        unique_opts = []
        for opt in all_opts:
            if opt["technique"] in seen_names:
                continue
            seen_names.add(opt["technique"])
            unique_opts.append(opt)
        all_opts = unique_opts
        history_section = self._history_section(history_text)
        # Combined strategies are equal candidates next to single techniques.
        combined_menu = (
            "\nCOMBINED OPTIMIZATION STRATEGIES (multi-technique recipes, equal "
            "candidates):\n" + self._render_combinations_for_selection()
            if self.combinations and include_combinations
            else ""
        )

        route_label = route or "kernel"
        ncu_section = (
            f"\nNCU PROFILE (top kernel):\n```\n{ncu_log}\n```\n"
            if ncu_log.strip()
            else ""
        )
        synergy_section = self._render_synergy(bottleneck)
        synergy_section = f"\n{synergy_section}\n" if synergy_section else ""
        position_guidance = self._render_position_guidance()
        position_section = f"\n{position_guidance}\n" if position_guidance else ""

        prompt = f"""
You are choosing ONE optimization strategy for a CUDA operator. The diagnosis
has already been made; your job is to pick the single most promising entry
from the strategy menu.

DIAGNOSIS:
- Bottleneck: {bottleneck}
- Definition: {bottleneck_def}
- Route: {route_label}

MEASURED EVIDENCE:
{diagnosis_hint or "- (not provided)"}
{synergy_section}{position_section}
{ncu_section}
CURRENT KERNEL CODE:
```cuda
{code}
```

TEST HARNESS (driver.cpp):
```cpp
{driver_code}
```
{history_section}{gpu_section}
AVAILABLE OPTIMIZATIONS (strategies that target this bottleneck):
{self._render_strategy_menu(all_opts)}
{combined_menu}
SELECTION RULES:
- Pick exactly ONE entry from the menu above (a single technique or a combined recipe).
- Match the entry's applicability conditions to the measured evidence and code.
- Prefer a strategy not already tried on this kernel; if retrying, only do so
  when the code has changed in a way that removes the previous failure cause.
- On the launcher route, only host-side strategies are valid; on the kernel
  route, do not pick host-only strategies.
- Cross-bottleneck strategies (shared with other bottlenecks) are valid when
  their applicability conditions match the measured evidence.
- Return the name exactly as listed.

If none of the listed strategies is suitable, propose a new one:
PROPOSED_STRATEGY: <short snake_case name>
PROPOSED_STRATEGY_DESCRIPTION: <self-contained: principle, applicability,
implementation steps, code sketch, pitfalls>

Respond STRICTLY in this format (no other text):
SELECTED_OPTIMIZATION: <technique name or combined strategy name>
"""

        if self._llm_available():
            if self.logger:
                self.logger.info("Stage 2: asking LLM to pick a technique...")
            try:
                response = await llm_request_retry(
                    messages=[{"role": "user", "content": prompt}],
                    model=self._model_name(),
                    logger=self.logger,
                    max_retries=3,
                )
                text = response.generations[0] if response.generations else ""
                technique = self._parse_field(text, "SELECTED_OPTIMIZATION")

                # Single technique first: prefer its detailed markdown
                # document, fall back to the LLM reasoning or the short
                # knowledge-base description, and append the combined
                # strategies it is a member of as extra context.
                matched = self._match_name([o["technique"] for o in all_opts], technique)
                opt = next((o for o in all_opts if o["technique"] == matched), None)
                if opt:
                    if self.logger:
                        self.logger.info(f"Stage 2 done: technique = {opt['technique']}")
                    strategy_md = self.get_strategy_document(opt["technique"])
                    if strategy_md:
                        _, generation_part = self.split_strategy_document(strategy_md)
                        desc = generation_part or strategy_md
                    else:
                        desc = opt["description"]
                    related = self._related_combinations(opt["technique"])
                    if related:
                        desc += (
                            "\n\nRELATED COMBINED STRATEGIES (this technique is a member "
                            "of these multi-technique recipes):\n"
                        )
                        for cname in related:
                            desc += f"- {cname}: {self._combination_summary(cname)}\n"
                    return opt["technique"], desc

                # Combined strategy: give generation its implementation part.
                cmatched = self._match_name(list(self.combinations.keys()), technique)
                if cmatched:
                    if self.logger:
                        self.logger.info(f"Stage 2 done: combined strategy = {cmatched}")
                    doc = self.combinations[cmatched]
                    _, generation_part = self.split_strategy_document(doc)
                    return cmatched, generation_part or doc

                # The LLM may propose a strategy that is not in the KB.
                proposed = self._clean_name(
                    self._parse_field(text, "PROPOSED_STRATEGY")
                )
                if proposed:
                    known = self._match_name(
                        [o["technique"] for o in all_opts], proposed
                    )
                    if known:
                        opt = next(o for o in all_opts if o["technique"] == known)
                        doc = self.get_strategy_document(known)
                        _, generation_part = (
                            self.split_strategy_document(doc)
                            if doc
                            else ("", "")
                        )
                        return known, generation_part or opt["description"]
                    cknown = self._match_name(list(self.combinations.keys()), proposed)
                    if cknown:
                        doc = self.combinations[cknown]
                        _, generation_part = self.split_strategy_document(doc)
                        return cknown, generation_part or doc

                    proposed_desc = self._parse_block(
                        text, "PROPOSED_STRATEGY_DESCRIPTION"
                    ) or f"Apply the proposed strategy '{proposed}'."
                    self._save_proposal(
                        "strategies",
                        {
                            "name": proposed,
                            "description": proposed_desc,
                            "bottleneck": bottleneck,
                            "route": route,
                            "evidence": diagnosis_hint,
                            "code_head": code[:4000],
                        },
                    )
                    if self.logger:
                        self.logger.info(
                            f"Stage 2 proposal: new strategy = {proposed}"
                        )
                    return proposed, proposed_desc

                if self.logger:
                    self.logger.warning(
                        f"LLM selected unknown technique '{technique}'; using deterministic fallback"
                    )
            except Exception as exc:
                if self.logger:
                    self.logger.warning(f"LLM technique selection failed: {exc}")

        # Deterministic fallback: first technique in this bottleneck.
        return all_opts[0]["technique"], all_opts[0]["description"]

    @staticmethod
    def _parse_field(text: str, field: str) -> Optional[str]:
        """Parse '<FIELD>: <value>' from a structured LLM response."""
        for line in (text or "").split("\n"):
            if line.strip().startswith(field + ":"):
                return line.split(":", 1)[1].strip()
        return None

    @staticmethod
    def _history_section(history_text: str) -> str:
        """SELECTION HISTORY prompt section (empty when there is no history)."""
        return (
            f"\nSELECTION HISTORY (bottlenecks and techniques tried in previous "
            f"iterations, with their outcomes - for reference only; you may retry "
            f"a failed one or pick something new):\n{history_text}\n"
            if history_text
            else ""
        )

    @staticmethod
    def _normalize_token(s: str) -> str:
        """Lowercase and strip spaces/underscores/hyphens for fuzzy matching."""
        return re.sub(r"[\s_\-]+", "", (s or "").lower())

    def _match_name(self, candidates: List[str], name: Optional[str]) -> Optional[str]:
        """Match an LLM-returned name against candidate names.

        LLMs do not always obey the output format strictly, so try in order:
        exact match, case/space-insensitive match, then the first token (LLMs
        sometimes append explanations after the name). Returns the canonical
        candidate name, or None.
        """
        if not name:
            return None
        name = name.strip()
        variants = [name, self._normalize_token(name)]
        if name.split():
            variants.append(self._normalize_token(name.split()[0]))
        norm_candidates = {self._normalize_token(c): c for c in candidates}
        for v in variants:
            if v in candidates:
                return v
            if v in norm_candidates:
                return norm_candidates[v]
        return None

    def _llm_available(self) -> bool:
        return bool(config.API_KEY and config.LLM_BASE_URL)

    def _model_name(self) -> str:
        return config.MODEL

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render_bottlenecks(self, names: List[str]) -> str:
        lines = []
        for name in names:
            b = self.bottlenecks[name]
            method = b.get("diagnosis_method", "ncu")
            lines.append(
                f"- {name} [diagnosis: {method}]: "
                f"{b.get('bottleneck_definition', '')}"
            )
            signals = b.get("profiler_signals", "")
            if signals:
                lines.append(f"  profiler signals / code evidence: {signals}")
        return "\n".join(lines)

    def candidates_for_route(self, route: str) -> List[str]:
        """Categories valid on a route, loaded from the JSON ``route`` field.

        Falls back to code-diagnosis categories for the launcher route when
        the upstream schema has no ``route`` field.
        """
        if route == "launcher":
            names = [
                n for n, v in self.bottlenecks.items()
                if v.get("route") == "launcher"
            ]
            if not names:
                names = [
                    n for n, v in self.bottlenecks.items()
                    if v.get("diagnosis_method") == "code"
                ]
            return names
        return [
            n for n, v in self.bottlenecks.items()
            if v.get("route", "kernel") != "launcher"
        ]

    def _render_bottleneck_menu(self, names: List[str]) -> str:
        """Render categories grouped by their diagnosis method.

        The groups are collected from the JSON entries themselves; no
        category name or diagnosis-method value is hardcoded. Unknown future
        methods get their own group with a generic heading.
        """
        groups: Dict[str, List[str]] = {}
        for name in names:
            method = self.bottlenecks[name].get("diagnosis_method", "ncu")
            groups.setdefault(method, []).append(name)

        headings = {
            "code": (
                "CODE-REVIEW CATEGORIES (decide from the source; NCU is not "
                "required):"
            ),
            "code+ncu": (
                "CODE + NCU CATEGORIES (cite the source pattern and the "
                "specific NCU metric):"
            ),
            "ncu": (
                "NCU-REQUIRED CATEGORIES (quote the specific metrics; do not "
                "select these when the NCU profile is empty or does not show "
                "them):"
            ),
        }
        order = [m for m in ("code", "code+ncu", "ncu") if m in groups]
        order += sorted(m for m in groups if m not in headings)

        sections = []
        for method in order:
            heading = headings.get(
                method, f"{method.upper()} CATEGORIES (method: {method}):"
            )
            sections.append(
                heading + "\n" + self._render_bottlenecks(groups[method])
            )
        return "\n\n".join(sections)

    def _combination_members(self, name: str) -> List[str]:
        """Member technique names of a combined strategy, in application order."""
        md = self.combinations.get(name, "")
        m = re.search(r"Members \(in application order\):\s*(.+)", md)
        if not m:
            return []
        return [s.strip() for s in m.group(1).split("->") if s.strip()]

    def _combination_summary(self, name: str) -> str:
        """One-line menu summary of a combined strategy (members + arch)."""
        members = " -> ".join(self._combination_members(name))
        arch = ""
        m = re.search(r"Target architectures?:\s*(.+)", self.combinations.get(name, ""))
        if m:
            arch = f" [{m.group(1).strip()}]"
        return f"{members}{arch}" if members else name

    def _related_combinations(self, technique: str) -> List[str]:
        """Combined strategies that list this technique as a member."""
        return [
            name
            for name in self.combinations
            if technique in self._combination_members(name)
        ]

    @staticmethod
    def _render_history(history: Optional[List[str]]) -> str:
        return "\n".join(f"- {h}" for h in history or [])

    def _load_history(self) -> List[str]:
        """Read the on-disk selection history (one entry per line)."""
        if self.history_path and self.history_path.exists():
            return self.history_path.read_text(encoding="utf-8").splitlines()
        return []

    def get_strategy_document(self, technique: str) -> str:
        """Return the strategy document from JSON (if provided) or markdown."""
        if technique in self.inline_strategy_docs:
            return self.inline_strategy_docs[technique]
        md_path = self.strategies_dir / f"{technique}.md"
        if md_path.exists():
            return md_path.read_text(encoding="utf-8")
        return ""
