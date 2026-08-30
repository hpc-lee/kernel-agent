"""
Read-only CUDA optimization knowledge base.

The database is loaded once from ``knowledge_base/optimization_database.json``
and never written back. Expected JSON schema::

    {
      "<bottleneck_name>": {
        "bottleneck_definition": "<what this bottleneck means>",
        "profiler_signals": "<NCU signals that indicate this bottleneck>",
        "optimizations": [
          {"technique": "...", "description": "..."},
          ...
        ]
      },
      ...
    }

Strategy selection is two-stage:
1. Give the LLM the NCU profiling summary, the current kernel code, the
   driver, and the bottleneck categories -> it picks the bottleneck.
2. Give the LLM the same context plus the strategies of that bottleneck ->
   it picks ONE optimization strategy.

There is no blacklist: the full history of previous selections (bottleneck,
technique, and its outcome) is passed to the LLM, and it decides freely what
to do next. Every stage keeps a deterministic fallback (first entry in the
database), so the pipeline keeps working even if the LLM fails.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import config
from .utils import generate_code_retry


class OptimizationDatabase:
    """Read-only optimization knowledge base with two-stage LLM selection."""

    def __init__(
        self,
        database_path: Optional[Path] = None,
        history_path: Optional[Path] = None,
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
        # On-disk selection history (folder/selection_history.txt).
        self.history_path = history_path
        self.logger = logger

        # {bottleneck_name: {"bottleneck_definition": str,
        #                    "profiler_signals": str,
        #                    "optimizations": [{"technique", "description"}, ...]}}
        self.bottlenecks: Dict[str, Dict] = {}
        self._load_database()

        # {combination_name: markdown text}. Combined strategies are equal
        # candidates next to the single techniques in the technique stage.
        self.combinations: Dict[str, str] = {}
        self._load_combinations()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_database(self):
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"Optimization database not found: {self.database_path}"
            )

        data = json.loads(self.database_path.read_text(encoding="utf-8"))
        if not data:
            raise ValueError(f"Optimization database is empty: {self.database_path}")
        self.bottlenecks = data

        num_opts = sum(len(v.get("optimizations", [])) for v in data.values())
        if self.logger:
            self.logger.info(
                f"Loaded optimization database: {len(self.bottlenecks)} bottlenecks, "
                f"{num_opts} optimizations from {self.database_path}"
            )

    def _load_combinations(self):
        """Load combined-strategy documents (one markdown file each)."""
        if not self.combinations_dir.exists():
            return
        for md_path in sorted(self.combinations_dir.glob("*.md")):
            self.combinations[md_path.stem] = md_path.read_text(encoding="utf-8")
        if self.logger:
            self.logger.info(
                f"Loaded {len(self.combinations)} combined strategies from {self.combinations_dir}"
            )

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
            ncu_log, code, driver_code, history_text, gpu_section
        )

        technique, desc = await self._select_technique(
            ncu_log, code, driver_code, bottleneck, history_text, gpu_section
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
    ) -> Optional[str]:
        """LLM picks the bottleneck category matching the current profiling data."""
        names = list(self.bottlenecks.keys())

        history_section = self._history_section(history_text)

        prompt = f"""
You are a GPU performance analysis expert. Based on the NCU profiling summary
and the kernel below, identify the ONE bottleneck category from AVAILABLE
BOTTLENECK CATEGORIES that best matches this kernel's current performance
problem. This is a performance classification task: focus on the profiling
signals, not on code correctness.

NCU PROFILING SUMMARY:
```
{ncu_log}
```

CURRENT KERNEL CODE:
```cuda
{code}
```

TEST HARNESS (driver.cpp):
```cpp
{driver_code}
```
{history_section}{gpu_section}
AVAILABLE BOTTLENECK CATEGORIES:
{self._render_bottlenecks(names)}

If none of the AVAILABLE BOTTLENECK CATEGORIES fits your analysis, propose
your own concise bottleneck name in SELECTED_BOTTLENECK.

Respond STRICTLY in this format (no other text):

SELECTED_BOTTLENECK: <bottleneck name>
"""

        if self._llm_available():
            if self.logger:
                self.logger.info("Stage 1: asking LLM to classify the bottleneck...")
            try:
                response = await generate_code_retry(
                    messages=[{"role": "user", "content": prompt}],
                    model=self._model_name(),
                    logger=self.logger,
                    max_retries=3,
                )
                name = self._parse_field(response.generations[0], "SELECTED_BOTTLENECK")
                matched = self._match_name(names, name)
                if matched:
                    if self.logger:
                        self.logger.info(f"Stage 1 done: bottleneck = {matched}")
                    return matched
                # No predefined category matched: accept the LLM's own
                # bottleneck diagnosis (it has no predefined strategies; the
                # technique stage will offer the full strategy list instead).
                if name:
                    return name
                if self.logger:
                    self.logger.warning(
                        "LLM returned no bottleneck; using deterministic fallback"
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
            bottleneck_def = "Custom bottleneck identified by the analysis LLM."
        if not all_opts:
            return None, None
        history_section = self._history_section(history_text)
        # Combined strategies are equal candidates next to single techniques.
        combined_menu = (
            "\nCOMBINED OPTIMIZATION STRATEGIES (multi-technique recipes, equal "
            "candidates):\n" + self._render_combinations()
            if self.combinations
            else ""
        )

        prompt = f"""
You are a world-class GPU optimisation expert. The kernel below is diagnosed
with this primary bottleneck:

BOTTLENECK: {bottleneck}
{bottleneck_def}

Based on the NCU profiling summary and the kernel implementation, pick the ONE
optimization technique from AVAILABLE OPTIMIZATIONS that you judge will yield
the largest performance gain for this kernel.

NCU PROFILING SUMMARY:
```
{ncu_log}
```

CURRENT KERNEL CODE:
```cuda
{code}
```

TEST HARNESS (driver.cpp):
```cpp
{driver_code}
```
{history_section}{gpu_section}
AVAILABLE OPTIMIZATIONS:
{self._render_techniques(all_opts)}
{combined_menu}
Respond STRICTLY in this format (no other text):

SELECTED_OPTIMIZATION: <technique name or combined strategy name>
"""

        if self._llm_available():
            if self.logger:
                self.logger.info("Stage 2: asking LLM to pick a technique...")
            try:
                response = await generate_code_retry(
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
                    desc = strategy_md or opt["description"]
                    related = self._related_combinations(opt["technique"])
                    if related:
                        desc += (
                            "\n\nRELATED COMBINED STRATEGIES (this technique is a member "
                            "of these multi-technique recipes):\n"
                        )
                        for cname in related:
                            desc += f"- {cname}: {self._combination_summary(cname)}\n"
                    return opt["technique"], desc

                # Combined strategy: its markdown document is the description.
                cmatched = self._match_name(list(self.combinations.keys()), technique)
                if cmatched:
                    if self.logger:
                        self.logger.info(f"Stage 2 done: combined strategy = {cmatched}")
                    return cmatched, self.combinations[cmatched]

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
            lines.append(f"- {name}: {b.get('bottleneck_definition', '')}")
            signals = b.get("profiler_signals", "")
            if signals:
                lines.append(f"  profiler signals: {signals}")
        return "\n".join(lines)

    def _render_techniques(self, opts) -> str:
        return "\n".join(
            f"  - {o['technique']}: {o['description']}" for o in opts
        )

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

    def _render_combinations(self) -> str:
        return "\n".join(
            f"  - {name}: {self._combination_summary(name)}"
            for name in self.combinations
        )

    @staticmethod
    def _render_history(history: Optional[List[str]]) -> str:
        return "\n".join(f"- {h}" for h in history or [])

    def _load_history(self) -> List[str]:
        """Read the on-disk selection history (one entry per line)."""
        if self.history_path and self.history_path.exists():
            return self.history_path.read_text(encoding="utf-8").splitlines()
        return []

    def get_strategy_document(self, technique: str) -> str:
        """Read the detailed per-strategy markdown document, or "" if absent."""
        md_path = self.strategies_dir / f"{technique}.md"
        if md_path.exists():
            return md_path.read_text(encoding="utf-8")
        return ""
