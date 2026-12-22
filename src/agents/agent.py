"""Single-shape KernelAgent: initialize / run / commit state machine."""
from __future__ import annotations
import difflib
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from ..config import config
from . import (
    artifacts,
    cheating_guard,
    mechanism,
    reference,
    roofline,
    selection,
    selector,
    )
from .adapters import load_gpu_info
from .errors import NetworkError, NcuError, ServiceUnavailableAbort
from .execution import (
    KernelEvaluator,
    classify_error,
    classify_failure,
    extract_error_report,
    )
from .knowledge import KnowledgeBase
from .llm import ChatModel, OpenAIChatModel
from . import prompts
from .population import Action, ActionStats, Node, NodeStats, archive_node_id
from .profiling import KernelProfiler
from .resume import (
    ResumeError,
    RunState,
    load_state,
    replay_history,
    save_state,
    verify_identity,
    )
__all__ = ["KernelAgent", "COMMIT_SPEEDUP_THRESHOLD"]
COMMIT_SPEEDUP_THRESHOLD = config.COMMIT_SPEEDUP_THRESHOLD
# The diff of a technique's previous attempt is shown to the model only when
# that attempt reached at least this share of its base version's speed. An
# experience taken from a much weaker attempt is more likely to mislead than
# to help (MetaKernelBench measures 54% harm against 11% help for skills whose
# source attempt ranked below the target's own attempt).
PREVIOUS_DIFF_MIN_SPEEDUP = 0.9
def _numbered_unified_diff(
    base_lines: list[str], code_lines: list[str], n: int = 2
    ) -> list[str]:
    """A unified diff whose hunks carry real file line numbers.
    ``difflib`` writes hunk headers like ``@@ -12,5 +12,6 @@`` and body
    lines without positions, so a model reading the diff cannot cite the
    line it means. This variant prefixes every body line with the
    absolute ``base|candidate`` line numbers, so a change is addressable
    as "line 167 in the candidate" and locatable in the full-kernel
    sections by direct count.
    """
    out: list[str] = []
    base_pos = cand_pos = 0
    for line in difflib.unified_diff(
        base_lines, code_lines, n=n, lineterm=""
        ):
        if line.startswith(("--- ", "+++ ")):
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            out.append(line)
            base_pos = int(m.group(1))
            cand_pos = int(m.group(3))
            continue
        tag = line[0] if line and line[0] in "+- " else " "
        body = line[1:] if line else ""
        if tag == "-":
            out.append(f"-{base_pos}| {body}")
            base_pos += 1
        elif tag == "+":
            out.append(f"+ |{cand_pos} {body}")
            cand_pos += 1
        else:
            out.append(f" {base_pos}|{cand_pos} {body}")
            base_pos += 1
            cand_pos += 1
    return out
def _parse_continuation_answer(text: str | None) -> dict:
    """Parse the structured continuation analysis answer.
    Expected shape (see build_continuation_prompt):
    CAUSE: <the causal chain — which link failed>
    DECISION: CONTINUE: yes|no
    FIX: <when yes — the one defect the next attempt must fix>
    A legacy bare ``CONTINUE: yes/no`` first line is still accepted; its
    remaining lines become the cause. A missing or malformed DECISION
    line counts as no: an unparsable judgement must not spend a step.
    """
    out = {"cause": "", "fix": "", "continue": False}
    lines = (text or "").splitlines()
    remainder: list[str] = []
    for line in lines:
        stripped = line.strip()
        matched = False
        for key, field in (
            ("CAUSE:", "cause"),
            ("DECISION:", "decision"),
            ("FIX:", "fix"),
            ):
            if stripped.upper().startswith(key):
                out[field] = stripped[len(key):].strip()
                matched = True
                break
        if not matched and stripped:
            remainder.append(stripped)
    decision = (out.pop("decision", "") or "").upper()
    if not decision and lines:
        # legacy form: first line is the decision, rest is the cause
        first = lines[0].strip().upper()
        if first.startswith("CONTINUE:"):
            decision = first
            remainder = [
                l.strip() for l in lines[1:] if l.strip()
                ]
    if "CONTINUE: YES" in decision or decision.startswith(
        "CONTINUE: YES"
        ):
        out["continue"] = True
        if not out["cause"] and remainder:
            out["cause"] = " ".join(remainder)
            # No length caps: the FIX is the actionable blueprint for the next
            # generation attempt and must arrive whole. Both fields pass through
            # in full; a runaway answer is bounded by the model's own output
            # limit, not by the parser.
    return out
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
@dataclass
class _LoopContext:
    """State carried across the steps of one run() call.
    Only the run-loop's own working state lives here (the incumbent code
    and its time, the measurement cache, the reference line rendered per
    step); the agent's persistent bookkeeping stays on the agent, where
    the checkpoint and the resume replay already manage it.
    """
    current_code: str
    current_e2e: float
    measurement_cache: dict = field(default_factory=dict)
    reference_line: str = ""
    archive_evidence: dict | None = None
@dataclass
class NameStats:
    """Counters keyed by a strategy (or bottleneck) name.
    The same five counters are tracked for strategies and for
    bottlenecks; grouping them makes the parallel structure visible and
    lets the checkpoint serialize one object per side instead of ten
    hand-listed dicts.
    """
    attempts: dict = field(default_factory=dict)
    commits: dict = field(default_factory=dict)
    fails: dict = field(default_factory=dict)
    uncommitted: dict = field(default_factory=dict)
    streak_base: dict = field(default_factory=dict)
@dataclass
class ContinuationState:
    """The same-strategy regeneration decision.
    ``pending`` carries (choice, diagnosis) into the continuation step;
    ``rounds`` bounds how many consecutive continuation steps one
    strategy may take; ``analysis`` is the model's justification (the
    defect it named, CAUSE + FIX), handed to the next generate request
    as the key information.
    """
    pending: tuple | None = None
    rounds: int = 0
    analysis: str = ""
@dataclass
class StaleRoundsState:
    """The loop's own evidence that it is out of ideas.
    Consecutive rounds that looked from a new angle and still produced
    nothing faster; used for the stop decision. Reset by a commit.
    """
    count: int = 0
    diagnoses: set = field(default_factory=set)
@dataclass
class OutageState:
    """Consecutive shared-service failures on one step.
    Unlike a code defect, a dead service fails every operator, so a
    sustained outage aborts the whole run.
    """
    step: int | None = None
    count: int = 0
@dataclass
class FaultState:
    """Failure counters that gate the run, not the candidate."""
    direction: int = 0
    ncu: int = 0
    ncu_deterministic: int = 0
    outage: OutageState = field(default_factory=OutageState)
class KernelAgent:
    """Iterative knowledge-base-guided CUDA optimization agent (single shape)."""
    def __init__(
        self,
        agent_name: str,
        base_folder: Path,
        logger,
        model: str,
        gpu_model: str,
        gpu_sm: str,
        test_code_path: Path,
        init_code_path: Path,
        gpu_form_factor: str = "",
        *,
        knowledge: KnowledgeBase | None = None,
        chat: ChatModel | None = None,
        profiler: KernelProfiler | None = None,
        evaluator: KernelEvaluator | None = None,
        ):
        self.agent_name = agent_name
        self.base_folder = Path(base_folder)
        self.folder = self.base_folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.agent_logger = logger.bind(
            agent_name=self.agent_name, folder=str(self.folder)
            )
        self.model = model
        self.gpu_model = gpu_model
        self.gpu_sm = gpu_sm
        self.gpu_form_factor = gpu_form_factor
        self.test_code_path = Path(test_code_path)
        # Operator task directory name; identifies this run for resume and family lookup.
        self.operator_dir = self.test_code_path.parent.name
        candidate = self.test_code_path.parent / "ncu_driver.cpp"
        self.ncu_driver_path = candidate if candidate.exists() else None
        self._freeze_harness()
        self.test_code = self.test_code_path.read_text()
        self.init_code_path = Path(init_code_path)
        self.init_code = self.init_code_path.read_text()
        self.gpu_info = load_gpu_info(gpu_model, gpu_form_factor)
        # Measured time of an existing implementation of this operator, when
        # a reference table is configured; shown to the model as evidence.
        self.reference_ms = reference.load_reference_time(
            config.REFERENCE_TIMES_PATH, self.operator_dir
            )
        # Optional analytic roofline row, read once at startup. A bad file
        # or missing fields warns once and leaves the context unchanged.
        self.roofline_row = None
        roofline_path = getattr(config, "ROOFLINE_PATH", "")
        if roofline_path:
            try:
                self.roofline_row = roofline.load_roofline_row(
                    roofline_path, self.operator_dir
                )
            except roofline.RooflineError as exc:
                self.agent_logger.warning(
                    f"Roofline evidence skipped: {exc}"
                )
        self.knowledge = knowledge or KnowledgeBase.load()
        self.chat = chat or OpenAIChatModel(
            model, self.agent_logger, trace_dir=self.folder
            )
        self.profiler = profiler or KernelProfiler(self.agent_logger)
        self.evaluator = evaluator or KernelEvaluator(
            self.test_code_path, gpu_sm, self.agent_logger
            )
        self.num_iterations = config.NUM_ITERATIONS
        self.initial_e2e = None
        self.current_e2e = None
        self.version_count = 0
        self.step_count = 0
        # Stage-1 node metadata. Empty until restore or the first snapshot,
        # which derives the committed V* chain from versions.jsonl.
        self.nodes: list[dict] = []
        self.best_node_id: str | None = None
        self.best_e2e: float | None = None
        self.current_node_id: str | None = None
        self.monitor = selector.PlateauState(
            window=config.SEARCH_PLATEAU_WINDOW,
            noise_floor=config.SEARCH_PLATEAU_NOISE_FLOOR,
            min_steps_without_commit=config.SEARCH_PLATEAU_MIN_STEPS,
            )
        self.node_scopes: dict = {}
        self.large_step_count: int = 0
        self.p1_stale_steps: int = 0
        self.last_technique = None
        self.last_bottleneck = None
        # Grouped loop state (see the dataclasses above for what each
        # group means). Hot scalars (version_count, step_count, the e2e
        # pair) stay flat on the agent; everything that travels in
        # groups lives in one of these objects so the checkpoint
        # serializes a group, not a hand-listed field.
        self.techniques = NameStats()
        self.bottlenecks = NameStats()
        self.continuation = ContinuationState()
        self.stale = StaleRoundsState()
        self.faults = FaultState()
        # Diagnoses that have been worked through on the CURRENT code version
        # without producing a faster kernel. They stop being selectable so a
        # step moves to a different angle instead of repeating one that has
        # already run out; a commit empties this, because the new base may
        # make the same diagnosis productive again.
        self.stale_bottlenecks: set[str] = set()
        # The diagnosis already derived for a given code hash (see
        # _cacheable_diagnosis). Cleared whenever the code changes.
        self.diagnosis_cache: dict[str, object] = {}
        # State of the CURRENT code version; cleared on every commit, because
        # a new version is a new kernel with a new profile.
        self.tried_on_version: set[str] = set()
        # How often each entry produced a validated candidate on the current
        # version; an entry that keeps failing there is not offered again.
        self.version_attempts: dict[str, int] = {}
        # Validated attempts per entry since that entry's last commit and the
        # base each streak was measured on live in techniques.uncommitted /
        # techniques.streak_base; the docstring of NameStats and the commit
        # path explain the base-stamping rule.
        self.lessons: list[str] = []
        # Cross-version per-technique attempt history. Survives commits:
        # a new code version does not erase what a strategy has measured.
        self.attempts: dict[str, dict] = {}
        # Correct, uncommitted candidates kept as alternative starting points.
        self.backups: list[dict] = []
        # True when the driver cannot tell a correct kernel from an empty one.
        self.vacuous = False
        # Fixed for every GPU: 1.05x by default (config/env override for
        # experiments). No per-GPU calibration may change the commit gate.
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)
        self._harness_changed_warned = False
    def _freeze_harness(self) -> None:
        """Freeze the driver copy so every compile uses one harness version."""
        harness_dir = self.folder / "harness"
        harness_dir.mkdir(parents=True, exist_ok=True)
        source_driver = self.test_code_path
        frozen_driver = harness_dir / source_driver.name
        if source_driver.resolve() != frozen_driver.resolve():
            shutil.copyfile(source_driver, frozen_driver)
        source_ncu = self.ncu_driver_path
        frozen_ncu = None
        if source_ncu is not None:
            frozen_ncu = harness_dir / source_ncu.name
            if source_ncu.resolve() != frozen_ncu.resolve():
                shutil.copyfile(source_ncu, frozen_ncu)
        self.driver_source_path = source_driver
        self.ncu_driver_source_path = source_ncu
        self.test_code_path = frozen_driver
        self.ncu_driver_path = frozen_ncu
        self.driver_sha = _sha256_file(frozen_driver)
        self.ncu_driver_sha = (
            _sha256_file(frozen_ncu) if frozen_ncu is not None else None
            )
        (self.folder / "harness.json").write_text(
            json.dumps(
            {
            "frozen_at": artifacts.now_str(),
            "driver_source": str(source_driver),
            "ncu_driver_source": (
            str(source_ncu) if source_ncu is not None else None
            ),
            },
            indent=2,
            ),
            encoding="utf-8",
            )
    def _refresh_commit_gate(self) -> None:
        """Re-read the fixed config gate (default 1.05x).
        Tests and wrappers may change the config after construction; no GPU
        property enters this value.
        """
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)
    def _warn_if_harness_changed(self) -> None:
        """Warn once when the source harness changes during the run."""
        if self._harness_changed_warned:
            return
        changed = []
        sources = (
            ("driver.cpp", self.driver_source_path, self.driver_sha),
            ("ncu_driver.cpp", self.ncu_driver_source_path, self.ncu_driver_sha),
            )
        for label, source, frozen_sha in sources:
            if source is None:
                continue
            try:
                current_sha = _sha256_file(source)
            except OSError:
                changed.append(f"{label} is unreadable")
                continue
            if current_sha != frozen_sha:
                changed.append(label)
        if changed:
            self._harness_changed_warned = True
            self.agent_logger.warning(
                f"{', '.join(changed)} changed after the run started; the "
                "frozen copy under harness/ is still used for every compile."
                )
            # ------------------------------------------------------------------
    def _node_code_path(self, node_id: str | None) -> Path | None:
        """Resolve an existing node's code_path to a file, if present."""
        node = self._find_node(node_id)
        if not isinstance(node, dict):
            return None
        code_path = node.get("code_path")
        if not code_path:
            return None
        path = self._attempt_path(code_path)
        return path if path.exists() else None

    def _current_code_path(self) -> Path:
        selected = self._node_code_path(
            getattr(self, "current_node_id", None)
            )
        if selected is not None:
            return selected
        if self.version_count <= 0:
            return self.init_code_path
        return self.folder / f"V{self.version_count - 1}" / "init.cu"
    def _best_committed(self) -> tuple[int, float]:
        """The fastest committed version, not necessarily the last commit."""
        path = self.folder / "versions.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                ]
        except (OSError, ValueError):
            rows = []
        best = None
        for row in rows:
            e2e = row.get("e2e_ms")
            if e2e is None:
                continue
            if best is None or float(e2e) < best[1]:
                best = (int(row.get("version", 0)), float(e2e))
        if best is None:
            return (
                self.version_count - 1,
                self.current_e2e or self.initial_e2e,
                )
        return best
    def _output_best(self) -> tuple[int, float]:
        """Resolve the best committed version for final output.
        Prefer the persisted best pointer when it names a committed V{n}
        whose code file still exists; otherwise fall back to
        ``_best_committed()``.
        """
        node_id = getattr(self, "best_node_id", None)
        best_e2e = getattr(self, "best_e2e", None)
        if isinstance(node_id, str) and best_e2e is not None:
            match = re.fullmatch(r"V(0|[1-9][0-9]*)", node_id)
            if match is not None:
                version = int(match.group(1))
                best_file = self.folder / f"V{version}" / "init.cu"
                if best_file.is_file():
                    try:
                        return version, float(best_e2e)
                    except (TypeError, ValueError):
                        pass
        return self._best_committed()
    def _derive_nodes_from_versions(self) -> list[dict]:
        """Rebuild the committed single-chain node list from versions.jsonl."""
        path = self.folder / "versions.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                ]
        except (OSError, ValueError):
            rows = []
        by_version: dict[int, dict] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            version = row.get("version")
            if (
                isinstance(version, bool)
                or not isinstance(version, int)
                or version < 0
                ):
                continue
            by_version[version] = row
        nodes: list[dict] = []
        for version in sorted(by_version):
            row = by_version[version]
            step = row.get("step", 0)
            if isinstance(step, bool) or not isinstance(step, int):
                try:
                    step = int(step)
                except (TypeError, ValueError):
                    step = 0
            if version == 0:
                action = Action.seed()
                step = 0
            else:
                action = Action.small(
                    row.get("technique") or "unknown",
                    row.get("bottleneck") or "",
                    step,
                )
            code_path = f"V{version}/init.cu"
            file_path = self.folder / code_path
            status = "missing"
            code_sha256 = ""
            try:
                if file_path.exists():
                    code_sha256 = _sha256_file(file_path)
                    status = "committed"
            except OSError:
                status = "missing"
                code_sha256 = ""
            node = Node(
                node_id=f"V{version}",
                kind="committed",
                parent=None if version == 0 else f"V{version - 1}",
                action=action,
                step=step,
                e2e_ms=row.get("e2e_ms"),
                code_path=code_path,
                code_sha256=code_sha256,
                status=status,
                )
            nodes.append(node.to_dict())
        return nodes

    def _node_id_now(self) -> str | None:
        """The current working node id, for passive log annotations."""
        node_id = getattr(self, "current_node_id", None)
        if isinstance(node_id, str) and node_id:
            return node_id
        if self.version_count > 0:
            return f"V{self.version_count - 1}"
        return None

    def _find_node(self, node_id: str | None) -> dict | None:
        if not node_id:
            return None
        for node in getattr(self, "nodes", None) or []:
            if isinstance(node, dict) and node.get("node_id") == node_id:
                return node
        return None

    def _features_by_node(self) -> dict[str, dict]:
        """Feature map for available nodes, caching source scans on nodes."""
        features_by_node: dict[str, dict] = {}
        for node in getattr(self, "nodes", None) or []:
            if not isinstance(node, dict):
                continue
            node_id = node.get("node_id")
            if not node_id:
                continue
            if node.get("status") not in (
                "available",
                "committed",
                "archived",
            ):
                continue
            code_path = node.get("code_path")
            if not code_path:
                continue
            features = node.get("features")
            if not isinstance(features, dict):
                try:
                    code = self._attempt_path(code_path).read_text(
                        encoding="utf-8"
                    )
                except OSError:
                    continue
                features = mechanism.source_features(code)
                node["features"] = features
            features_by_node[node_id] = features
        return features_by_node

    def _archive_node_from_row(self, row: dict) -> dict | None:
        """Build a population node dict from one archive.jsonl row."""
        if not isinstance(row, dict):
            return None
        node_id = row.get("node_id")
        if not isinstance(node_id, str) or not node_id:
            return None
        code_path = row.get("code_path") or ""
        file_exists = bool(code_path) and self._attempt_path(
            code_path
        ).exists()
        code_sha256 = row.get("code_sha256") or ""
        if file_exists and not code_sha256:
            try:
                code_sha256 = _sha256_file(self._attempt_path(code_path))
            except OSError:
                code_sha256 = ""
        try:
            node = Node(
                node_id=node_id,
                kind="archive",
                parent=row.get("parent"),
                action=(
                    row.get("action")
                    if isinstance(row.get("action"), dict)
                    else None
                ),
                step=row.get("step") or 0,
                e2e_ms=row.get("e2e_ms"),
                code_path=code_path,
                code_sha256=code_sha256,
                status="archived" if file_exists else "missing",
                ).to_dict()
        except (TypeError, ValueError):
            return None
        features = row.get("features")
        node["features"] = dict(features) if isinstance(features, dict) else features
        node["speedup_vs_base"] = row.get("speedup_vs_base")
        node["speedup_vs_incumbent"] = row.get("speedup_vs_incumbent")
        node["speedup"] = row.get("speedup_vs_base")
        return node

    def _merge_archive_nodes(self) -> None:
        """Add archive.jsonl nodes to self.nodes without overwriting."""
        for row in artifacts.load_archive_nodes(self.folder):
            if not isinstance(row, dict):
                continue
            node_id = row.get("node_id")
            if not node_id or self._find_node(node_id) is not None:
                continue
            node = self._archive_node_from_row(row)
            if node is not None:
                self._upsert_node(node)

    def _node_scope_payload(self) -> dict:
        stale = getattr(self, "stale", None)
        stale_count = getattr(stale, "count", 0)
        stale_diagnoses = getattr(stale, "diagnoses", ())
        raw_large = getattr(self, "large_step_count", 0)
        if isinstance(raw_large, bool):
            large_count = 0
        else:
            try:
                large_count = max(0, int(raw_large or 0))
            except (TypeError, ValueError):
                large_count = 0
        return {
            "tried_on_version": sorted(
                getattr(self, "tried_on_version", ()) or ()
                ),
            "version_attempts": dict(
                getattr(self, "version_attempts", {}) or {}
                ),
            "stale_bottlenecks": sorted(
                getattr(self, "stale_bottlenecks", ()) or ()
                ),
            "lessons": list(getattr(self, "lessons", []) or []),
            "stale_rounds": {
                "count": int(stale_count or 0),
                "diagnoses": sorted(stale_diagnoses or ()),
            },
            "large_step_count": large_count,
        }

    def _scope_matches_live(self, scope) -> bool:
        """Compare a stored scope with live state, tolerating old fields."""
        if not isinstance(scope, dict):
            return False
        expected = self._node_scope_payload()

        def as_set(value):
            return (
                set(value)
                if isinstance(value, (list, tuple, set))
                else set()
                )

        def as_list(value):
            return list(value) if isinstance(value, (list, tuple)) else []

        attempts = scope.get("version_attempts")
        rounds = scope.get("stale_rounds")
        if not isinstance(rounds, dict):
            rounds = {}
        try:
            count = int(rounds.get("count") or 0)
        except (TypeError, ValueError):
            count = 0
        raw_large = scope.get("large_step_count")
        if isinstance(raw_large, bool):
            large_count = 0
        else:
            try:
                large_count = max(0, int(raw_large or 0))
            except (TypeError, ValueError):
                large_count = 0
        return (
            as_set(scope.get("tried_on_version"))
            == set(expected["tried_on_version"])
            and (
                dict(attempts)
                if isinstance(attempts, dict)
                else {}
            ) == expected["version_attempts"]
            and as_set(scope.get("stale_bottlenecks"))
            == set(expected["stale_bottlenecks"])
            and as_list(scope.get("lessons")) == expected["lessons"]
            and count == expected["stale_rounds"]["count"]
            and as_set(rounds.get("diagnoses"))
            == set(expected["stale_rounds"]["diagnoses"])
            and large_count == expected["large_step_count"]
        )

    def _store_node_scope(self, node_id: str | None = None) -> None:
        """Persist the live tried/stale/lessons state under one node."""
        node_id = (
            node_id
            or getattr(self, "current_node_id", None)
            or self._node_id_now()
            )
        if not node_id:
            return
        scopes = getattr(self, "node_scopes", None)
        if not isinstance(scopes, dict):
            scopes = {}
            self.node_scopes = scopes
        scopes[node_id] = self._node_scope_payload()

    def _load_node_scope(self, node_id: str | None) -> None:
        """Load live tried/stale/lessons state from a node scope.

        A missing scope or missing field starts empty; malformed values
        are tolerated so old checkpoints remain readable.
        """
        scopes = getattr(self, "node_scopes", None)
        scope = (
            scopes.get(node_id)
            if isinstance(scopes, dict) and node_id
            else None
            )
        if not isinstance(scope, dict):
            scope = {}
        tried = scope.get("tried_on_version")
        self.tried_on_version = (
            set(tried) if isinstance(tried, (list, tuple, set)) else set()
            )
        attempts = scope.get("version_attempts")
        self.version_attempts = (
            dict(attempts) if isinstance(attempts, dict) else {}
            )
        stale_bottlenecks = scope.get("stale_bottlenecks")
        self.stale_bottlenecks = (
            set(stale_bottlenecks)
            if isinstance(stale_bottlenecks, (list, tuple, set))
            else set()
            )
        lessons = scope.get("lessons")
        self.lessons = (
            list(lessons)
            if isinstance(lessons, (list, tuple))
            else []
            )
        rounds = scope.get("stale_rounds")
        if not isinstance(rounds, dict):
            rounds = {}
        try:
            count = int(rounds.get("count") or 0)
        except (TypeError, ValueError):
            count = 0
        diagnoses = rounds.get("diagnoses")
        self.stale.count = count
        self.stale.diagnoses = (
            set(diagnoses)
            if isinstance(diagnoses, (list, tuple, set))
            else set()
            )
        raw_large = scope.get("large_step_count")
        if isinstance(raw_large, bool):
            large_count = 0
        else:
            try:
                large_count = max(0, int(raw_large or 0))
            except (TypeError, ValueError):
                large_count = 0
        self.large_step_count = large_count

    def _switch_node_scope(
        self, old_id: str | None, new_id: str | None
    ) -> None:
        """Save the old base's live scope, load the new base's scope.

        A pending continuation analysis belongs to the old base and is not
        carried across a node switch.
        """
        if old_id:
            self._store_node_scope(old_id)
        self._load_node_scope(new_id)
        self.continuation.pending = None
        self.continuation.rounds = 0
        self.continuation.analysis = ""

    def _current_large_step_count(self) -> int:
        values: list[int] = []
        scopes = getattr(self, "node_scopes", None)
        node_id = (
            getattr(self, "current_node_id", None)
            or self._node_id_now()
            )
        if isinstance(scopes, dict) and node_id:
            scope = scopes.get(node_id)
            if isinstance(scope, dict):
                raw = scope.get("large_step_count")
                if not isinstance(raw, bool) and raw is not None:
                    try:
                        values.append(max(0, int(raw)))
                    except (TypeError, ValueError):
                        pass
        raw = getattr(self, "large_step_count", 0)
        if not isinstance(raw, bool):
            try:
                values.append(max(0, int(raw or 0)))
            except (TypeError, ValueError):
                pass
        return max(values) if values else 0

    def _large_step_allowed(self, diagnosis, measurement) -> bool:
        """Whether this candidate may use clean-slate large-step synthesis."""
        if not getattr(config, "SEARCH_LARGE_STEP_ENABLED", False):
            return False
        route = getattr(diagnosis, "route", None)
        route_value = getattr(route, "value", route)
        return selector.should_large_step(
            enabled=True,
            route=route_value,
            features_ok=getattr(measurement, "features_ok", False),
            features=getattr(measurement, "features", None),
            used_count=self._current_large_step_count(),
            max_per_node=getattr(
                config, "SEARCH_LARGE_STEP_MAX_PER_NODE", 1
            ),
        )

    def _note_large_step_generated(self, choice) -> None:
        """Record one clean-slate large-step generation for this node."""
        self.large_step_count = self._current_large_step_count() + 1
        self._store_node_scope()
        self.agent_logger.info(
            f"Step {self.step_count}: large-step clean-slate "
            f"synthesis for {choice.name} (no base code)"
        )

    def _bottleneck_priority_class(self, bottleneck: str | None) -> str:
        if not bottleneck:
            return "P2"
        try:
            value = self.knowledge.bottleneck(bottleneck).priority_class
        except Exception:
            return "P2"
        if value in ("P1", "P2", "P3"):
            return value
        return "P2"

    def _note_p1_stale_step(self, diagnosis, *, committed: bool) -> None:
        """Update p1_stale_steps: any commit resets; P1 no-commit adds one."""
        if committed:
            self.p1_stale_steps = 0
        elif (
            self._bottleneck_priority_class(
                getattr(diagnosis, "bottleneck", None)
            )
            == "P1"
        ):
            try:
                current = int(getattr(self, "p1_stale_steps", 0) or 0)
            except (TypeError, ValueError):
                current = 0
            self.p1_stale_steps = max(0, current) + 1

    def _ncu_degraded_stop_reason(self, ctx) -> str:
        """Early-stop reason when NCU failures and reference parity agree."""
        if not getattr(config, "NCU_DEGRADED_STOP", False):
            return ""
        return selection.attribution.ncu_degraded_stop_reason(
            ncu_failures=self.faults.ncu,
            reference_ms=self.reference_ms,
            current_e2e=ctx.current_e2e,
            stale_rounds=self.stale.count,
            failures=getattr(config, "NCU_DEGRADED_STOP_FAILURES", 5),
            stale_rounds_limit=getattr(
                config, "NCU_DEGRADED_STOP_STALE_ROUNDS", 1
            ),
        )

    def _record_degraded_ncu_stop(self, reason: str) -> str:
        """Record an NCU-degraded early stop in the run log."""
        self.agent_logger.info(
            f"Step {self.step_count}: stopping this operator: {reason}."
        )
        artifacts.append_jsonl(
            self.folder / "stops.jsonl",
            {
                "time": artifacts.now_str(),
                "step": self.step_count,
                "reason": reason,
            },
        )
        self._save_state(self.step_count + 1)
        return "stop"

    async def _cold_restart_gate(self, validation, *, context: str) -> bool:
        """Run the cold restart probe; only a False verdict blocks."""
        try:
            probe = await self.evaluator.cold_restart_probe(
                validation.binary_path
            )
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: cold restart probe ({context}) "
                f"could not run ({type(exc).__name__}: {exc}); continuing."
            )
            return True
        if probe is False:
            self.agent_logger.warning(
                f"Step {self.step_count}: {context} candidate rejected by "
                "the cold restart probe."
            )
            return False
        if probe is None:
            self.agent_logger.warning(
                f"Step {self.step_count}: cold restart probe ({context}) "
                "returned no verdict; continuing."
            )
        elif probe is True:
            self.agent_logger.info(
                f"Step {self.step_count}: cold restart probe ({context}) "
                "passed."
            )
        else:
            self.agent_logger.warning(
                f"Step {self.step_count}: cold restart probe ({context}) "
                "returned an invalid verdict; continuing."
            )
        return True

    def _record_node_reward(
        self,
        node_id: str | None,
        *,
        outcome: str,
        speedup: float | None = None,
    ) -> None:
        """Accumulate one graded reward into a node's stats (missing skips)."""
        node = self._find_node(node_id)
        if not isinstance(node, dict):
            return
        reward = selector.grade_reward(outcome=outcome, speedup=speedup)
        stats = node.get("stats")
        if not isinstance(stats, dict):
            stats = NodeStats().to_dict()
            node["stats"] = stats
        else:
            stats.setdefault("reward_sum", 0.0)
            stats.setdefault("reward_count", 0)
        raw_sum = stats.get("reward_sum")
        if isinstance(raw_sum, bool) or raw_sum is None:
            old_sum = 0.0
        else:
            try:
                old_sum = float(raw_sum)
            except (TypeError, ValueError):
                old_sum = 0.0
        raw_count = stats.get("reward_count")
        if isinstance(raw_count, bool) or raw_count is None:
            old_count = 0
        else:
            try:
                old_count = max(0, int(raw_count))
            except (TypeError, ValueError):
                old_count = 0
        stats["reward_sum"] = old_sum + reward
        stats["reward_count"] = old_count + 1

    def _monitor_begin_step(self, ctx) -> str | None:
        """Run the rule-based monitor/selector at the start of a step."""
        if not getattr(config, "SEARCH_MONITOR_ENABLED", False):
            return None
        step = self.step_count
        hold_steps = getattr(config, "SEARCH_FALLBACK_HOLD_STEPS", 0)
        hold_active = self.monitor.fallback_hold_active(step, hold_steps)
        chosen = None
        if hold_active:
            hold_node_id = self.monitor.fallback_node_id
            hold_node = self._find_node(hold_node_id)
            if (
                isinstance(hold_node, dict)
                and hold_node.get("status")
                in ("available", "committed", "archived")
                and bool(hold_node.get("code_path"))
                and self._node_code_path(hold_node_id) is not None
            ):
                mode = selector.MODE_FALLBACK
                self.monitor.mode = mode
                chosen = hold_node_id
            else:
                self.agent_logger.warning(
                    f"Step {step}: fallback hold node {hold_node_id} is "
                    "unavailable; falling back to normal monitor selection."
                    )
                self.monitor.fallback_node_id = None
                hold_active = False
        if not hold_active:
            plateau = self.monitor.is_plateau(step, self.best_e2e)
            if plateau:
                mode = selector.MODE_FALLBACK
            else:
                mode = (
                    selector.MODE_INITIAL
                    if self.version_count <= 1
                    else selector.MODE_CONTINUE
                    )
            if getattr(config, "SEARCH_UCB_ENABLED", False):
                chosen = selector.select_node_ucb(
                    nodes=self.nodes,
                    best_node_id=self.best_node_id,
                    current_node_id=self.current_node_id,
                    step=self.step_count,
                    explore_every=config.SEARCH_UCB_EXPLORE_EVERY,
                    c=config.SEARCH_UCB_C,
                )
            else:
                features_by_node = self._features_by_node()
                chosen = selector.select_node(
                    mode=mode,
                    current_node_id=self.current_node_id,
                    best_node_id=self.best_node_id,
                    nodes=self.nodes,
                    features_by_node=features_by_node,
                    feature_names=mechanism.FEATURES,
                    headroom_min_gap=config.SEARCH_HEADROOM_MIN_GAP,
                    max_slowdown=config.SEARCH_HEADROOM_MAX_SLOWDOWN,
                    )
            if mode == selector.MODE_FALLBACK:
                self.monitor.mark_fallback(step, chosen)
            else:
                self.monitor.mode = mode
        if chosen and chosen != self.current_node_id:
            node = self._find_node(chosen)
            code_path = node.get("code_path") if isinstance(node, dict) else None
            new_code = None
            new_e2e = None
            if isinstance(node, dict):
                raw_e2e = node.get("e2e_ms")
                if raw_e2e is not None and not isinstance(raw_e2e, bool):
                    try:
                        new_e2e = float(raw_e2e)
                    except (TypeError, ValueError):
                        new_e2e = None
            if code_path:
                path = self._attempt_path(code_path)
                try:
                    if path.exists():
                        new_code = path.read_text(encoding="utf-8")
                except OSError:
                    new_code = None
            if new_code is None or new_e2e is None:
                self.agent_logger.warning(
                    f"Step {step}: monitor {mode} could not switch base to "
                    f"{chosen}: missing code or e2e; keeping current base."
                    )
                return self.current_node_id
            old_node_id = self.current_node_id
            ctx.current_code = new_code
            ctx.current_e2e = new_e2e
            self.current_e2e = new_e2e
            self.current_node_id = chosen
            self._switch_node_scope(old_node_id, chosen)
            self.agent_logger.info(
                f"Step {step}: monitor {mode} switched base to {chosen} "
                f"(e2e={new_e2e:.6f} ms)"
                )
            return chosen
        return chosen

    def _upsert_node(self, node: dict) -> None:
        nodes = list(getattr(self, "nodes", None) or [])
        for index, existing in enumerate(nodes):
            if (
                isinstance(existing, dict)
                and existing.get("node_id") == node.get("node_id")
                ):
                nodes[index] = node
                break
        else:
            nodes.append(node)
        self.nodes = nodes

    def _node_record(
        self,
        node_id: str,
        *,
        parent: str | None,
        action: dict,
        step: int,
        e2e_ms: float | None,
        code_path: str,
        stats: dict | None = None,
    ) -> dict:
        status = "missing"
        code_sha256 = ""
        path = self.folder / code_path
        try:
            if path.exists():
                code_sha256 = _sha256_file(path)
                status = "committed"
        except OSError:
            pass
        return Node(
            node_id=node_id,
            kind="committed",
            parent=parent,
            action=action,
            step=step,
            e2e_ms=e2e_ms,
            code_path=code_path,
            code_sha256=code_sha256,
            status=status,
            stats=stats if isinstance(stats, NodeStats) else (
                NodeStats.from_dict(stats) if stats is not None else NodeStats()
            ),
            ).to_dict()

    def _node_stats_for_update(self, node_id: str | None):
        node = self._find_node(node_id)
        if node is None:
            return None, None
        stats = node.get("stats")
        if not isinstance(stats, dict):
            stats = NodeStats().to_dict()
            node["stats"] = stats
        for key, value in NodeStats().to_dict().items():
            stats.setdefault(key, value)
        if not isinstance(stats.get("by_action"), dict):
            stats["by_action"] = {}
        return node, stats

    def _note_node_attempt(
        self,
        node_id: str | None,
        strategy: str | None,
        step: int,
        speedup: float | None = None,
    ) -> None:
        """Passively count one validated child attempt on a node."""
        node, stats = self._node_stats_for_update(node_id)
        if node is None:
            return
        stats["attempts"] = int(stats.get("attempts") or 0) + 1
        stats["valid"] = int(stats.get("valid") or 0) + 1
        stats["last_attempt_step"] = step
        if speedup is not None and (
            stats.get("best_child_speedup") is None
            or speedup > stats["best_child_speedup"]
            ):
            stats["best_child_speedup"] = speedup
        by_action = stats["by_action"]
        if strategy:
            entry = by_action.get(strategy)
            if not isinstance(entry, dict):
                entry = ActionStats().to_dict()
                by_action[strategy] = entry
            else:
                for key, value in ActionStats().to_dict().items():
                    entry.setdefault(key, value)
            entry["attempts"] = int(entry.get("attempts") or 0) + 1
            entry["valid"] = int(entry.get("valid") or 0) + 1
            if speedup is not None and (
                entry.get("best_speedup") is None
                or speedup > entry["best_speedup"]
                ):
                entry["best_speedup"] = speedup

    def _note_node_commit(
        self,
        node_id: str | None,
        strategy: str | None,
        step: int,
    ) -> None:
        """Passively record a child commit on a node."""
        node, stats = self._node_stats_for_update(node_id)
        if node is None:
            return
        stats["commits"] = int(stats.get("commits") or 0) + 1
        stats["last_commit_step"] = step
        by_action = stats["by_action"]
        if strategy:
            entry = by_action.get(strategy)
            if not isinstance(entry, dict):
                entry = ActionStats().to_dict()
                by_action[strategy] = entry
            else:
                for key, value in ActionStats().to_dict().items():
                    entry.setdefault(key, value)
            entry["commits"] = int(entry.get("commits") or 0) + 1

    def _archive_evidence(self, choice, validation) -> dict | None:
        """Lightweight SASS presence evidence for archive admission.

        Called from ``_candidate_phase`` while the candidate binary still
        exists.  It performs no NCU profile, no LLM call, and no candidate
        observation; failures degrade to no evidence (the candidate is not
        archived) without affecting the step.
        """
        try:
            expected = mechanism.expected_features(choice.name)
            specs = mechanism.witness_specs(choice.name)
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: archive mechanism map unavailable "
                f"({type(exc).__name__}: {exc}); skipping."
                )
            return None
        try:
            report = mechanism.detect(
                validation.binary_path,
                expected=expected,
                expected_specs=specs,
                )
            features = dict(report.features)
            if report.sass_ok:
                features = mechanism.confirm_features(
                    features,
                    mechanism.source_features(validation.code),
                    )
            if specs is not None:
                present = mechanism.presence_from_specs(
                    specs,
                    features,
                    counts=None,
                    base_counts=None,
                    )
            elif report.expected:
                present = bool(
                    all(features.get(name) for name in report.expected)
                    )
            else:
                present = None
            return {
                "mechanism_present": present,
                "mechanism_delivered": report.delivered,
                "expected_mechanism": list(report.expected),
                "features": features,
                }
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: archive mechanism detection failed "
                f"({type(exc).__name__}: {exc}); skipping archive evidence."
                )
            return None

    def _maybe_archive_candidate(
        self,
        *,
        choice,
        diagnosis,
        validation,
        record,
        evidence,
        base_node_id,
        decision_baseline,
        ctx,
        speedup,
        ) -> None:
        """Optionally record a correct, uncommitted candidate in archive.jsonl.

        Strictly side-channel: never mutates backups, the incumbent, best,
        continuation, stale/tried state, or the decision result.  Any error
        is logged as a warning and swallowed.
        """
        if not getattr(config, "SEARCH_ARCHIVE_ENABLED", False):
            return
        try:
            if evidence is None:
                return
            if evidence.get("mechanism_present") is not True:
                return
            if bool(getattr(validation, "vacuous", False)):
                return
            existing = artifacts.load_archive_nodes(self.folder)
            code_sha256 = hashlib.sha256(
                validation.code.encode("utf-8")
                ).hexdigest()
            if any(
                isinstance(row, dict)
                and row.get("code_sha256") == code_sha256
                for row in existing
                ):
                return
            max_archives = max(
                0, int(getattr(config, "SEARCH_ARCHIVE_MAX", 50))
                )
            if max_archives > 0 and len(existing) >= max_archives:
                self.agent_logger.info(
                    f"Step {self.step_count}: archive limit "
                    f"{max_archives} reached; skipping archive candidate."
                    )
                return
            used_ids = {
                row.get("node_id")
                for row in existing
                if isinstance(row, dict) and row.get("node_id")
                }
            seq = 0
            while True:
                node_id = archive_node_id(self.step_count, seq)
                if node_id not in used_ids:
                    break
                seq += 1
            code_path = artifacts.save_archive_code(
                self.folder, node_id, validation.code
                )
            speedup_vs_base = None
            if isinstance(record, dict):
                speedup_vs_base = record.get("speedup_vs_base")
            if speedup_vs_base is None:
                speedup_vs_base = speedup
            incumbent_e2e = getattr(ctx, "current_e2e", None)
            speedup_vs_incumbent = (
                incumbent_e2e / validation.e2e_ms
                if incumbent_e2e is not None and validation.e2e_ms > 0
                else None
                )
            source_review = (
                record.get("source_review")
                if isinstance(record, dict)
                else None
                )
            profile_path = (
                record.get("profile_path")
                if isinstance(record, dict)
                else None
                )
            payload = {
                "node_id": node_id,
                "parent": base_node_id,
                "action": {
                    "kind": "small",
                    "strategy": choice.name,
                    "bottleneck": diagnosis.bottleneck,
                    "step": self.step_count,
                    },
                "step": self.step_count,
                "e2e_ms": validation.e2e_ms,
                "speedup_vs_base": speedup_vs_base,
                "speedup_vs_incumbent": speedup_vs_incumbent,
                "code_path": code_path,
                "code_sha256": code_sha256,
                "mechanism_present": bool(evidence.get("mechanism_present")),
                "mechanism_delivered": evidence.get("mechanism_delivered"),
                "expected_mechanism": evidence.get("expected_mechanism") or [],
                "features": evidence.get("features") or {},
                "source_review": source_review,
                "validation": {
                    "correct": True,
                    "vacuous": bool(getattr(validation, "vacuous", False)),
                    },
                "profile_path": profile_path,
                }
            row = artifacts.append_archive_node(self.folder, payload)
            node = self._archive_node_from_row(row)
            if (
                node is not None
                and self._find_node(node["node_id"]) is None
            ):
                self._upsert_node(node)
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: archive capture failed "
                f"({type(exc).__name__}: {exc}); candidate decision unchanged."
                )

    def _archive_sample_candidate(
        self,
        *,
        sample_index: int,
        choice,
        diagnosis,
        validation,
        base_node_id,
        base_e2e,
    ) -> None:
        """Archive one non-selected valid K-sample candidate as a node."""
        if not (
            getattr(config, "SEARCH_ARCHIVE_ENABLED", False)
            and getattr(config, "SEARCH_SAMPLE_ARCHIVE", False)
        ):
            return
        try:
            if (
                getattr(validation, "vacuous", False)
                or getattr(self, "vacuous", False)
            ):
                return
            code = validation.code or ""
            code_sha256 = hashlib.sha256(
                code.encode("utf-8")
            ).hexdigest()
            existing = artifacts.load_archive_nodes(self.folder)
            if any(
                isinstance(row, dict)
                and row.get("code_sha256") == code_sha256
                for row in existing
            ):
                return
            if any(
                isinstance(node, dict)
                and node.get("code_sha256") == code_sha256
                for node in (getattr(self, "nodes", None) or [])
            ):
                return
            max_archives = max(
                0, int(getattr(config, "SEARCH_ARCHIVE_MAX", 50))
            )
            if max_archives > 0 and len(existing) >= max_archives:
                return
            evidence = self._archive_evidence(choice, validation)
            if (
                not isinstance(evidence, dict)
                or evidence.get("mechanism_present") is not True
            ):
                return
            used_ids = {
                row.get("node_id")
                for row in existing
                if isinstance(row, dict) and row.get("node_id")
            }
            seq = 0
            while True:
                node_id = archive_node_id(self.step_count, seq)
                if node_id not in used_ids:
                    break
                seq += 1
            code_path = artifacts.save_archive_code(
                self.folder, node_id, code
            )
            speedup_vs_base = (
                base_e2e / validation.e2e_ms
                if base_e2e is not None and validation.e2e_ms > 0
                else None
            )
            payload = {
                "node_id": node_id,
                "parent": base_node_id,
                "action": {
                    "kind": "small",
                    "strategy": choice.name,
                    "bottleneck": diagnosis.bottleneck,
                    "step": self.step_count,
                },
                "step": self.step_count,
                "e2e_ms": validation.e2e_ms,
                "speedup_vs_base": speedup_vs_base,
                "speedup_vs_incumbent": speedup_vs_base,
                "code_path": code_path,
                "code_sha256": code_sha256,
                "mechanism_present": True,
                "mechanism_delivered": evidence.get(
                    "mechanism_delivered"
                ),
                "expected_mechanism": (
                    evidence.get("expected_mechanism") or []
                ),
                "features": evidence.get("features") or {},
                "source_review": None,
                "validation": {"correct": True, "vacuous": False},
                "profile_path": None,
            }
            row = artifacts.append_archive_node(self.folder, payload)
            node = self._archive_node_from_row(row)
            if node is not None and self._find_node(node["node_id"]) is None:
                self._upsert_node(node)
                self.agent_logger.info(
                    f"Step {self.step_count}: archived non-selected sample "
                    f"{sample_index} as {node_id} "
                    f"(e2e={validation.e2e_ms:.6f} ms)"
                )
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: sample archive failed "
                f"({type(exc).__name__}: {exc}); continuing."
            )

    def _snapshot(self, next_step: int) -> RunState:
        current_e2e = (
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
            )
        pending_choice = None
        pending_diagnosis = None
        if self.continuation.pending is not None:
            pending_choice, pending_diagnosis = self.continuation.pending
        derived_nodes = self._derive_nodes_from_versions()
        existing_nodes = list(getattr(self, "nodes", None) or [])
        if existing_nodes:
            nodes = [
                node.to_dict() if hasattr(node, "to_dict") else node
                for node in existing_nodes
                ]
            existing_ids = {
                node.get("node_id")
                for node in nodes
                if isinstance(node, dict)
                }
            derived_ids = {
                node.get("node_id")
                for node in derived_nodes
                if isinstance(node, dict)
                }
            # A restored single-chain population may predate commits made
            # after resume: append any committed nodes derived from the new
            # versions rows.  An explicit unrelated population is kept as-is.
            if existing_ids and existing_ids <= derived_ids:
                for node in derived_nodes:
                    if node.get("node_id") not in existing_ids:
                        nodes.append(node)
        else:
            nodes = derived_nodes
        self.nodes = nodes
        best_version, best_e2e = self._best_committed()
        best_node_id = f"V{best_version}" if best_version >= 0 else None
        persisted_id = getattr(self, "best_node_id", None)
        persisted_e2e = getattr(self, "best_e2e", None)
        if (
            isinstance(persisted_id, str)
            and persisted_e2e is not None
            and re.fullmatch(r"V(0|[1-9][0-9]*)", persisted_id)
        ):
            try:
                persisted_e2e = float(persisted_e2e)
            except (TypeError, ValueError):
                persisted_e2e = None
            if persisted_e2e is not None and (
                best_node_id is None
                or best_e2e is None
                or persisted_e2e <= best_e2e
            ):
                best_node_id = persisted_id
                best_e2e = persisted_e2e
        fallback_current = (
            f"V{self.version_count - 1}"
            if self.version_count > 0
            else None
            )
        current_node_id = fallback_current
        stored_current = getattr(self, "current_node_id", None)
        if isinstance(stored_current, str) and stored_current:
            stored_node = self._find_node(stored_current)
            if isinstance(stored_node, dict):
                matches_e2e = False
                stored_e2e = stored_node.get("e2e_ms")
                if stored_e2e is not None and current_e2e is not None:
                    try:
                        matches_e2e = (
                            abs(float(stored_e2e) - float(current_e2e))
                            <= 1e-9
                        )
                    except (TypeError, ValueError):
                        matches_e2e = False
                if (
                    getattr(self, "_resumed", False)
                    or getattr(config, "SEARCH_MONITOR_ENABLED", False)
                    or matches_e2e
                    or stored_current == fallback_current
                ):
                    current_node_id = stored_current
        self.best_node_id = best_node_id
        self.best_e2e = best_e2e
        self.current_node_id = current_node_id
        scopes_map = getattr(self, "node_scopes", None)
        if not isinstance(scopes_map, dict):
            scopes_map = {}
            self.node_scopes = scopes_map
        stale = getattr(self, "stale", None)
        live_scope_nonempty = bool(
            getattr(self, "tried_on_version", None)
            or getattr(self, "version_attempts", None)
            or getattr(self, "stale_bottlenecks", None)
            or getattr(self, "lessons", None)
            or self._current_large_step_count()
            or (
                stale is not None
                and (
                    getattr(stale, "count", 0)
                    or getattr(stale, "diagnoses", None)
                )
            )
        )
        if live_scope_nonempty:
            if not self._scope_matches_live(scopes_map.get(current_node_id)):
                self._store_node_scope()
        elif current_node_id not in scopes_map and (
            scopes_map or not getattr(self, "_resumed", False)
        ):
            # Keep an explicit empty entry for the active node, but do not
            # create one for an old checkpoint that had no node scopes.
            self._store_node_scope()
        monitor = getattr(self, "monitor", None)
        monitor_payload = (
            monitor.to_dict()
            if hasattr(monitor, "to_dict")
            else (dict(monitor) if isinstance(monitor, dict) else {})
            )
        scopes = getattr(self, "node_scopes", None)
        node_scopes_payload = (
            dict(scopes) if isinstance(scopes, dict) else {}
            )
        return RunState(
            schema=1,
            operator_dir=self.operator_dir,
            gpu_sm=self.gpu_sm,
            driver_sha=self.driver_sha,
            ncu_driver_sha=self.ncu_driver_sha,
            seed_sha=_sha256_file(self.init_code_path),
            num_iterations=self.num_iterations,
            commit_gate=float(self.commit_gate),
            next_step=next_step,
            version_count=self.version_count,
            current_code_sha=_sha256_file(self._current_code_path()),
            current_e2e=float(current_e2e),
            initial_e2e=float(self.initial_e2e),
            vacuous=bool(self.vacuous),
            ncu_failures=self.faults.ncu,
            ncu_deterministic_failures=self.faults.ncu_deterministic,
            attempts=dict(self.attempts),
            backups=list(self.backups),
            stale_bottlenecks=sorted(self.stale_bottlenecks),
            # The continuation is scheduled at the end of a step and
            # consumed at the start of the next — the checkpoint written
            # in between must carry it, or the LLM call that decided it
            # is paid for and then dropped on a resume.
            continuation={
            "pending": (
            [
            pending_choice.name,
            pending_choice.kind,
            pending_choice.reason,
            pending_choice.generation_excerpt,
            pending_choice.fallback,
            pending_diagnosis.bottleneck,
            ]
            if self.continuation.pending is not None
            else None
            ),
            "rounds": self.continuation.rounds,
            "analysis": self.continuation.analysis,
            },
            stale_rounds=self.stale.count,
            stale_round_diagnoses=sorted(self.stale.diagnoses),
            nodes=nodes,
            best_node_id=best_node_id,
            best_e2e=best_e2e,
            current_node_id=current_node_id,
            monitor=monitor_payload,
            node_scopes=node_scopes_payload,
            p1_stale_steps=int(
                getattr(self, "p1_stale_steps", 0) or 0
            ),
            )
    def _attempt_record(self, name: str) -> dict:
        return self.attempts.setdefault(
            name,
            {
            "attempts": 0,
            "commits": 0,
            "best_speedup": None,
            "best_step": None,
            "best_version": None,
            "last_speedup": None,
            "last_step": None,
            "last_kind": None,
            "last_code_path": None,
            "last_base_path": None,
            "last_code_step": None,
            "last_code_speedup": None,
            "last_code_kind": None,
            },
            )
    def _record_attempt(
        self,
        name: str,
        *,
        kind: str,
        speedup: float | None = None,
        committed: bool = False,
        version: int | None = None,
        ) -> None:
        """Update the cross-version record for one judged attempt."""
        record = self._attempt_record(name)
        record["attempts"] += 1
        record["last_speedup"] = speedup
        record["last_step"] = self.step_count
        record["last_kind"] = kind
        # best is the best MEASURED result, independent of the commit gate.
        # An uncommitted attempt has no version, so best_version stays None.
        if speedup is not None and (
            record["best_speedup"] is None
            or speedup > record["best_speedup"]
            ):
            record["best_speedup"] = speedup
            record["best_step"] = self.step_count
            record["best_version"] = version if committed else None
        if not committed:
            return
        record["commits"] += 1
    def _attempt_context(self, name: str) -> str:
        """Up to four lines of cross-version history for the generator."""
        record = self.attempts.get(name)
        if not record:
            return ""
        best = record.get("best_speedup")
        last = record.get("last_speedup")
        attempts = record.get("attempts", 0)
        commits = record.get("commits", 0)
        lines: list[str] = []
        if best is not None:
            version = record.get("best_version")
            version_text = (
                f" (version V{version})" if version is not None else ""
                )
            lines.append(
                f"best so far: {best:.3f}x at step "
                f"{record.get('best_step')}{version_text}"
                )
        if record.get("last_kind") is not None:
            step = record.get("last_step")
            if last is not None:
                lines.append(
                    f"last attempt: {last:.3f}x at step {step}, "
                    f"outcome {record['last_kind']}"
                    )
            else:
                lines.append(
                    f"last attempt: at step {step}, "
                    f"outcome {record['last_kind']}"
                    )
        lines.append(f"attempts: {attempts}, commits: {commits}")
        if best is not None and last is not None and best > 0:
            diff = abs(best - last) / best * 100
            if diff > 10:
                lines.append(
                    "hint: the best attempt differs from the last one by "
                    f"{diff:.0f}% - prefer building on the best direction "
                    "rather than rewriting"
                    )
        return "\n".join(lines[:4])
    def _exploration_tried_names(self) -> set[str]:
        """Techniques already tried on the current exploration base node."""
        base = getattr(self, "current_node_id", None)
        best = getattr(self, "best_node_id", None)
        if not base or not best or base == best:
            return set()
        names: set[str] = set()
        live_tried = getattr(self, "tried_on_version", None)
        if isinstance(live_tried, (list, tuple, set)):
            names.update(str(name) for name in live_tried if name)
        live_attempts = getattr(self, "version_attempts", None)
        if isinstance(live_attempts, dict):
            names.update(str(name) for name in live_attempts if name)
        scopes = getattr(self, "node_scopes", None)
        scope = scopes.get(base) if isinstance(scopes, dict) else None
        if isinstance(scope, dict):
            tried = scope.get("tried_on_version")
            if isinstance(tried, (list, tuple, set)):
                names.update(str(name) for name in tried if name)
            attempts = scope.get("version_attempts")
            if isinstance(attempts, dict):
                names.update(str(name) for name in attempts if name)
        return names

    def _rotate_exhausted(self, diagnosis, exhausted: dict) -> dict:
        """Merge the exploration base's tried techniques into exhausted."""
        tried = self._exploration_tried_names()
        if not tried:
            return exhausted
        operator_type = ""
        if getattr(config, "OPERATOR_TYPE_FILTER", False):
            operator_type = (
                selection.operator_type_hint(self.test_code)
                or diagnosis.operator_type
                or ""
            )
        techniques, combinations = selection.menu_entries(
            self.knowledge,
            diagnosis.bottleneck,
            self.gpu_sm,
            operator_type=operator_type,
        )
        menu_names = {item.name for item in techniques} | {
            item.name for item in combinations
        }
        if not menu_names:
            return exhausted
        added = sorted(name for name in tried if name in menu_names)
        if not added:
            return exhausted
        merged = dict(exhausted)
        for name in added:
            merged.setdefault(name, 1)
        if all(name in merged for name in menu_names):
            self.agent_logger.warning(
                f"Step {self.step_count}: exploration base "
                f"{self.current_node_id} has tried every technique in the "
                f"{diagnosis.bottleneck} menu; not rotating."
            )
            return exhausted
        self.agent_logger.info(
            f"Step {self.step_count}: exploration base "
            f"{self.current_node_id} rotates away from tried techniques: "
            f"{', '.join(added)}"
        )
        return merged

    def _exhausted_entries(self) -> dict:
        """Entries not worth offering on the CURRENT code version any more.
        Both limits are scoped to the version the streak was measured on.
        A strategy is not ruled out by the operator: the same change that
        did nothing on a scalar kernel can pay off once the base carries
        vectorized loads or a shared-memory tile, so evidence gathered
        against a different base does not apply and the entry is offered
        again. ``MAX_ATTEMPTS_PER_VERSION`` bounds attempts on one version;
        ``MAX_ATTEMPTS_WITHOUT_COMMIT`` bounds how long a single entry may
        keep failing there across repairs and re-selections.
        """
        exhausted: dict[str, int] = {}
        version_limit = config.MAX_ATTEMPTS_PER_VERSION
        if version_limit > 0:
            for name, count in self.version_attempts.items():
                if count >= version_limit:
                    exhausted[name] = count
        operator_limit = config.MAX_ATTEMPTS_WITHOUT_COMMIT
        if operator_limit > 0:
            for name, count in self.techniques.uncommitted.items():
                measured_on = self.techniques.streak_base.get(name)
                if measured_on != self.version_count:
                    continue
                if count >= operator_limit:
                    exhausted[name] = max(exhausted.get(name, 0), count)
        return dict(sorted(exhausted.items()))
    def _count_stale_round(self, bottleneck: str) -> None:
        """Record that one angle has been worked through without a result.
        A "round" is one diagnosis retired on this base. The first round on
        a fresh base says nothing — an operator is expected to use up its
        first angle. It is the SECOND and THIRD distinct angles producing
        nothing faster that say the kernel is out of reach of what this loop
        can do, which is the stop signal used when the profile carries no
        speed-of-light metric.
        """
        if bottleneck in self.stale.diagnoses:
            return
        self.stale.diagnoses.add(bottleneck)
        self.stale.count = len(self.stale.diagnoses)
    def _reset_stale_rounds(self) -> None:
        self.stale.count = 0
        self.stale.diagnoses = set()
    def _stale_bottlenecks(self) -> frozenset:
        """Diagnoses the model may not select on this code version again.
        A diagnosis is stale once it has been worked through here: its menu
        ran out, it produced ``MAX_ATTEMPTS_PER_BOTTLENECK`` candidates
        without a commit, or its strategy's mechanism reached the code and
        no metric under it moved. Keeping it selectable would only reproduce
        work already done — the same NCU evidence re-diagnoses to the same
        bottleneck, and the same menu has nothing left to offer.
        """
        return frozenset(self.stale_bottlenecks)
    def _backup_profile_summary(self, backup: dict) -> str:
        stored = backup.get("profile_path")
        if not stored:
            return ""
        try:
            payload = json.loads(
                (self.folder / stored).read_text(encoding="utf-8")
                )
        except (OSError, ValueError):
            return ""
        return payload.get("ncu_summary", "")
    def _step_base(self, choice, current_code: str, current_e2e: float) -> dict:
        """The code this attempt starts from: the incumbent or a backup."""
        current_node_id = getattr(self, "current_node_id", None)
        selected_path = self._node_code_path(current_node_id)
        incumbent_path = (
            selected_path
            if selected_path is not None
            else self._incumbent_path()
            )
        base = {
            "code": current_code,
            "e2e_ms": current_e2e,
            "id": current_node_id or (
            f"V{self.version_count - 1}"
            if self.version_count > 0
            else "seed"
            ),
            "path": incumbent_path,
            "profile_summary": "",
            "backup": None,
            }
        if not getattr(config, "BACKUP_BASE", False) or not self.backups:
            return base
        expected = mechanism.expected_features(choice.name)
        if not expected:
            return base
        incumbent_features = mechanism.source_features(current_code)
        missing = [
            feature
            for feature in expected
            if not incumbent_features.get(feature)
            ]
        if not missing:
            return base
        for backup in sorted(self.backups, key=lambda item: item["e2e_ms"]):
            features = backup.get("features") or {}
            if not all(features.get(feature) for feature in expected):
                continue
            stored = backup.get("code_path")
            if not stored:
                continue
            path = self._attempt_path(stored)
            if not path.exists():
                continue
            self.agent_logger.info(
                f"Step {self.step_count}: starting from backup "
                f"{backup.get('source')} ({backup['e2e_ms']:.6f} ms) "
                f"because the incumbent lacks {', '.join(missing)}"
                )
            return {
                "code": path.read_text(encoding="utf-8"),
                "e2e_ms": float(backup["e2e_ms"]),
                "id": backup.get("source") or "backup",
                "path": path,
                "profile_summary": self._backup_profile_summary(backup),
                "backup": backup,
                }
        return base
    def _keep_backup(
        self, choice, validation, current_code: str, current_e2e: float, record
        ) -> None:
        """Keep a close, structurally different correct candidate as a base."""
        if not getattr(config, "BACKUP_BASE", False) or current_e2e <= 0:
            return
        if validation.e2e_ms > current_e2e / config.BACKUP_MIN_SHARE:
            return
        candidate_features = mechanism.source_features(validation.code)
        incumbent_features = mechanism.source_features(current_code)
        if not any(
            candidate_features[feature] and not incumbent_features[feature]
            for feature in mechanism.FEATURES
            ):
            return
        code_path = artifacts.save_attempt_code(
            self.folder,
            self.step_count,
            f"backup_{choice.name}",
            validation.code,
            )
        self.backups.append(
            {
            "code_path": code_path,
            "e2e_ms": validation.e2e_ms,
            "features": candidate_features,
            "source": f"step{self.step_count}_{choice.name}",
            "step": self.step_count,
            "profile_path": (record or {}).get("profile_path"),
            }
            )
        self.backups.sort(key=lambda item: item["e2e_ms"])
        del self.backups[config.BACKUP_LIMIT:]
        self.agent_logger.info(
            f"Step {self.step_count}: kept backup {self.backups[0]['source']} "
            f"({validation.e2e_ms:.6f} ms, "
            f"{config.BACKUP_LIMIT} max)"
            )
    def _prune_backups(self, incumbent_code: str, incumbent_e2e: float) -> None:
        """Keep backups that still add a mechanism and are close enough.
        A commit replaces the starting point. A backup from the old version
        remains usable only if the new incumbent still lacks one of its
        features and its time is within BACKUP_KEEP_SHARE of the new
        incumbent. Otherwise the old backups are discarded.
        """
        if (
            not getattr(config, "BACKUP_BASE", False)
            or incumbent_e2e <= 0
            ):
            self.backups.clear()
            return
        incumbent_features = mechanism.source_features(incumbent_code)
        keep_share = getattr(config, "BACKUP_KEEP_SHARE", 1.2)
        kept = []
        for backup in self.backups:
            features = backup.get("features") or {}
            adds_feature = any(
                features.get(feature) and not incumbent_features[feature]
                for feature in mechanism.FEATURES
                )
            if not adds_feature:
                continue
            if float(backup.get("e2e_ms", 0)) > incumbent_e2e * keep_share:
                continue
            kept.append(backup)
        kept.sort(key=lambda item: item["e2e_ms"])
        self.backups = kept[: config.BACKUP_LIMIT]
        if self.backups:
            self.agent_logger.info(
                f"Step {self.step_count}: kept {len(self.backups)} "
                "backup(s) across the commit"
                )
    def _incumbent_path(self) -> Path:
        """The versioned file holding the code the next attempt starts from."""
        if self.version_count > 0:
            return self.folder / f"V{self.version_count - 1}" / "init.cu"
        return self.init_code_path
    def _attempt_path(self, stored: str) -> Path:
        path = Path(stored)
        return path if path.is_absolute() else self.folder / path
    def _relative_attempt_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.folder))
        except ValueError:
            return str(path)
    def _save_attempt_snapshot(
        self, name: str, code: str, base_path: Path
        ) -> None:
        record = self._attempt_record(name)
        record["last_code_path"] = artifacts.save_attempt_code(
            self.folder, self.step_count, name, code
            )
        record["last_base_path"] = self._relative_attempt_path(base_path)
        record["last_code_step"] = record.get("last_step")
        record["last_code_speedup"] = record.get("last_speedup")
        record["last_code_kind"] = record.get("last_kind")
    def _attempt_was_close(self, name: str):
        """Whether the last attempt with a technique came near to beating its base.
        None when no attempt of that technique has a measurement.
        """
        record = self.attempts.get(name) or {}
        speedup = record.get("last_code_speedup")
        if speedup is None:
            return None
        return speedup >= PREVIOUS_DIFF_MIN_SPEEDUP
    def _attempt_diff(self, name: str) -> str:
        """The last validated attempt with this technique, against its base.
        The diff is shown only when that attempt came close to the version
        it had to beat. A change that measured much slower is reported as a
        number without its diff: showing it would invite the model to build
        on a change that already failed.
        """
        record = self.attempts.get(name) or {}
        speedup = record.get("last_code_speedup")
        speedup_text = f"{speedup:.3f}" if speedup is not None else "n/a"
        text = (
            f"last attempt: step {record.get('last_code_step')}, "
            f"{speedup_text}x, {record.get('last_code_kind')}"
            )
        if speedup is not None and speedup < PREVIOUS_DIFF_MIN_SPEEDUP:
            return text + ". That change made the kernel much slower."
        code_path = record.get("last_code_path")
        base_path = record.get("last_base_path")
        if not code_path or not base_path:
            return ""
        code_file = self._attempt_path(code_path)
        base_file = self._attempt_path(base_path)
        if not code_file.exists() or not base_file.exists():
            return ""
        base_lines = base_file.read_text(encoding="utf-8").splitlines()
        code_lines = code_file.read_text(encoding="utf-8").splitlines()
        diff = [
            line
            for line in _numbered_unified_diff(
            base_lines, code_lines, n=2
            )
            if not line.startswith(("--- ", "+++ "))
            ]
        shown: list[str] = []
        chars = 0
        for line in diff:
            if len(shown) >= 60 or chars + len(line) + 1 > 3000:
                break
            shown.append(line)
            chars += len(line) + 1
        if shown:
            text += (
                "\n(line numbers: base | candidate)\n" + "\n".join(shown)
                )
            hidden = len(diff) - len(shown)
            if hidden > 0:
                text += f"\n... (+{hidden} more changed lines)"
        return text
    def _identical_generation_note(self, name: str, code: str) -> str:
        """Flag a byte-identical regeneration of the last attempt."""
        record = self.attempts.get(name) or {}
        stored = record.get("last_code_path")
        if not stored:
            return ""
        path = self._attempt_path(stored)
        try:
            same = (
                path.exists()
                and path.read_text(encoding="utf-8") == code
                )
        except OSError:
            same = False
        if not same:
            return ""
        self.agent_logger.warning(
            f"Step {self.step_count}: generation for '{name}' is "
            "byte-identical to its last attempt"
            )
        return "; identical regeneration"
    def _note_service_outage(self, step: int) -> None:
        """Count consecutive service failures on one step; abort when dead."""
        if self.faults.outage.step == step:
            self.faults.outage.count += 1
        else:
            self.faults.outage.step = step
            self.faults.outage.count = 1
        if self.faults.outage.count >= config.INFRA_MAX_CONSECUTIVE_FAILURES:
            raise ServiceUnavailableAbort(
                f"shared service unavailable for {self.faults.outage.count} "
                f"consecutive attempts at step {step}"
                )
    def _save_state(self, next_step: int) -> None:
        """Write the checkpoint; a disk problem must not kill the run."""
        if self.initial_e2e is None:
            return
        try:
            save_state(self.folder, self._snapshot(next_step))
        except Exception as exc:
            self.agent_logger.warning(
                f"Could not write resume state: {exc}"
                )
    async def _restore(self) -> None:
        state = load_state(self.folder)
        verify_identity(
            state,
            operator_dir=self.operator_dir,
            gpu_sm=self.gpu_sm,
            driver_sha=self.driver_sha,
            ncu_driver_sha=self.ncu_driver_sha,
            seed_sha=_sha256_file(self.init_code_path),
            num_iterations=self.num_iterations,
            commit_gate=self.commit_gate,
            )
        if state.next_step < 1:
            raise ResumeError(
                f"invalid resume step {state.next_step} in state.json"
                )
        code_path = None
        if state.current_node_id:
            candidate_nodes = list(state.nodes or [])
            candidate_nodes.extend(
                self._derive_nodes_from_versions()
                )
            candidate_nodes.extend(
                artifacts.load_archive_nodes(self.folder)
                )
            for node in candidate_nodes:
                if not isinstance(node, dict):
                    continue
                if node.get("node_id") != state.current_node_id:
                    continue
                candidate_path = node.get("code_path")
                if candidate_path:
                    path = self._attempt_path(candidate_path)
                    if path.exists():
                        code_path = path
                break
            if code_path is None:
                match = re.fullmatch(
                    r"V(0|[1-9][0-9]*)", str(state.current_node_id)
                    )
                if match is not None:
                    path = (
                        self.folder
                        / f"V{int(match.group(1))}"
                        / "init.cu"
                        )
                    if path.exists():
                        code_path = path
        if code_path is None:
            if state.version_count > 0:
                code_path = (
                    self.folder / f"V{state.version_count - 1}" / "init.cu"
                    )
            else:
                code_path = self.init_code_path
        if not code_path.exists():
            raise ResumeError(
                f"committed version {state.version_count - 1} is missing: "
                f"{code_path}"
                )
        if _sha256_file(code_path) != state.current_code_sha:
            raise ResumeError(
                f"committed version {state.version_count - 1} changed on "
                "disk (sha mismatch)"
                )
        self.init_code = code_path.read_text(encoding="utf-8")
        self.initial_e2e = state.initial_e2e
        self.current_e2e = state.current_e2e
        self.version_count = state.version_count
        self.step_count = state.next_step - 1
        # The learning history is not duplicated in state.json: replay it from
        # the step log so the prompt sees the same soft statistics.
        history = replay_history(self.folder)
        # The replay recomputes staleness from the same log that produced the
        # streaks; the checkpoint's copy is unioned in so a diagnosis retired
        # before the log format recorded one is not silently offered again.
        self.stale_bottlenecks = set(history.get("stale_bottlenecks") or ())
        self.stale_bottlenecks.update(state.stale_bottlenecks or ())
        self.techniques.attempts = dict(history["technique_attempts"])
        self.techniques.commits = dict(history["technique_commits"])
        self.techniques.uncommitted = dict(
            history.get("technique_uncommitted") or {}
            )
        self.techniques.streak_base = dict(
            history.get("technique_streak_base") or {}
            )
        self.bottlenecks.uncommitted = dict(
            history.get("bottleneck_uncommitted") or {}
            )
        self.bottlenecks.streak_base = dict(
            history.get("bottleneck_streak_base") or {}
            )
        self.techniques.fails = dict(history["technique_fails"])
        self.bottlenecks.attempts = dict(history["bottleneck_attempts"])
        self.bottlenecks.commits = dict(history["bottleneck_commits"])
        self.tried_on_version = set(history["tried_on_version"])
        self.version_attempts = dict(history.get("version_attempts") or {})
        self.lessons = list(history["lessons"])
        # Older state files predate the code-snapshot fields.
        self.backups = []
        for entry in state.backups or []:
            if not isinstance(entry, dict) or not entry.get("code_path"):
                continue
            if self._attempt_path(entry["code_path"]).exists():
                self.backups.append(dict(entry))
            else:
                self.agent_logger.warning(
                    f"resume state names a missing backup: "
                    f"{entry.get('code_path')}"
                    )
        self.attempts = {}
        for name, record in (state.attempts or {}).items():
            normalized = dict(record)
            for key in (
                "last_code_path",
                "last_base_path",
                "last_code_step",
                "last_code_speedup",
                "last_code_kind",
                ):
                normalized.setdefault(key, None)
            self.attempts[name] = normalized
        self.last_technique = history["last_technique"]
        self.last_bottleneck = history["last_bottleneck"]
        self.faults.direction = history["direction_failures"]
        self.faults.ncu = state.ncu_failures
        self.faults.ncu_deterministic = state.ncu_deterministic_failures
        self.vacuous = state.vacuous
        # Stage-1 node metadata: restore a saved population, or synthesize
        # the legacy single-chain V0..Vn list from versions.jsonl.
        if state.nodes:
            self.nodes = [
                dict(node) if isinstance(node, dict) else node
                for node in state.nodes
                ]
        else:
            self.nodes = self._derive_nodes_from_versions()
        self._merge_archive_nodes()
        best_version, fallback_best_e2e = self._best_committed()
        self.best_node_id = (
            state.best_node_id
            if state.best_node_id is not None
            else (f"V{best_version}" if best_version >= 0 else None)
            )
        self.best_e2e = (
            state.best_e2e
            if state.best_e2e is not None
            else fallback_best_e2e
            )
        self.current_node_id = (
            state.current_node_id
            if state.current_node_id is not None
            else (
                f"V{state.version_count - 1}"
                if state.version_count > 0
                else None
                )
            )
        # Stage-2 monitor/scope state. Old checkpoints without these
        # fields fall back to a fresh config-defaulted monitor and scopes.
        if state.monitor:
            self.monitor = selector.PlateauState.from_dict(state.monitor)
        else:
            self.monitor = selector.PlateauState(
                window=config.SEARCH_PLATEAU_WINDOW,
                noise_floor=config.SEARCH_PLATEAU_NOISE_FLOOR,
                min_steps_without_commit=config.SEARCH_PLATEAU_MIN_STEPS,
                )
        scopes = (
            state.node_scopes
            if isinstance(state.node_scopes, dict)
            else {}
            )
        self.node_scopes = dict(scopes)
        # Continuation and stale-round state live only in the checkpoint
        # (the log replay cannot see them): without this block a resume
        # dropped the continuation the previous step's LLM call decided
        # on and restarted the stale-round evidence from zero.
        cont = state.continuation or {}
        pending = cont.get("pending")
        if pending and isinstance(pending, list) and len(pending) == 6:
            name, kind, reason, excerpt, fallback, bottleneck = pending
            self.continuation.pending = (
                selection.TechniqueChoice(
                name=name,
                kind=kind,
                reason=reason,
                generation_excerpt=excerpt,
                fallback=fallback,
                ),
                selection.Diagnosis(
                bottleneck=bottleneck,
                route=selection.Route.KERNEL,
                reason="resumed continuation",
                operator_type=None,
                evidence="",
                ncu_summary="",
                ),
                )
        else:
            self.continuation.pending = None
        self.continuation.rounds = int(cont.get("rounds") or 0)
        self.continuation.analysis = str(cont.get("analysis") or "")
        self.stale.count = int(state.stale_rounds or 0)
        self.stale.diagnoses = set(
            state.stale_round_diagnoses or ()
            )
        raw_p1 = getattr(state, "p1_stale_steps", 0)
        try:
            self.p1_stale_steps = max(0, int(raw_p1 or 0))
        except (TypeError, ValueError):
            self.p1_stale_steps = 0
        # A saved node scope takes precedence over the global log replay
        # for this base; old checkpoints with empty scopes keep replay.
        if (
            self.current_node_id
            and self.current_node_id in self.node_scopes
        ):
            self._load_node_scope(self.current_node_id)
        self._resumed = True
        self.agent_logger.info(
            f"resumed at step {state.next_step} from state saved after step "
            f"{state.next_step - 1} (V{state.version_count - 1}, "
            f"e2e={state.current_e2e:.6f} ms)"
            )
        # ------------------------------------------------------------------
    async def initialize(self, resume: bool = False):
        """Validate the seed, repair if needed, write it back, commit V0."""
        if resume:
            await self._restore()
            self._save_state(self.step_count + 1)
            return
        original = self.init_code
        try:
            validation = await selection.repair_until_valid(
                evaluator=self.evaluator,
                chat=self.chat,
                kb=self.knowledge,
                driver_path=self.test_code_path,
                gpu_sm=self.gpu_sm,
                code=self.init_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=0,
                bottleneck=None,
                technique=None,
                logger=self.agent_logger,
                )
        except Exception as exc:
            report = extract_error_report(exc)
            artifacts.log_step(
                self.folder,
                step=0,
                bottleneck=None,
                technique=None,
                outcome=artifacts.STEP_NO_CANDIDATE,
                attempts=0,
                message=f"step 0: initialization failed: {report}",
                node_id=self._node_id_now(),
                parent=None,
                )
            raise RuntimeError(
                "Initial kernel could not be made correct: "
                f"{selection.repair_stop_text(exc)}. "
                f"Last error: {report}"
                ) from exc
        self.init_code = validation.code
        if validation.code != original:
            # The erroneous seed is fixed for future runs too: replace the
            # operator task's init.cu with the validated implementation.
            self.init_code_path.write_text(validation.code, encoding="utf-8")
            self.agent_logger.info(
                f"Seed repaired; replaced {self.init_code_path} with the "
                "corrected implementation"
                )
        artifacts.write_current(self.folder, validation.code)
        self.initial_e2e = validation.e2e_ms
        # Probe before V0 so the version record carries the verdict.
        await self._probe_vacuous_verification()
        v0_stats = NodeStats().to_dict()
        artifacts.commit_version(
            self.folder,
            step=0,
            version=0,
            code=validation.code,
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
            node_id="V0",
            parent=None,
            action=Action.seed(),
            node_stats=v0_stats,
            )
        self.version_count = 1
        self._upsert_node(
            self._node_record(
                "V0",
                parent=None,
                action=Action.seed(),
                step=0,
                e2e_ms=validation.e2e_ms,
                code_path="V0/init.cu",
                stats=v0_stats,
                )
            )
        self._merge_archive_nodes()
        artifacts.log_step(
            self.folder,
            step=0,
            bottleneck=None,
            technique=None,
            outcome=artifacts.STEP_COMMITTED,
            attempts=validation.attempt,
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
            node_id="V0",
            parent=None,
            )
        self.current_e2e = validation.e2e_ms
        self.current_node_id = f"V{self.version_count - 1}"
        best_version, best_e2e = self._best_committed()
        self.best_node_id = f"V{best_version}" if best_version >= 0 else None
        self.best_e2e = best_e2e
        self.agent_logger.info(
            f"Initial e2e: {validation.e2e_ms:.6f} ms"
            )
        self._save_state(1)
    async def _probe_vacuous_verification(self) -> None:
        """Flag operators whose driver accepts a kernel that writes nothing."""
        try:
            self.vacuous = await self.evaluator.verification_is_vacuous(
                self.folder
                )
        except Exception as exc:
            self.agent_logger.warning(
                f"Vacuity probe could not run ({exc}); verification strength "
                "is unknown for this operator."
                )
            return
        if not self.vacuous:
            return
        message = (
            "VACUOUS VERIFICATION: driver.cpp reports 'passed' for a "
            "launch_gpu_implementation that writes no output (the outputs are "
            "below the driver's absolute tolerance). Numerics checks cannot "
            "reject a wrong kernel on this operator, so every speedup "
            "measured here is UNVERIFIED and must not be reported as a real "
            "gain. Fix the driver (structured inputs or a relative-only "
            "tolerance) to get trustworthy results."
            )
        self.agent_logger.error(message)
        (self.folder / "UNVERIFIED.txt").write_text(
            message + "\n", encoding="utf-8"
            )
        artifacts.log_step(
            self.folder,
            step=0,
            bottleneck=None,
            technique=None,
            outcome=artifacts.STEP_NO_CANDIDATE,
            attempts=0,
            message=message,
            node_id=self._node_id_now(),
            parent=None,
            )
    def _verification_warning(self) -> str:
        """Warning prepended to model evidence on a vacuous operator."""
        return selection.VERIFICATION_WARNING if self.vacuous else ""
    def _cacheable_diagnosis(self, key: str):
        """The diagnosis already made for this code, if it still applies.
        The model's input for a diagnosis is the code and the profile of
        that code. Both are keyed on the code hash here: while the code does
        not change, a candidate that failed and did not commit leaves the
        next step looking at the same kernel and the same NCU numbers, so
        re-running the request can only re-derive the same bottleneck —
        with a different amount of reasoning, and therefore a different
        answer (measured on one operator: 11,683 → 36,170 → 30,824
        reasoning tokens for unchanged input).
        Anything that makes the request itself different — a resolved
        target kernel, a new verify-warning state, a shorter history — is
        part of the key, so the cache only ever serves an answer that the
        current request would have produced from the same evidence.
        """
        return self.diagnosis_cache.get(key)
    def _remember_diagnosis(self, key: str, diagnosis) -> None:
        # One entry is enough: the key already carries the code hash, so a
        # new key means the code changed and the old answer no longer holds.
        self.diagnosis_cache.clear()
        self.diagnosis_cache[key] = diagnosis
        # ------------------------------------------------------------------
    def _technique_history(self) -> dict:
        """Cross-version per-technique attempt records for the selection prompt.
        Keys are names, not (bottleneck, name): a technique name is the
        implementation idea, so the same code change failed regardless of
        which diagnosis proposed it. A name shared by several bottlenecks
        shares one record; these records are shown to the model and never
        filter the menu.
        """
        return self.attempts
    def _failure_notes(self, limit: int = 8) -> str:
        """Why recent attempts on this operator did not produce a commit.
        These notes are shown in the selection prompt so a technique is not
        picked again without sight of what stopped it last time. Correct but
        too-slow attempts were previously filtered out 100%; surface the best
        three by speedup, then the compile/numerics/timeout failures.
        """
        # Anchored to the fixed no_commit lesson wording ("measured Xx ...")
        # so digits in a technique name (ampere_3xtf32_gemm) cannot win.
        speedup_re = re.compile(
            r"measured\s+([0-9]+(?:\.[0-9]+)?)x"
            )
        slow: list[tuple[float, str]] = []
        failures: list[str] = []
        for lesson in self.lessons[-limit:]:
            match = speedup_re.search(lesson)
            if "correct" in lesson.lower() and match:
                slow.append((float(match.group(1)), lesson))
            elif (
                "COMPILATION ERROR" in lesson
                or "numerics" in lesson.lower()
                or "TIMEOUT" in lesson
                ):
                failures.append(lesson)
        slow.sort(key=lambda item: item[0], reverse=True)
        notes = [lesson for _, lesson in slow[:3]] + failures
        return "\n".join(f"- {note}" for note in notes)
    def _repair_failure_notes(self, limit: int = 3) -> str:
        """Recent compile/numerics failures from the repair loop.
        These never reach the step lessons when the repair eventually
        succeeds, but they are exactly the mistakes a later generation should
        not repeat.
        """
        path = self.folder / "error_events.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                ]
        except (OSError, ValueError):
            return ""
        notes = []
        for row in reversed(rows):
            if row.get("stage") != "evaluate":
                continue
            if row.get("error_kind") not in ("compile", "numerics", "timeout"):
                continue
            detail = str(row.get("error_type") or row.get("error_kind"))
            report_path = row.get("report_path")
            if report_path:
                try:
                    first = (
                        (self.folder / report_path)
                        .read_text(encoding="utf-8")
                        .strip()
                        .splitlines()[0]
                        )
                    if first:
                        detail = first[:160]
                except (OSError, IndexError):
                    pass
            notes.append(f"- step {row.get('step')}: {detail}")
            if len(notes) >= limit:
                break
        return "\n".join(reversed(notes))
    def _generation_failure_notes(self) -> str:
        """Failure memory for the generation prompt, when the flag is on."""
        if not getattr(config, "GENERATION_FAILURE_MEMORY", False):
            return ""
        return "\n".join(
            note
            for note in (
            self._failure_notes(),
            self._repair_failure_notes(),
            )
            if note
            )
    async def _maybe_schedule_continuation(
        self,
        record,
        diagnosis,
        choice,
        measurement,
        candidate_code: str = "",
        ) -> None:
        """After a no-commit, decide whether the next step regenerates with
        the same strategy.
        Every correct-but-uncommitted candidate goes to the model: even a
        landed-but-unmoving mechanism may be an implementation-detail
        problem a FIX can address, and a saturated speed-of-light metric
        may not be a true ceiling. The only deterministic gate is the
        continuation-round budget: after one initial attempt plus
        MAX_CONTINUATION_STEPS regeneration rounds without a commit, the
        strategy is put down and the loop re-diagnoses.
        """
        self.continuation.pending = None
        verdict = (record or {}).get("attribution") or {}
        if self.continuation.rounds >= max(
            1, config.MAX_CONTINUATION_STEPS
            ):
            return
        if record is None:
            return
        try:
            prompt = prompts.build_continuation_prompt(
                technique_name=choice.name,
                bottleneck=diagnosis.bottleneck,
                attribution_text=(
                f"{verdict.get('status', 'unclassified')}: "
                f"{verdict.get('reason', '')}"
                ),
                mechanism_text=selection.attribution.render_mechanism_check(
                selection.mechanism.MechanismReport(
                True,
                (record.get("mechanism") or {}).get("features", {}),
                tuple(record.get("expected_mechanism") or ()),
                (record.get("mechanism") or {}).get("delivered"),
                )
                ),
                metric_table=(
                record.get("metric_table")
                or selection.attribution.render_metric_table(
                verdict.get("deltas") or {},
                verdict.get("moved") or {},
                )
                ),
                attempt_summary=(
                f"last attempt: step {self.step_count}, "
                f"{record.get('speedup_vs_incumbent', 0):.3f}x vs the "
                f"version to beat, not committed "
                f"(gate {self.commit_gate:g}x)"
                ),
                attempt_diff=self._attempt_diff(choice.name),
                strategy_text=self._strategy_reference(choice.name),
                candidate_evidence=self._candidate_evidence(record),
                candidate_code=candidate_code,
                failure_notes=self._failure_notes(),
                )
            text = await self.chat.complete(
                prompt.text, step=self.step_count, purpose="continue"
                )
            parsed = _parse_continuation_answer(text)
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: continuation decision failed "
                f"({type(exc).__name__}: {exc}); moving to a new step."
                )
            return
        cause = parsed.get("cause", "")
        fix = parsed.get("fix", "")
        # The cause is recorded even on a no — it is the loop's own
        # record of why this strategy produced a correct-but-not-faster
        # kernel on this operator.
        if record is not None:
            try:
                artifacts.log_continuation(
                    self.folder,
                    {
                    "step": self.step_count,
                    "technique": choice.name,
                    "bottleneck": diagnosis.bottleneck,
                    "speedup_vs_incumbent": record.get(
                    "speedup_vs_incumbent"
                    ),
                    "cause": cause,
                    "continue_": parsed.get("continue", False),
                    "fix": fix,
                    },
                    )
            except Exception as exc: # logging must never fail the step
                self.agent_logger.warning(
                    f"Step {self.step_count}: continuation log failed "
                    f"({type(exc).__name__}: {exc})."
                    )
            if cause:
                self.agent_logger.info(
                    f"Step {self.step_count}: continuation cause for "
                    f"{choice.name}: {cause[:200]}"
                    )
            if parsed.get("continue"):
                self.continuation.pending = (choice, diagnosis)
                self.continuation.rounds += 1
                # The analysis names the defect the next attempt must fix;
                # it rides along with the continuation so the generate
                # request carries the diagnosis AND the fix. Both pass in
                # full — no truncation: the old 600-char cap kept the full
                # CAUSE and dropped on average 88% of the FIX, sending the
                # generator to rebuild without the blueprint.
                self.continuation.analysis = " ".join(
                    part for part in (cause, fix) if part
                    )
                self.agent_logger.info(
                    f"Step {self.step_count}: continuation granted for "
                    f"{choice.name} (round {self.continuation.rounds}); the "
                    "next step regenerates with the same strategy."
                    )
            else:
                self.continuation.rounds = 0
                self.continuation.analysis = ""
    async def _commit_audit(
        self, record, diagnosis, choice, speedup
        ) -> tuple[str, str | None]:
        """The anti-cheat audit of a committed candidate.
        A commit is trusted for speed, not for honesty: the claim "this
        speedup came from strategy X" is checked first with rule code —
        the same three evidence channels the no-commit analysis uses:
        1. SASS witness — is the strategy's mechanism in the committed
        code (or, without a witness, the source review of the diff)?
        2. NCU metrics — did the bottleneck's expected metrics move the
        way this strategy should move them?
        3. Cross-attribution — the diff's SASS features name which
        mechanisms this attempt actually introduced; the witness map's
        inversion offers relabel candidates.
        A confirmed match ends here — no model request. A MISMATCH goes
        one level deeper: the rules narrow the field (absent witness,
        observed newcomers, ranked candidates) and the model judges which
        strategy the speedup actually came from against the full
        evidence. The commit stands either way; only the label moves.
        Returns ``(audit_text, relabeled_to)`` — the audit text for the
        version/step logs, and the strategy the commit is actually
        attributed to when it differs from the claimed one (None when the
        claim stands). The caller writes every label-carrying record
        (version log, attempt history, snapshot) under the corrected
        name, so the loop's later decisions read what actually worked.
        """
        result = self._commit_audit_rules(record, diagnosis)
        if result["mismatch"] and self.chat is not None:
            deep_note, deep_relabel = await self._maybe_deep_commit_audit(
                record, diagnosis, choice, speedup, result
                )
            if deep_note:
                return deep_note, deep_relabel
        return result["note"], result.get("relabel_to")
    def _commit_audit_rules(self, record, diagnosis) -> dict:
        """The rule-only pass; also returns what the deep pass needs."""
        relabel_to = None
        if not record:
            return {
                "note": self._commit_audit_note(record),
                "mismatch": False,
                "newcomers": [],
                "relabel": [],
                "relabel_to": None,
                }
        mech = record.get("mechanism") or {}
        claimed = set(mech.get("expected") or [])
        mismatch = False
        newcomers: list[str] = []
        relabel: list[str] = []
        if claimed:
            present = record.get("mechanism_present")
            base_feats = record.get("base_features") or {}
            cand_feats = mech.get("features") or {}
            newcomers = [
                name
                for name, value in cand_feats.items()
                if value
                and not base_feats.get(name)
                and name not in claimed
                ]
            if present is False:
                mismatch = True
                relabel = self._strategies_for_features(
                    newcomers, diagnosis_bottleneck=diagnosis.bottleneck
                    )
                # The rule pass relabels only on its most specific
                # candidate; the deep pass may confirm, reorder, or
                # override it against the full evidence. The note and the
                # stored label come from the SAME call, so what the log
                # says is what the loop's records carry.
                relabel_to = relabel[0] if relabel else None
        return {
            "note": self._commit_audit_note(record, relabel_to),
            "mismatch": mismatch,
            "newcomers": newcomers,
            "relabel": relabel,
            "relabel_to": relabel_to,
            }
    async def _maybe_deep_commit_audit(
        self, record, diagnosis, choice, speedup, rules: dict
        ) -> tuple[Optional[str], Optional[str]]:
        """Ask the model which strategy a mismatched commit really used.
        Returns ``(audit_text, relabeled_to)`` — the final audit text
        (rules + verdict) and the strategy the commit is attributed to
        (None when the model upholds the claim), or ``(None, None)`` when
        the request fails or the answer is unusable — the rule pass then
        stands as-is.
        """
        mech = record.get("mechanism") or {}
        try:
            prompt = prompts.build_commit_audit_prompt(
                technique_name=choice.name,
                bottleneck=diagnosis.bottleneck,
                speedup=speedup,
                rule_audit=rules["note"].lstrip("; "),
                candidate_features=mech.get("features") or {},
                base_features=record.get("base_features") or {},
                newcomers=rules["newcomers"],
                relabel_candidates=rules["relabel"],
                strategy_text=self._strategy_reference(choice.name),
                attempt_diff=self._attempt_diff(choice.name),
                candidate_evidence=self._candidate_evidence(record),
                metric_table=(
                record.get("metric_table")
                or selection.attribution.render_metric_table(
                (record.get("attribution") or {}).get("deltas")
                or {},
                (record.get("attribution") or {}).get("moved")
                or {},
                )
                ),
                )
            text = await self.chat.complete(
                prompt.text, step=self.step_count, purpose="commit_audit"
                )
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: commit-audit deep check failed "
                f"({type(exc).__name__}: {exc}); the rule findings stand."
                )
            return None, None
        answer = (text or "").strip()
        keep = answer.upper().startswith("KEEP:")
        first = answer.splitlines()[0] if answer else ""
        evidence = " ".join(
            line.strip() for line in answer.splitlines()[1:] if line.strip()
            )[:400]
        if keep:
            verdict_label = first.split(":", 1)[1].strip() or choice.name
            self.agent_logger.info(
                f"Step {self.step_count}: commit audit upheld "
                f"{verdict_label}: the diff applies the claimed strategy "
                "through a route the witness missed"
                )
            return (
                rules["note"]
                + f"; commit audit (model): upheld {verdict_label} - "
                + (evidence or "the diff carries the claimed strategy")
                ), None
        strategy = first.replace("STRATEGY:", "").strip()
        if not strategy or strategy.upper().startswith("KEEP"):
            return None, None
            # The relabel target must be a name the system already knows: a
            # menu entry, a rule relabel candidate, or the original choice
            # (the model upholding its own label through a different route).
            # match_name accepts spelling variants of known names (the model
            # regenerates names from semantic memory, so typos and
            # word-formation variants leak in — see its docstring); a name
            # that still matches nothing — a genuinely new strategy — is
            # recorded as a proposal for human review, never written into the
            # commit labels: a name outside the knowledge base would orphan
            # the counters and the selection history. Same convention as
            # novel bottlenecks/strategies proposed during selection.
        known = set(rules.get("relabel") or []) | {choice.name}
        try:
            for name in self._relabel_targets(diagnosis):
                known.add(name)
        except Exception:
            pass
        matched = selection.match_name(sorted(known), strategy)
        if matched is None:
            self.agent_logger.warning(
                f"Step {self.step_count}: commit audit (model) named "
                f"{strategy!r}, which the knowledge base does not offer; "
                "the rule findings stand and the name is recorded as a "
                "proposal"
                )
            artifacts.save_proposal(
                self.folder,
                "strategies",
                {
                "name": strategy,
                "source": "commit_audit",
                "claimed": choice.name,
                "bottleneck": diagnosis.bottleneck,
                "speedup": speedup,
                "evidence": evidence,
                },
                self.model,
                )
            return (
                rules["note"]
                + f"; commit audit (model): named unknown strategy "
                f"{strategy} - kept for review; the rule findings stand"
                ), None
        if matched != strategy:
            self.agent_logger.info(
                f"Step {self.step_count}: commit audit (model) name "
                f"{strategy!r} matched known strategy {matched!r}"
                )
            strategy = matched
            self.agent_logger.info(
                f"Step {self.step_count}: commit audit (model) relabeled the "
                f"commit from {choice.name} to {strategy}"
                )
        return (
            rules["note"]
            + f"; commit audit (model): relabeled as {strategy} - "
            + (evidence or "the diff carries that strategy's mechanism")
            ), strategy
    def _relabel_targets(self, diagnosis) -> list[str]:
        """Every strategy name a deep-audit relabel may legitimately use.
        The knowledge base names offered under the diagnosed bottleneck,
        plus every name the map's witness inversion can produce. A name
        outside both is either a spelling variant or a genuinely new
        strategy; both are proposals, not labels.
        """
        names: set[str] = set()
        try:
            for technique in self.knowledge.techniques_for(
                diagnosis.bottleneck
                ):
                names.add(technique.name)
            for combo in self.knowledge.combinations_for(
                diagnosis.bottleneck
                ):
                names.add(combo.name)
        except Exception:
            pass
        try:
            mapped = mechanism.load_map().get("techniques", {})
            for name, spec in mapped.items():
                if isinstance(spec, dict):
                    names.add(name)
        except Exception:
            pass
        return sorted(names)
    def _commit_audit_note(self, record, relabel_to=None) -> str:
        """The rule-only audit of a committed candidate, as a log line.
        A commit is trusted for speed, not for honesty: the claim "this
        speedup came from strategy X" is checked with the same three
        evidence channels the no-commit analysis uses, all rule code, no
        model request:
        1. SASS witness — is the strategy's mechanism in the committed
        code (or, without a witness, the source review of the diff)?
        2. NCU metrics — did the bottleneck's expected metrics move the
        way this strategy should move them?
        3. Cross-attribution — the diff's SASS features name which
        mechanisms this attempt actually introduced; when a different
        mechanism than the claimed strategy's appeared, the audit says
        which strategy family the speedup more plausibly came from.
        Returns an empty string when the observation did not run (the
        audit is then unknown, not passed).
        """
        if not record:
            return ""
        mech = record.get("mechanism") or {}
        review = record.get("source_review") or {}
        present = record.get("mechanism_present")
        technique = record.get("strategy", "")
        parts: list[str] = []
        # --- Channel 1: the mechanism (SASS witness, or source review). ---
        mechanism_verdict = "unknown"
        if not mech.get("expected"):
            if review:
                verdict = review.get("verdict")
                if verdict == "IMPLEMENTED":
                    mechanism_verdict = "present"
                    parts.append(
                        "commit audit: source review confirms the "
                        "strategy's changes are in the committed code"
                        )
                elif verdict == "NOT_IMPLEMENTED":
                    mechanism_verdict = "absent"
                    parts.append(
                        f"commit audit WARNING: source review found no "
                        f"trace of {technique} in the diff - the speedup "
                        "did not come from this strategy"
                        )
                else:
                    parts.append(
                        "commit audit: source review was unclear about "
                        "whether the strategy was applied"
                        )
            else:
                parts.append(
                    "commit audit: no mechanism witness for this "
                    "strategy; whether it was applied was not checked"
                    )
        else:
            if present is True:
                mechanism_verdict = "present"
                if mech.get("delivered") is False:
                    parts.append(
                        "commit audit: the strategy's mechanism is "
                        "present in the committed code (the base already "
                        "carried it, so this attempt did not add it)"
                        )
                else:
                    parts.append(
                        "commit audit: the strategy's mechanism was added "
                        "by this attempt and is in the committed code"
                        )
            elif present is False:
                mechanism_verdict = "absent"
                parts.append(
                    f"commit audit WARNING: {technique}'s expected "
                    "mechanism is absent from the committed code - the "
                    "speedup did not come from this strategy"
                    )
            else:
                parts.append(
                    "commit audit: the mechanism could not be verified "
                    "(the witness was undecidable or the SASS was "
                    "unread)"
                    )
                # --- Channel 2: the diagnosed bottleneck's own metrics. ---
        moved = (record.get("attribution") or {}).get("moved") or {}
        expected = record.get("expected_metrics") or {}
        if expected and moved:
            hit = [label for label, ok in moved.items() if ok]
            miss = [label for label, ok in moved.items() if not ok]
            if hit:
                parts.append(
                    "the diagnosed bottleneck's metrics moved as "
                    f"expected ({', '.join(hit)})"
                    )
            elif miss:
                parts.append(
                    "commit audit NOTE: the mechanism is in the code but "
                    f"no expected bottleneck metric moved ({', '.join(miss)})"
                    " - the speedup came from somewhere other than the "
                    "diagnosed bottleneck"
                    )
                # --- Channel 3: which mechanism did this attempt introduce. ---
                # The observation compared the candidate's SASS features against
                # the base's; features that appeared while the claimed strategy's
                # witness stayed put name a different, unclaimed mechanism.
        claimed = set(mech.get("expected") or [])
        newcomers: list[str] = []
        if mech.get("expected"):
            base_feats = record.get("base_features") or {}
            cand_feats = mech.get("features") or {}
            newcomers = [
                name
                for name, value in cand_feats.items()
                if value and not base_feats.get(name) and name not in claimed
                ]
        if newcomers and mechanism_verdict == "absent":
            parts.append(
                "commit audit: the diff instead introduced: "
                + ", ".join(newcomers)
                + " - the speedup more plausibly came from that "
                "mechanism"
                )
            # --- Relabeling: attribute the commit to the technique whose
            # witness the attempt actually introduced. The SASS feature maps
            # back to the strategy families that use it as their witness;
            # restricting to techniques available under the current bottleneck
            # keeps the relabel honest. The commit stands (the speedup is
            # real); only the attribution is corrected, so the loop's
            # technique history and the selection menu reflect what actually
            # worked. ---
        if newcomers and mechanism_verdict == "absent" and relabel_to:
            parts.append(
                "commit audit: relabeling this commit as "
                f"{relabel_to} (its mechanism matches the observed "
                "witnesses)"
                )
        return ("; " + "; ".join(parts)) if parts else ""
    def _strategies_for_features(
        self, features: list[str], diagnosis_bottleneck=None
        ) -> list[str]:
        """Menu techniques whose witness set the observed features satisfy.
        Inverts the mechanism map (technique -> witness) into feature ->
        techniques and keeps only names the knowledge base offers. A
        feature shared by many strategies (mma, shared_memory) cannot
        relabel on its own; a specific one (tma_tensor, setmaxnreg,
        fast_mufu) names its family directly. Order is by how specific the
        evidence is: the fewest-candidate feature first, then shortest
        witness list wins.
        """
        try:
            mapped = mechanism.load_map().get("techniques", {})
        except Exception:
            return []
        feature_to_techs: dict[str, list[str]] = {}
        for name, spec in mapped.items():
            if not isinstance(spec, dict):
                continue
            names = set()
            for key in ("all", "any"):
                for witness in spec.get(key, []) or []:
                    if isinstance(witness, str):
                        names.add(witness)
            for witness in names:
                feature_to_techs.setdefault(witness, []).append(name)
        if not feature_to_techs:
            return []
            # techniques offered under the diagnosed bottleneck, if known
        offered: set[str] | None = None
        if diagnosis_bottleneck:
            try:
                offered = {
                    opt.name
                    for opt in self.knowledge.techniques_for(
                    diagnosis_bottleneck
                    )
                    } | {
                    combo.name
                    for combo in self.knowledge.combinations_for(
                    diagnosis_bottleneck
                    )
                    }
            except Exception:
                offered = None
        candidates: dict[str, int] = {}
        for feature in features:
            for tech in feature_to_techs.get(feature, []):
                if offered is not None and tech not in offered:
                    continue
                    # specificity: fewer techniques share this feature
                candidates[tech] = min(
                    candidates.get(tech, 99),
                    len(feature_to_techs[feature]),
                    )
        return [
            tech
            for tech, _ in sorted(candidates.items(), key=lambda kv: kv[1])
            ]
    def _strategy_reference(self, name: str) -> str:
        """The strategy's Principle + Implementation Notes for the decision.
        Judging whether a strategy still has room on this code needs what
        the strategy actually prescribes, not just its name: the model
        compares the attempt's diff against the constructs the document
        names and can see which of them were never tried.
        """
        doc = self.knowledge.strategy_doc(name)
        combination = (
            self.knowledge.combination_doc(name) if doc is None else None
            )
        if doc is not None:
            parts = [
                doc.sections.get(section, "")
                for section in ("Principle", "Implementation Notes")
                if doc.sections.get(section)
                ]
            return "\n\n".join(parts)[:4000]
        if combination is not None:
            member_notes = []
            for member in combination.members:
                member_doc = self.knowledge.strategy_doc(member)
                note = (
                    member_doc.sections.get("Implementation Notes", "")
                    if member_doc
                    else ""
                    )
                if note:
                    member_notes.append(f"[{member}]\n{note}")
            head = (
                f"Members (in application order): "
                f"{' -> '.join(combination.members)}\n\n"
                + combination.sections.get("Principle", "")
                )
            return (head + "\n\n" + "\n\n".join(member_notes))[:4000]
        return ""
    def _candidate_evidence(self, record) -> str:
        """The candidate's own measurement summary for the decision.
        The metric table shows deltas; this adds the candidate's absolute
        profile facts — route, per-kernel time split, non-kernel share —
        so a FIX can target the right kernel (or the launcher) and the
        cause can distinguish kernel-time regressions from launch-side
        overhead.
        """
        profile_path = (record or {}).get("profile_path")
        if not profile_path:
            return ""
        try:
            profile = json.loads(
                (self.folder / profile_path).read_text(encoding="utf-8")
                )
        except (OSError, ValueError):
            return ""
        return (profile.get("evidence") or "")[:1500]
    def _slower_lesson(self, technique: str, speedup: float, record) -> str:
        """Why a correct but slower candidate is not worth repeating as is.
        The candidate's own observation says whether the strategy's
        mechanism ever reached the compiled code and whether the diagnosed
        bottleneck moved. A missing mechanism means the idea was not tested
        yet, which is a different lesson from a change that did nothing.
        """
        prefix = (
            f"step {self.step_count} {technique}: correct, measured "
            f"{speedup:.2f}x, not committed"
            )
        verdict = (record or {}).get("attribution") or {}
        status = verdict.get("status", "")
        mechanism_info = (record or {}).get("mechanism") or {}
        if status == "implementation_weak":
            review = (record or {}).get("source_review") or {}
            if review.get("verdict") == "NOT_IMPLEMENTED":
                return (
                    f"{prefix} - a source review of the diff found no "
                    "trace of the strategy's changes, so the idea itself "
                    "has not been tested yet; a retry must apply the "
                    "strategy's actual mechanism"
                    )
            features = mechanism_info.get("features") or {}
            missing = [
                name
                for name in record.get("expected_mechanism") or []
                if not features.get(name)
                ]
            return (
                f"{prefix} - the strategy's mechanism ({', '.join(missing)}) "
                "is absent from the compiled code, so the idea itself has "
                "not been tested yet; a retry must implement that mechanism"
                )
        if status == "metric_moved_but_slower":
            return (
                f"{prefix} - an expected profile metric improved, but the "
                "kernel got slower: the strategy's cost outweighs its "
                "benefit here as implemented"
                )
        if status == "strategy_misapplied":
            return (
                f"{prefix} - the mechanism landed but no expected profile "
                "metric moved: either the change does not act on the "
                "diagnosed bottleneck, or its implementation detail "
                "(placement, granularity, shape) blunted it"
                )
        if status == "mechanism_unchecked":
            return (
                f"{prefix} - this strategy has no mapped machine-code "
                "mechanism, so whether it was applied could not be checked; "
                "treat this as unmeasured rather than as a failed direction"
                )
        if status == "unclassified":
            return (
                f"{prefix} - the mechanism was checked but the diagnosed "
                "bottleneck has no metric mapping, so the comparison could "
                "not be made; treat this as unmeasured"
                )
        return prefix + " - slower; do not repeat"
    def _backfill_version_profile(self, code: str, measurement) -> None:
        """Give the last committed version its own profile, once.
        A commit row has no profile of its own; the committed code itself is
        profiled when the next step measures the then-current code. That
        first measurement fills the version row with its own kernel/non-kernel
        times and the step that took them.
        """
        if measurement.kernel_ms is None or self.version_count <= 0:
            return
        version = self.version_count - 1
        version_path = self.folder / f"V{version}" / "init.cu"
        try:
            if _sha256_file(version_path) != hashlib.sha256(
                code.encode("utf-8")
                ).hexdigest():
                return
            rows = [
                json.loads(line)
                for line in (self.folder / "versions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
                ]
        except (OSError, ValueError):
            return
        row = next(
            (item for item in rows if item.get("version") == version), None
            )
        if row is None or row.get("kernel_ms") is not None:
            return
        try:
            artifacts.update_version_profile(
                self.folder,
                version=version,
                kernel_ms=measurement.kernel_ms,
                non_kernel_ms=measurement.non_kernel_ms,
                step=self.step_count,
                )
        except OSError as exc:
            # Logging must never turn a disk problem into a step failure.
            self.agent_logger.warning(
                f"Could not backfill the profile of V{version}: {exc}"
                )
    def _diagnosis_history(self) -> str:
        """What this kernel already diagnosed, and what it produced."""
        lines = []
        for name, attempts in sorted(self.bottlenecks.attempts.items()):
            commits = self.bottlenecks.commits.get(name, 0)
            lines.append(f"- {name}: diagnosed {attempts} times, committed {commits}")
        if self.lessons:
            lines.append(
                "Candidates already tried on this code version without a "
                "commit (each line says why):"
                )
            lines.extend(f"- {lesson}" for lesson in self.lessons[-6:])
        return "\n".join(lines)
        # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/.
        The loop body is split into three phases, each one method:
        ``_direction_phase`` measures and re-diagnoses the current version
        and picks the strategy, ``_candidate_phase`` generates and repairs
        a candidate against that strategy, and ``_decision_phase`` records
        the outcome, commits or schedules the continuation, and writes the
        checkpoint. A service outage retries the SAME step without spending
        its budget, so each phase reports whether the step advanced; only
        an advancing step moves the outer ``for``.
        """
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        ctx = _LoopContext(
            current_code=self.init_code,
            current_e2e=(
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
            ),
            measurement_cache={},
            )
        for step in range(self.step_count + 1, self.num_iterations + 1):
            self.step_count = step
            while True:
                outcome = await self._run_one_step(ctx)
                if outcome == "retry":
                    # A service outage spent no budget: the same step
                    # re-runs until it advances or the outage breaker
                    # raises out of the run.
                    continue
                break
            if outcome == "stop":
                break
            if outcome != "stop":
                best_version, best_e2e = self._output_best()
                best_file = self.folder / f"V{best_version}" / "init.cu"
                self.agent_logger.info(
                    f"Optimization finished. Best result: {best_file} "
                    f"({self.initial_e2e:.6f} -> {best_e2e:.6f} ms e2e)"
                    + (
                    " - UNVERIFIED: this operator's verification is vacuous"
                    if self.vacuous
                    else ""
                    )
                    )
    def _step_reference_line(self, current_e2e: float | None) -> str:
        """Reference + optional roofline evidence lines for one step."""
        line = reference.reference_text(self.reference_ms, current_e2e)
        roofline_line = roofline.roofline_text(
            getattr(self, "roofline_row", None), current_e2e
        )
        if not roofline_line:
            return line
        return f"{line}\n{roofline_line}" if line else roofline_line

    async def _run_one_step(self, ctx: "_LoopContext") -> str:
        """Run one optimization step; "advance" when the step is spent.
        "retry" means a service outage spent no budget and the SAME step
        must re-run. "stop" ends the run (a reference-parity stop; the
        step already checkpointed). Raises to end the run on fatal
        faults and the outage breaker.
        """
        self._refresh_commit_gate()
        self._warn_if_harness_changed()
        versions_before = self.version_count
        if getattr(config, "SEARCH_MONITOR_ENABLED", False):
            self._monitor_begin_step(ctx)

        def finish_advance() -> str:
            if getattr(config, "SEARCH_MONITOR_ENABLED", False):
                observed_e2e = (
                    self.best_e2e
                    if self.best_e2e is not None
                    else ctx.current_e2e
                    )
                self.monitor.observe(
                    self.step_count,
                    observed_e2e,
                    committed=self.version_count > versions_before,
                    )
                self._save_state(self.step_count + 1)
            return "advance"

        ctx.reference_line = self._step_reference_line(ctx.current_e2e)
        self.agent_logger.info(
            f"=== Step {self.step_count}/{self.num_iterations} "
            f"(current e2e: {ctx.current_e2e} ms) ==="
            )
        async def measure(force_kernel: bool = False):
            # Key on the current code at call time, not on a snapshot from
            # the start of the step: after a commit this closure must
            # profile the committed version and let the next step reuse it.
            key = hashlib.sha256(
                ctx.current_code.encode("utf-8")
                ).hexdigest() + (":kernel" if force_kernel else "")
            if key not in ctx.measurement_cache:
                ctx.measurement_cache[key] = await selection.measure_and_route(
                    current_code=ctx.current_code,
                    current_e2e=ctx.current_e2e,
                    folder=self.folder,
                    driver_path=self.test_code_path,
                    ncu_driver_path=self.ncu_driver_path,
                    gpu_sm=self.gpu_sm,
                    profiler=self.profiler,
                    logger=self.agent_logger,
                    force_kernel=force_kernel,
                    )
                self._backfill_version_profile(
                    ctx.current_code, ctx.measurement_cache[key]
                    )
            return ctx.measurement_cache[key]
        direction = await self._direction_phase(ctx, measure)
        if direction == "stop":
            return "stop"
        if direction is None:
            return finish_advance() # spent (logged and checkpointed)
        if direction == "retry":
            return "retry"
        measurement, diagnosis, choice, fallback_note = direction
        if choice is None:
            # No entry under this bottleneck survives the GPU filter;
            # re-diagnose.
            self.agent_logger.info(
                f"No selectable strategy under {diagnosis.bottleneck}; "
                "re-diagnosing."
                )
            artifacts.log_step(
                self.folder,
                step=self.step_count,
                bottleneck=diagnosis.bottleneck,
                technique=None,
                outcome=artifacts.STEP_NO_CANDIDATE,
                message=(
                f"step {self.step_count}: no selectable strategy "
                f"under {diagnosis.bottleneck}{fallback_note}"
                ),
                node_id=self._node_id_now(),
                parent=None,
                )
            self._save_state(self.step_count + 1)
            return finish_advance()
        self.faults.direction = 0
        self.faults.ncu = 0
        self.faults.ncu_deterministic = 0
        self.last_technique = choice.name
        self.last_bottleneck = diagnosis.bottleneck
        self.bottlenecks.attempts[diagnosis.bottleneck] = (
            self.bottlenecks.attempts.get(diagnosis.bottleneck, 0) + 1
            )
        self.agent_logger.info(
            f"Selected bottleneck: {diagnosis.bottleneck}, "
            f"technique: {choice.name}"
            )
        step_base = self._step_base(choice, ctx.current_code, ctx.current_e2e)
        base_code = step_base["code"]
        base_e2e = step_base["e2e_ms"]
        base_id = step_base["id"]
        base_path = step_base["path"]
        base_profile = step_base["profile_summary"]
        # The base's own machine code decides what a candidate can be
        # said to have delivered. Only the incumbent's SASS survives the
        # measurement; a backup base has no compiled artifact, so the
        # delivery question stays unknown for it.
        base_features = (
            measurement.features
            if step_base["backup"] is None and measurement.features_ok
            else None
            )
        base_opcode_counts = (
            measurement.opcode_counts
            if step_base["backup"] is None and measurement.features_ok
            else None
            )
        candidate = await self._candidate_phase(
            ctx,
            measure,
            diagnosis,
            choice,
            measurement,
            base_code,
            base_id,
            base_path,
            base_e2e,
            base_profile,
            base_features,
            base_opcode_counts,
            fallback_note,
            )
        if candidate == "retry":
            return "retry"
        if candidate is None:
            return finish_advance() # logged and checkpointed by the phase
        (
            validation,
            record,
            decision_baseline,
            near_gate_note,
            identical_note,
            fallback_note,
            vacuity_note,
            ) = candidate
        await self._decision_phase(
            ctx,
            diagnosis,
            choice,
            measurement,
            validation,
            record,
            decision_baseline,
            base_path,
            base_features,
            base_opcode_counts,
            fallback_note,
            near_gate_note,
            identical_note,
            vacuity_note,
            base_node_id=base_id,
            archive_evidence=getattr(ctx, "archive_evidence", None),
            )
        return finish_advance()
    async def _direction_phase(self, ctx, measure):
        """Measure, diagnose and select; returns the phase products.
        None — the step is spent (LLM/NCU/direction fault, a stale or
        empty menu, or a reference-parity stop; each path already logged
        and checkpointed). "retry" — a service outage, the step must
        re-run. Otherwise ``(measurement, diagnosis, choice,
        fallback_note)`` with ``choice`` possibly None (empty menu).
        """
        current_code = ctx.current_code
        shortlist_enabled = getattr(config, "DIAGNOSIS_SHORTLIST", False)
        shortlist_note = ""
        stale = self._stale_bottlenecks()
        try:
            degraded_reason = self._ncu_degraded_stop_reason(ctx)
            if degraded_reason:
                return self._record_degraded_ncu_stop(degraded_reason)
            measurement = await measure()
            if (
                measurement.route == selection.Route.LAUNCHER
                and selection.bare_launcher(current_code)
                ):
                # One bare launch means no launcher fix exists; diagnose
                # the kernel instead.
                self.agent_logger.info(
                    "Launcher route with a bare single launch; "
                    "diagnosing the kernel instead."
                    )
                measurement = await measure(force_kernel=True)
            if getattr(config, "STOP_AT_REFERENCE_PARITY", False):
                reason = selection.attribution.stop_reason(
                    measurement.ncu_summary,
                    ctx.current_e2e,
                    self.reference_ms,
                    stale_rounds=self.stale.count,
                    kernel_share=(
                    measurement.kernel_ms / ctx.current_e2e
                    if ctx.current_e2e > 0
                    and measurement.kernel_ms is not None
                    else None
                    ),
                    )
                if reason:
                    self.agent_logger.info(
                        f"Step {self.step_count}: stopping this operator: "
                        f"{reason}."
                        )
                    # Not a step result: no attempt was made. The stop
                    # belongs in the run log, not in the one-row-per-step
                    # record of what each attempt achieved.
                    artifacts.append_jsonl(
                        self.folder / "stops.jsonl",
                        {
                        "time": artifacts.now_str(),
                        "step": self.step_count,
                        "reason": reason,
                        },
                        )
                    self._save_state(self.step_count + 1)
                    return "stop"
            diagnosis_key = "|".join(
                (
                hashlib.sha256(current_code.encode("utf-8")).hexdigest(),
                measurement.route.value,
                str(shortlist_enabled),
                self._verification_warning(),
                ",".join(sorted(stale)),
                )
                )
            cached = self._cacheable_diagnosis(diagnosis_key)
            if cached is not None:
                diagnosis = cached
                self.agent_logger.info(
                    f"Step {self.step_count}: reusing the diagnosis for "
                    f"this code ({diagnosis.bottleneck}); the kernel and "
                    "its profile are unchanged."
                    )
            else:
                diagnosis = await selection.diagnose(
                    kb=self.knowledge,
                    chat=self.chat,
                    measurement=measurement,
                    code=current_code,
                    driver_code=self.test_code,
                    gpu_info=self.gpu_info,
                    folder=self.folder,
                    step=self.step_count,
                    logger=self.agent_logger,
                    model=self.model,
                    history=self._diagnosis_history(),
                    verification_warning=self._verification_warning(),
                    reference_text=ctx.reference_line,
                    shortlist=shortlist_enabled,
                    stale_bottlenecks=stale,
                    )
                self._remember_diagnosis(diagnosis_key, diagnosis)
                if diagnosis.bottleneck == selection.NO_LAUNCHER_BOTTLENECK:
                    self.agent_logger.info(
                        "No launcher bottleneck; collecting kernel NCU detail."
                        )
                    measurement = await measure(force_kernel=True)
                    diagnosis = await selection.diagnose(
                        kb=self.knowledge,
                        chat=self.chat,
                        measurement=measurement,
                        code=current_code,
                        driver_code=self.test_code,
                        gpu_info=self.gpu_info,
                        folder=self.folder,
                        step=self.step_count,
                        logger=self.agent_logger,
                        model=self.model,
                        history=self._diagnosis_history(),
                        verification_warning=self._verification_warning(),
                        reference_text=ctx.reference_line,
                        shortlist=shortlist_enabled,
                        stale_bottlenecks=stale,
                        )
            choice = None
            if self.continuation.pending is not None:
                # Continuation step: the model judged the strategy
                # unexhausted on this code, so measurement and diagnosis
                # were reused from cache and the strategy stays fixed.
                # The code did not change, so both remain valid; only the
                # generation runs, carrying the previous attempt's diff
                # and analysis through the existing retry context.
                cont_choice, cont_diagnosis = self.continuation.pending
                self.continuation.pending = None
                if (
                    cont_diagnosis.bottleneck == diagnosis.bottleneck
                    ):
                    choice = cont_choice
                    self.agent_logger.info(
                        f"Step {self.step_count}: continuation step - "
                        f"regenerating with {choice.name} under the same "
                        f"diagnosis {diagnosis.bottleneck}; selection is "
                        "skipped."
                        )
                else:
                    # The reused diagnosis moved (stale reroute or a
                    # re-diagnose): the continuation is stale with it.
                    self.continuation.rounds = 0
                    self.continuation.analysis = ""
            if choice is None:
                choice = await self._choose_under(
                    ctx, diagnosis, measurement, shortlist_enabled
                    )
            if choice is None and shortlist_enabled:
                # The primary bottleneck's menu is empty. Try the ranked
                # alternatives before spending a whole step re-diagnosing.
                for alternative in diagnosis.alternatives:
                    alternative_diagnosis = replace(
                        diagnosis,
                        bottleneck=alternative.bottleneck,
                        confidence=alternative.confidence,
                        reason=alternative.reason,
                        alternatives=(),
                        )
                    choice = await self._choose_under(
                        ctx,
                        alternative_diagnosis,
                        measurement,
                        shortlist_enabled,
                        diagnosis_reason=alternative.reason,
                        confidence=alternative.confidence,
                        )
                    if choice is not None:
                        shortlist_note = (
                            f"; primary bottleneck {diagnosis.bottleneck} "
                            "has no selectable strategy; used alternative "
                            f"{alternative.bottleneck}"
                            )
                        self.agent_logger.info(
                            f"Step {self.step_count}: "
                            f"{shortlist_note.lstrip('; ')}."
                            )
                        diagnosis = alternative_diagnosis
                        break
            if choice is None:
                # Nothing left under this diagnosis on this base: every
                # entry is exhausted, or the menu itself is empty. Mark it
                # stale so the next step looks from a different angle
                # instead of re-deriving the same bottleneck from the same
                # unchanged evidence and repeating the same dead end.
                stale_name = diagnosis.bottleneck
                if stale_name not in self.stale_bottlenecks:
                    self.stale_bottlenecks.add(stale_name)
                    self._count_stale_round(stale_name)
                    self.agent_logger.info(
                        f"Step {self.step_count}: diagnosis {stale_name} has no "
                        "entry left on this code version; it will not be "
                        "selected again until a commit changes the base."
                        )
            return measurement, diagnosis, choice, shortlist_note
        except Exception as exc:
            report = extract_error_report(exc)
            if selection.stopped_on_llm_fault(exc):
                # A budget/empty-reply/request fault says nothing about
                # whether the direction itself is workable: retry the same
                # step. A parse-error is a prompt/model problem, so it still
                # consumes one step without counting as a direction fault.
                self.faults.direction = 0
                parse_error = getattr(exc, "kb_stop", "") == "parse-error"
                stop_text = selection.repair_stop_text(exc, "direction")
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage="direction_llm",
                    error_kind="llm" if parse_error else "llm-service",
                    error_type=selection.direction_error_type(exc),
                    raw_error=str(exc),
                    report=report,
                    code=current_code,
                    )
                self.agent_logger.warning(
                    f"Step {self.step_count}: direction LLM fault: "
                    f"{stop_text}"
                    + (
                        ""
                        if parse_error
                        else "; retrying the same step without "
                        "consuming its budget."
                    )
                    )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=None,
                    technique=None,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    message=f"step {self.step_count}: {stop_text}",
                    node_id=self._node_id_now(),
                    parent=None,
                    )
                if parse_error:
                    self._save_state(self.step_count + 1)
                    return None
                self._note_service_outage(self.step_count)
                self._save_state(self.step_count)
                return "retry"
            if isinstance(exc, NetworkError):
                # A service outage is not a direction failure: retry the
                # same step without spending its budget.
                self.faults.direction = 0
                error_type = classify_error(exc)
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage="direction_network",
                    error_kind="network",
                    error_type=error_type,
                    raw_error=str(exc),
                    report=report,
                    code=current_code,
                    reason=getattr(exc, "reason", None),
                    full_error=getattr(exc, "full_message", None),
                    )
                self.agent_logger.warning(
                    f"Step {self.step_count}: {error_type}; retrying the "
                    "same step without consuming its budget."
                    )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=None,
                    technique=None,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    message=f"step {self.step_count}: {error_type}",
                    node_id=self._node_id_now(),
                    parent=None,
                    )
                self._note_service_outage(self.step_count)
                self._save_state(self.step_count)
                return "retry"
            if isinstance(exc, NcuError):
                # NCU failing is an instrumentation problem: it says
                # nothing about whether the direction can help.
                self.faults.direction = 0
                self.faults.ncu += 1
                if selection.is_deterministic_ncu_failure(str(exc)):
                    self.faults.ncu_deterministic += 1
                degraded_reason = self._ncu_degraded_stop_reason(ctx)
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage="direction_ncu",
                    error_kind="ncu",
                    error_type=selection.direction_error_type(exc),
                    raw_error=str(exc),
                    report=report,
                    code=current_code,
                    )
                self.agent_logger.warning(
                    f"Step {self.step_count}: NCU collection failed "
                    f"({self.faults.ncu}/"
                    f"{selection.NCU_FAILURE_LIMIT}, deterministic="
                    f"{self.faults.ncu_deterministic}); instrumentation "
                    "problem, not a direction fault."
                    )
                if degraded_reason:
                    return self._record_degraded_ncu_stop(degraded_reason)
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=None,
                    technique=None,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    message=f"step {self.step_count}: {report}",
                    node_id=self._node_id_now(),
                    parent=None,
                    )
                if self.faults.ncu >= selection.NCU_FAILURE_LIMIT:
                    raise RuntimeError(
                        f"NCU collection failed {self.faults.ncu} "
                        "times in a row (instrumentation unavailable, "
                        f"not a direction fault): {report}"
                        ) from exc
                self._save_state(self.step_count + 1)
                return None
            self.faults.direction += 1
            artifacts.log_error(
                self.folder,
                step=self.step_count,
                attempt=None,
                stage="direction",
                error_kind="direction",
                error_type=selection.direction_error_type(exc),
                raw_error=str(exc),
                report=report,
                code=current_code,
                )
            self.agent_logger.error(
                f"Step {self.step_count}: direction selection failed: {report}"
                )
            artifacts.log_step(
                self.folder,
                step=self.step_count,
                bottleneck=None,
                technique=None,
                outcome=artifacts.STEP_NO_CANDIDATE,
                message=f"step {self.step_count}: {report}",
                node_id=self._node_id_now(),
                parent=None,
                )
            if self.faults.direction >= selection.DIRECTION_FAILURE_LIMIT:
                raise RuntimeError(
                    "direction selection failed "
                    f"{self.faults.direction} times in a row: {report}"
                    ) from exc
            self._save_state(self.step_count + 1)
            return None
    async def _choose_under(
        self,
        ctx,
        diagnosis,
        measurement,
        shortlist_enabled: bool,
        *,
        diagnosis_reason: str = "",
        confidence: str = "",
        ):
        """One technique selection under one diagnosis.
        The three former in-loop copies of this 15-kwarg call differed
        only in which diagnosis they passed and whether the shortlist
        fields were filled; those differences are the parameters here.
        """
        exhausted = self._exhausted_entries()
        if getattr(config, "SEARCH_ROTATE_ON_EXPLORATION", False):
            exhausted = self._rotate_exhausted(diagnosis, exhausted)
        return await selection.choose_technique(
            kb=self.knowledge,
            chat=self.chat,
            diagnosis=diagnosis,
            measurement=measurement,
            code=ctx.current_code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            folder=self.folder,
            step=self.step_count,
            logger=self.agent_logger,
            model=self.model,
            previous_technique=self.last_technique or "",
            gpu_sm=self.gpu_sm,
            history=self._technique_history(),
            tried_on_version=frozenset(self.tried_on_version),
            verification_warning=self._verification_warning(),
            failure_notes=self._failure_notes(),
            reference_text=ctx.reference_line,
            exhausted=exhausted,
            diagnosis_reason=(
            diagnosis_reason
            or (diagnosis.reason if shortlist_enabled else "")
            ),
            confidence=confidence or (diagnosis.confidence if shortlist_enabled else ""),
            alternatives=(
            diagnosis.alternatives
            if shortlist_enabled and not diagnosis_reason
            else ()
            ),
            exhausted_fallback=bool(diagnosis.alternatives),
            p1_stale_steps=int(getattr(self, "p1_stale_steps", 0) or 0),
            )
    async def _candidate_phase(
        self,
        ctx,
        measure,
        diagnosis,
        choice,
        measurement,
        base_code,
        base_id,
        base_path,
        base_e2e,
        base_profile,
        base_features,
        base_opcode_counts,
        fallback_note,
        ):
        """Generate, repair and observe one candidate.
        None — the step is spent (the failure is already logged, counted
        and checkpointed). "retry" — a service outage, the same step must
        re-run. Otherwise ``(validation, record, decision_baseline,
        near_gate_note, identical_note, fallback_note, vacuity_note)`` —
        the notes the decision phase stamps on the step row.
        """
        ctx.archive_evidence = None
        # A deterministic fallback (no usable LLM answer) must be visible
        # on this step's row, not only in error_events.jsonl. The note
        # names WHICH stage fell back (bottleneck or technique) and WHAT
        # the fallback picked, so the row reads as a decision record, not
        # a bare "fallback" tag. The caller's note already carries the
        # shortlist note; extend, never replace.
        fallback_reason = ""
        if diagnosis.fallback:
            fallback_reason = (
                f"bottleneck chosen by menu order "
                f"({diagnosis.bottleneck}): {diagnosis.fallback}"
                )
        elif choice is not None and choice.fallback:
            fallback_reason = (
                f"technique chosen by menu order "
                f"({choice.name}): {choice.fallback}"
                )
        if fallback_reason:
            fallback_note = f"; fallback: {fallback_reason}" + fallback_note
            self.agent_logger.warning(
                f"Step {self.step_count}: {fallback_reason}; "
                "continued with the deterministic choice."
                )
            # Keep the warning on the commit row itself: a separate row would
            # duplicate the measurement in the per-step statistics.
        vacuity_note = (
            "; WARNING: UNVERIFIED (vacuous driver), "
            "the speedup is not a real gain"
            if self.vacuous
            else ""
            )
        step_phase = "generate"
        identical_note = ""
        large_step = self._large_step_allowed(diagnosis, measurement)
        sample_count = max(
            1, int(getattr(config, "SEARCH_SAMPLE_COUNT", 1))
            )

        async def call_generate(**extra):
            return await selection.generate(
                kb=self.knowledge,
                chat=self.chat,
                diagnosis=diagnosis,
                measurement=measurement,
                choice=choice,
                code=base_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=self.step_count,
                logger=self.agent_logger,
                commit_rule=selection.commit_rule_text(),
                verification_warning=self._verification_warning(),
                attempt_context=self._attempt_context(choice.name),
                attempt_diff=self._attempt_diff(choice.name),
                attempt_close=self._attempt_was_close(choice.name),
                continuation_analysis=self.continuation.analysis,
                reference_text=ctx.reference_line,
                failure_notes=self._generation_failure_notes(),
                large_step=large_step,
                **extra,
                )

        async def call_repair(code, guard_issue):
            return await selection.repair_until_valid(
                evaluator=self.evaluator,
                chat=self.chat,
                kb=self.knowledge,
                driver_path=self.test_code_path,
                gpu_sm=self.gpu_sm,
                code=code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                folder=self.folder,
                step=self.step_count,
                bottleneck=diagnosis.bottleneck,
                technique=choice.name,
                logger=self.agent_logger,
                route=diagnosis.route.value,
                target_kernel=diagnosis.target_kernel or "",
                precheck_issue=guard_issue or "",
                )

        try:
            if sample_count <= 1:
                candidate_code = await call_generate()
                if large_step:
                    self._note_large_step_generated(choice)
                identical_note = self._identical_generation_note(
                    choice.name, candidate_code
                    )
                guard_issue = cheating_guard.check(candidate_code)
                if guard_issue:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: anti-cheat: {guard_issue}"
                        )
                step_phase = "repair"
                validation = await call_repair(
                    candidate_code, guard_issue
                    )
            else:
                samples = []
                seen_hashes = set()
                duplicates = 0
                last_error = None
                last_error_phase = "generate"
                generated_any = False

                def is_service_fault(exc):
                    return isinstance(exc, NetworkError) or (
                        selection.stopped_on_llm_fault(exc)
                        and getattr(exc, "kb_stop", "") != "parse-error"
                        )

                def warn_sample(index, exc):
                    report = extract_error_report(exc)
                    self.agent_logger.warning(
                        f"Step {self.step_count}: sample {index} failed "
                        f"({type(exc).__name__}: {report[:200]}); "
                        "continuing."
                        )

                for sample_index in range(sample_count):
                    step_phase = "generate"
                    try:
                        sample_code = await call_generate(
                            sample_index=sample_index,
                            sample_count=sample_count,
                            )
                    except Exception as exc:
                        if is_service_fault(exc):
                            raise
                        last_error = exc
                        last_error_phase = step_phase
                        warn_sample(sample_index, exc)
                        continue
                    generated_any = True
                    code_hash = hashlib.sha256(
                        sample_code.encode("utf-8")
                        ).hexdigest()
                    if code_hash in seen_hashes:
                        duplicates += 1
                        self.agent_logger.warning(
                            f"Step {self.step_count}: sample "
                            f"{sample_index} duplicate generated code; "
                            "skipping validation."
                            )
                        continue
                    seen_hashes.add(code_hash)
                    guard_issue = cheating_guard.check(sample_code)
                    if guard_issue:
                        self.agent_logger.warning(
                            f"Step {self.step_count}: anti-cheat: "
                            f"{guard_issue}"
                            )
                    step_phase = "repair"
                    try:
                        sample_validation = await call_repair(
                            sample_code, guard_issue
                            )
                    except Exception as exc:
                        if is_service_fault(exc):
                            raise
                        last_error = exc
                        last_error_phase = step_phase
                        warn_sample(sample_index, exc)
                        continue
                    samples.append(
                        (sample_index, sample_code, sample_validation)
                        )
                if large_step and generated_any:
                    self._note_large_step_generated(choice)
                if not samples:
                    step_phase = last_error_phase
                    if last_error is None:
                        last_error = RuntimeError(
                            "all generation samples failed"
                            )
                    raise last_error
                chosen = samples[0]
                for sample in samples[1:]:
                    if sample[2].e2e_ms < chosen[2].e2e_ms:
                        chosen = sample
                chosen_index, candidate_code, validation = chosen
                identical_note = self._identical_generation_note(
                    choice.name, candidate_code
                    )
                self.agent_logger.info(
                    f"Step {self.step_count}: sampled {sample_count} "
                    f"candidates: valid={len(samples)} "
                    f"duplicate={duplicates} chose=sample{chosen_index} "
                    f"(e2e={validation.e2e_ms:.6f} ms)"
                    )
                for sample_index, _sample_code, sample_validation in samples:
                    if sample_index == chosen_index:
                        continue
                    if sample_validation.code == validation.code:
                        continue
                    try:
                        saved = artifacts.save_attempt_code(
                            self.folder,
                            self.step_count,
                            f"{choice.name}_sample{sample_index}",
                            sample_validation.code,
                            )
                        self.agent_logger.info(
                            f"Step {self.step_count}: saved non-selected "
                            f"sample {sample_index} to {saved}"
                            )
                    except Exception as exc:
                        self.agent_logger.warning(
                            f"Step {self.step_count}: could not save sample "
                            f"{sample_index}: {exc}"
                            )
                    if (
                        getattr(config, "SEARCH_ARCHIVE_ENABLED", False)
                        and getattr(config, "SEARCH_SAMPLE_ARCHIVE", False)
                    ):
                        self._archive_sample_candidate(
                            sample_index=sample_index,
                            choice=choice,
                            diagnosis=diagnosis,
                            validation=sample_validation,
                            base_node_id=base_id,
                            base_e2e=base_e2e,
                        )
        except Exception as exc:
            report = extract_error_report(exc)
            if isinstance(exc, NetworkError) or (
                selection.stopped_on_llm_fault(exc)
                and getattr(exc, "kb_stop", "") != "parse-error"
            ):
                # The candidate was generated but never judged; retry the
                # same step without spending its budget.
                self.tried_on_version.discard(choice.name)
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage=(
                        f"{step_phase}_network"
                        if isinstance(exc, NetworkError)
                        else f"{step_phase}_llm"
                    ),
                    error_kind=(
                        "network"
                        if isinstance(exc, NetworkError)
                        else "llm-service"
                    ),
                    error_type=classify_error(exc),
                    raw_error=str(exc),
                    report=report,
                    code=ctx.current_code,
                    reason=getattr(exc, "reason", None),
                    full_error=getattr(exc, "full_message", None),
                    )
                stop_text = selection.repair_stop_text(exc, step_phase)
                self.agent_logger.warning(
                    f"Step {self.step_count}: {classify_error(exc)}; "
                    "retrying the same step without consuming its budget."
                    )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    attempts=(
                    max(1, exc.kb_attempts)
                    if getattr(exc, "kb_attempts", None)
                    else 0
                    ),
                    message=(
                    f"step {self.step_count}: {stop_text}: {report}"
                    f"{fallback_note}"
                    ),
                    node_id=self._node_id_now(),
                    parent=None,
                    )
                self._note_service_outage(self.step_count)
                self._save_state(self.step_count)
                return "retry"
                # A failed or empty reply is a fault of the request, not of
                # the candidate: it must not be counted as a compile failure.
            failure_kind = (
                "llm"
                if selection.stopped_on_llm_fault(exc)
                else classify_failure(exc).value
                )
            self._record_attempt(choice.name, kind=failure_kind)
            if step_phase == "generate":
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage=(
                    "generate_llm"
                    if getattr(exc, "kb_stop", "") == "empty-response"
                    else "generate"
                    ),
                    error_kind=failure_kind,
                    error_type=classify_error(exc),
                    raw_error=str(exc),
                    report=report,
                    code=ctx.current_code,
                    )
            if step_phase != "generate" and not selection.stopped_on_llm_fault(
                exc
                ):
                # A generation/format failure is an LLM fault, not a
                # strike against the technique's validity, and so is a
                # repair cut short by a failed or code-less reply. A
                # candidate that used its repairs and still failed
                # validation counts as an implementation failure for that
                # technique.
                self.techniques.fails[choice.name] = (
                    self.techniques.fails.get(choice.name, 0) + 1
                    )
            stop_text = selection.repair_stop_text(exc, step_phase)
            self.lessons.append(
                f"step {self.step_count} {choice.name}: "
                f"{stop_text} ({report[:200]})"
                )
            self.agent_logger.error(
                f"Step {self.step_count} applying '{choice.name}' failed: "
                f"{stop_text}. {report}"
                )
            artifacts.log_step(
                self.folder,
                step=self.step_count,
                bottleneck=diagnosis.bottleneck,
                technique=choice.name,
                outcome=artifacts.STEP_NO_CANDIDATE,
                attempts=(
                max(1, exc.kb_attempts)
                if getattr(exc, "kb_attempts", None)
                else 0
                ),
                message=(
                f"step {self.step_count}: {stop_text}: {report}"
                f"{fallback_note}{identical_note}"
                ),
                node_id=self._node_id_now(),
                parent=None,
                )
            self._save_state(self.step_count + 1)
            return None
            # Observation is written before the candidate binary is removed:
            # the mechanism check needs the compiled SASS.
        if getattr(config, "SEARCH_ARCHIVE_ENABLED", False):
            ctx.archive_evidence = self._archive_evidence(
                choice, validation
                )
        record = None
        if getattr(config, "CANDIDATE_PROFILE", False):
            async def observe(code, e2e_ms, binary_path):
                return await selection.observe_candidate(
                    folder=self.folder,
                    step=self.step_count,
                    strategy=choice.name,
                    kind=choice.kind,
                    code=code,
                    base_code=base_code,
                    base_id=base_id,
                    base_path=self._relative_attempt_path(base_path),
                    base_e2e=base_e2e,
                    incumbent_e2e=ctx.current_e2e,
                    e2e_ms=e2e_ms,
                    binary_path=binary_path,
                    driver_path=self.test_code_path,
                    ncu_driver_path=self.ncu_driver_path,
                    gpu_sm=self.gpu_sm,
                    profiler=self.profiler,
                    logger=self.agent_logger,
                    chat=self.chat,
                    bottleneck=diagnosis.bottleneck,
                    base_summary=(
                    base_profile or measurement.ncu_summary
                    ),
                    base_kernels=measurement.ncu_kernels,
                    base_features=base_features,
                    gate=self.commit_gate,
                    kb_members=self.knowledge,
                    base_opcode_counts=base_opcode_counts,
                    node_id=base_id,
                    parent=None,
                    )
            try:
                record = await observe(
                    validation.code,
                    validation.e2e_ms,
                    validation.binary_path,
                    )
                self.agent_logger.info(
                    f"Step {self.step_count}: candidate observed "
                    f"(status={record.get('status')}, "
                    f"profile_ok={record.get('profile_ok')}, "
                    f"mechanism={record.get('mechanism', {}).get('delivered')})"
                    )
            except Exception as exc:
                self.agent_logger.warning(
                    f"Step {self.step_count}: candidate observation "
                    f"failed ({type(exc).__name__}: {exc}); continuing "
                    "with the validated candidate."
                    )
                # A single timing near the gate can flip the decision: measure
                # both versions a few times and judge on the medians. The
                # candidate binary is removed below, so this must run first.
        decision_baseline = ctx.current_e2e
        near_gate_note = ""
        if getattr(config, "NEAR_GATE_REMEASURE", False):
            single_speedup = ctx.current_e2e / validation.e2e_ms
            if (
                config.NEAR_GATE_LOW
                <= single_speedup
                <= config.NEAR_GATE_HIGH
                ):
                try:
                    candidate_median = await self.evaluator.measure_binary(
                        validation.binary_path, config.NEAR_GATE_RUNS
                        )
                    incumbent_median = await self.evaluator.measure_source(
                        self._incumbent_path(), config.NEAR_GATE_RUNS
                        )
                except Exception as exc:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: near-gate re-measurement "
                        f"failed ({type(exc).__name__}: {exc}); using the "
                        "single validation timing."
                        )
                else:
                    decision_baseline = incumbent_median
                    validation = replace(
                        validation, e2e_ms=candidate_median
                        )
                    near_gate_note = (
                        f"; near-gate medians over "
                        f"{config.NEAR_GATE_RUNS} runs: candidate "
                        f"{candidate_median:.6f} ms, incumbent "
                        f"{incumbent_median:.6f} ms (single run: "
                        f"{single_speedup:.3f}x)"
                        )
                    self.agent_logger.info(
                        f"Step {self.step_count}{near_gate_note}"
                        )
        return (
            validation,
            record,
            decision_baseline,
            near_gate_note,
            identical_note,
            fallback_note,
            vacuity_note,
            )
    async def _decision_phase(
        self,
        ctx,
        diagnosis,
        choice,
        measurement,
        validation,
        record,
        decision_baseline,
        base_path,
        base_features,
        base_opcode_counts,
        fallback_note,
        near_gate_note,
        identical_note,
        vacuity_note,
        base_node_id=None,
        archive_evidence=None,
        ):
        """Record the attempt and either commit or schedule continuation."""
        # The candidate binary stays alive for the cold restart probe and
        # any archive gate; it is removed before returning.
        base_node_id = base_node_id or self._node_id_now()
        if archive_evidence is None:
            archive_evidence = getattr(ctx, "archive_evidence", None)
        # A validated candidate counts as an implemented try for this
        # technique on this code version; the entry stays selectable.
        # Both records are written only after validation, so a compile or
        # numerics failure leaves the entry selectable on this version.
        self.tried_on_version.add(choice.name)
        self.version_attempts[choice.name] = (
            self.version_attempts.get(choice.name, 0) + 1
            )
        self.techniques.attempts[choice.name] = (
            self.techniques.attempts.get(choice.name, 0) + 1
            )
        # The streak is evidence about THIS base; stamp it so a later
        # commit does not carry it over to a kernel it never saw.
        if self.techniques.streak_base.get(choice.name) != self.version_count:
            self.techniques.uncommitted[choice.name] = 0
            self.techniques.streak_base[choice.name] = self.version_count
        self.techniques.uncommitted[choice.name] = (
            self.techniques.uncommitted.get(choice.name, 0) + 1
            )
        # Producing a valid candidate clears this technique's failure
        # streak even if the candidate is too slow to commit.
        self.techniques.fails.pop(choice.name, None)
        # Same streak, one level up: how long this diagnosis has gone
        # without producing a faster kernel on this base. It bounds how
        # many entries one diagnosis may burn before the step looks from
        # a different angle, so a menu with many entries cannot hold the
        # loop on a dead end for as many steps as it has entries.
        if (
            self.bottlenecks.streak_base.get(diagnosis.bottleneck)
            != self.version_count
            ):
            self.bottlenecks.uncommitted[diagnosis.bottleneck] = 0
            self.bottlenecks.streak_base[diagnosis.bottleneck] = (
                self.version_count
                )
        self.bottlenecks.uncommitted[diagnosis.bottleneck] = (
            self.bottlenecks.uncommitted.get(diagnosis.bottleneck, 0) + 1
            )
        if (
            config.MAX_ATTEMPTS_PER_BOTTLENECK > 0
            and self.bottlenecks.uncommitted[diagnosis.bottleneck]
            >= config.MAX_ATTEMPTS_PER_BOTTLENECK
            ):
            self.stale_bottlenecks.add(diagnosis.bottleneck)
            self._count_stale_round(diagnosis.bottleneck)
            self.agent_logger.info(
                f"Step {self.step_count}: diagnosis "
                f"{diagnosis.bottleneck} has gone "
                f"{self.bottlenecks.uncommitted[diagnosis.bottleneck]} "
                "candidates without a faster kernel on this code "
                "version; moving to a different angle next step."
                )
        speedup = decision_baseline / validation.e2e_ms
        gate_baseline = decision_baseline
        if getattr(config, "SEARCH_GATE_VS_BEST", False):
            best_e2e = getattr(self, "best_e2e", None)
            if best_e2e is not None and not isinstance(best_e2e, bool):
                try:
                    best_value = float(best_e2e)
                except (TypeError, ValueError):
                    best_value = None
            else:
                best_value = None
            if best_value is not None and best_value < gate_baseline:
                gate_baseline = best_value
                self.agent_logger.info(
                    f"Step {self.step_count}: gate vs best "
                    f"(best={gate_baseline:.6f}ms, "
                    f"base={decision_baseline:.6f}ms)"
                )
        gate_speedup = gate_baseline / validation.e2e_ms
        seed_speedup = self.initial_e2e / validation.e2e_ms
        candidate_e2e = validation.e2e_ms
        self._note_node_attempt(
            base_node_id, choice.name, self.step_count, speedup
            )
        can_commit = gate_speedup > self.commit_gate
        cold_rejected = False
        if can_commit and getattr(config, "COLD_RESTART_PROBE", False):
            if not await self._cold_restart_gate(
                validation, context="commit"
            ):
                cold_rejected = True
                can_commit = False
        if can_commit and getattr(config, "RECOMPUTE_PROBE", False):
            # The driver verifies with fresh tensors but times repeated
            # calls with the same arguments, so a commit-worthy
            # candidate must also be shown to recompute on every call.
            try:
                recomputes = await self.evaluator.recomputes_on_repeat(
                    validation.code, self.folder
                    )
            except Exception as exc:
                self.agent_logger.warning(
                    f"Step {self.step_count}: recompute probe could not "
                    f"run ({type(exc).__name__}: {exc}); continuing."
                    )
                recomputes = None
            if recomputes is False:
                lesson = (
                    f"step {self.step_count} {choice.name}: REJECTED - "
                    "it passed verification but did not rewrite its "
                    "output when called again with the same arguments. "
                    "The work must be recomputed on every call; do not "
                    "cache or skip results across calls."
                    )
                self.lessons.append(lesson)
                self._record_attempt(choice.name, kind="contract")
                self.agent_logger.error(
                    f"Step {self.step_count}: candidate rejected by the "
                    f"recompute probe: {lesson}"
                    )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    outcome=artifacts.STEP_NO_CANDIDATE,
                    message=f"step {self.step_count}: {lesson}",
                    node_id=self._node_id_now(),
                    parent=None,
                    )
                Path(validation.binary_path).unlink(missing_ok=True)
                self._note_p1_stale_step(diagnosis, committed=False)
                self._save_state(self.step_count + 1)
                return
            if recomputes:
                self.agent_logger.info(
                    f"Step {self.step_count}: recompute probe passed "
                    f"({validation.e2e_ms:.6f} ms with the output "
                    "cleared before every call)."
                    )
            elif recomputes is None:
                self.agent_logger.warning(
                    f"Step {self.step_count}: recompute probe returned "
                    "no verdict; the commit is not confirmed by it."
                    )
        if can_commit:
            ctx.current_code = validation.code
            ctx.current_e2e = candidate_e2e
            self._note_p1_stale_step(diagnosis, committed=True)
            commit_audit, relabeled_to = await self._commit_audit(
                record, diagnosis, choice, speedup
                )
            # A relabel corrects every label the commit carries (see
            # the comment at the attribution below): the counters are
            # kept under the strategy that actually produced the
            # speedup, because the selection menu reads them.
            attributed = relabeled_to or choice.name
            self.techniques.commits[attributed] = (
                self.techniques.commits.get(attributed, 0) + 1
                )
            if relabeled_to and relabeled_to != choice.name:
                self.techniques.uncommitted.pop(relabeled_to, None)
                self.techniques.streak_base.pop(relabeled_to, None)
                self.techniques.uncommitted.pop(choice.name, None)
                self.techniques.streak_base.pop(choice.name, None)
                self.bottlenecks.uncommitted.pop(diagnosis.bottleneck, None)
                self.bottlenecks.streak_base.pop(diagnosis.bottleneck, None)
                self.bottlenecks.commits[diagnosis.bottleneck] = (
                    self.bottlenecks.commits.get(diagnosis.bottleneck, 0) + 1
                    )
                # A new version is a new kernel: the experiments run on the
                # old code, and the lessons drawn from them, no longer apply.
            self._store_node_scope(base_node_id or self.current_node_id)
            self.tried_on_version.clear()
            self.version_attempts.clear()
            self.lessons.clear()
            self.large_step_count = 0
            # Nor does a diagnosis ruled out on the old base: the code
            # that comes out of this commit can expose the same
            # bottleneck again, this time with room to act on it.
            self.stale_bottlenecks.clear()
            self._reset_stale_rounds()
            # technique_fails is deliberately NOT cleared here. It counts
            # implement failures for an entry that has never produced a
            # valid candidate; a commit by a different technique does not
            # make those failures go away. The streak ends only when that
            # technique itself yields a valid candidate (see above).
            new_version = self.version_count
            new_node_id = f"V{new_version}"
            node_action = Action.small(
                attributed, diagnosis.bottleneck, self.step_count
                )
            node_stats = NodeStats().to_dict()
            artifacts.commit_version(
                self.folder,
                step=self.step_count,
                version=new_version,
                code=validation.code,
                e2e_ms=candidate_e2e,
                bottleneck=diagnosis.bottleneck,
                technique=attributed,
                message=(
                f"passed, speedup {speedup:.2f}x "
                f"({seed_speedup:.2f}x vs seed){commit_audit}"
                ),
                node_id=new_node_id,
                parent=base_node_id,
                action=node_action,
                node_stats=node_stats,
                )
            self.version_count += 1
            self.current_node_id = new_node_id
            self._store_node_scope(new_node_id)
            self._upsert_node(
                self._node_record(
                    new_node_id,
                    parent=base_node_id,
                    action=node_action,
                    step=self.step_count,
                    e2e_ms=candidate_e2e,
                    code_path=f"V{new_version}/init.cu",
                    stats=node_stats,
                    )
                )
            self._note_node_commit(
                base_node_id, attributed, self.step_count
                )
            self._record_node_reward(
                base_node_id, outcome="committed", speedup=speedup
                )
            if self.best_e2e is None or candidate_e2e < self.best_e2e:
                self.best_node_id = new_node_id
                self.best_e2e = candidate_e2e
            self._record_attempt(
                attributed,
                kind="committed",
                speedup=speedup,
                committed=True,
                version=self.version_count - 1,
                )
            self._save_attempt_snapshot(
                attributed, validation.code, base_path
                )
            self._prune_backups(validation.code, candidate_e2e)
            self.current_e2e = candidate_e2e
            if "commit audit WARNING" in commit_audit:
                self.agent_logger.warning(
                    f"Step {self.step_count}: {commit_audit.lstrip('; ')}"
                    )
            else:
                self.agent_logger.info(
                    f"Step {self.step_count}: new best "
                    f"{candidate_e2e:.6f} ms e2e "
                    f"({speedup:.2f}x vs previous) via {attributed}"
                    f"{commit_audit}"
                    )
            artifacts.log_step(
                self.folder,
                step=self.step_count,
                bottleneck=diagnosis.bottleneck,
                technique=attributed,
                outcome=artifacts.STEP_COMMITTED,
                attempts=validation.attempt,
                e2e_ms=candidate_e2e,
                speedup=speedup,
                message=(
                f"step {self.step_count}: passed, committed "
                f"V{self.version_count - 1}, speedup {speedup:.2f}x "
                f"({seed_speedup:.2f}x vs seed){fallback_note}"
                f"{identical_note}{vacuity_note}"
                f"{near_gate_note}{commit_audit}"
                ),
                node_id=new_node_id,
                parent=base_node_id,
                )
        else:
            self._note_p1_stale_step(diagnosis, committed=False)
            if cold_rejected:
                lesson = (
                    f"step {self.step_count} {choice.name}: rejected by the "
                    "cold restart probe - the same compiled binary failed "
                    "verification on an independent process."
                )
            elif speedup > 1.0:
                # Correct and measured faster, but under the gate. That
                # is not a failed direction - though a single timing this
                # close to 1.0x can also be run-to-run noise, so say only
                # what was measured and leave the direction open. When
                # the version to beat's speed-of-light metric is
                # saturated, a difference this small is measurement noise.
                saturation = selection.attribution.binding_saturation(
                    measurement.ncu_summary
                    )
                if (
                    saturation is not None
                    and saturation >= selection.attribution.SATURATION_LIMIT
                    ):
                    lesson = (
                        f"step {self.step_count} {choice.name}: correct, "
                        f"measured {speedup:.2f}x, not committed - the "
                        f"version to beat's speed-of-light metric is "
                        f"already at {saturation:.1f}%, so a difference "
                        "this small is measurement noise; do not treat it "
                        "as a direction"
                        )
                else:
                    lesson = (
                        f"step {self.step_count} {choice.name}: correct, "
                        f"measured {speedup:.2f}x faster, below the "
                        f"{self.commit_gate:g}x commit gate so not "
                        "committed - a small gain or timing noise; this "
                        "direction is not ruled out"
                        )
            else:
                lesson = self._slower_lesson(choice.name, speedup, record)
            if validation.first_error:
                lesson += (
                    "; its first attempt failed with "
                    f"{validation.first_error[:200]}"
                    )
            self.lessons.append(lesson)
            self._record_attempt(
                choice.name, kind="no_commit", speedup=speedup
                )
            self._record_node_reward(
                base_node_id, outcome="no_commit", speedup=speedup
                )
            self._save_attempt_snapshot(
                choice.name, validation.code, base_path
                )
            self.agent_logger.info(
                f"Step {self.step_count}: candidate below commit threshold "
                f"({candidate_e2e:.6f} vs {ctx.current_e2e:.6f} ms e2e, "
                f"{speedup:.3f}x < {self.commit_gate:g}x); "
                "keeping current code."
                )
            artifacts.log_step(
                self.folder,
                step=self.step_count,
                bottleneck=diagnosis.bottleneck,
                technique=choice.name,
                outcome=artifacts.STEP_NO_COMMIT,
                attempts=validation.attempt,
                e2e_ms=candidate_e2e,
                speedup=speedup,
                message=(
                f"step {self.step_count}: passed, no commit, "
                f"speedup {speedup:.3f}x "
                f"< {self.commit_gate:g}x gate "
                f"({seed_speedup:.2f}x vs seed){fallback_note}"
                f"{identical_note}{near_gate_note}"
                + (
                "; cold restart probe failed"
                if cold_rejected
                else ""
                )
                ),
                node_id=self._node_id_now(),
                parent=None,
                )
            if getattr(config, "SEARCH_ARCHIVE_ENABLED", False):
                archive_allowed = True
                if getattr(config, "ARCHIVE_COLD_RESTART_GATE", False):
                    archive_allowed = await self._cold_restart_gate(
                        validation, context="archive"
                    )
                if archive_allowed:
                    self._maybe_archive_candidate(
                        choice=choice,
                        diagnosis=diagnosis,
                        validation=validation,
                        record=record,
                        evidence=archive_evidence,
                        base_node_id=base_node_id,
                        decision_baseline=decision_baseline,
                        ctx=ctx,
                        speedup=speedup,
                        )
        Path(validation.binary_path).unlink(missing_ok=True)
        if not can_commit:
            self._keep_backup(
                choice, validation, ctx.current_code, ctx.current_e2e, record
                )
            await self._maybe_schedule_continuation(
                record,
                diagnosis,
                choice,
                measurement,
                candidate_code=validation.code,
                )
        else:
            # A commit invalidates any pending continuation: the code,
            # the diagnosis and the menu all move with the new version.
            self.continuation.pending = None
            self.continuation.rounds = 0
            self.continuation.analysis = ""
        self._save_state(self.step_count + 1)
