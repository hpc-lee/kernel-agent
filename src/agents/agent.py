"""Single-shape KernelAgent: initialize / run / commit state machine."""
from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import time
from pathlib import Path

from ..config import config
from . import artifacts, selection
from .adapters import load_gpu_info
from .errors import NetworkError
from .execution import (
    KernelEvaluator,
    classify_error,
    classify_failure,
    extract_error_report,
)
from .knowledge import KnowledgeBase
from .llm import ChatModel, OpenAIChatModel
from .profiling import KernelProfiler

__all__ = ["KernelAgent", "COMMIT_SPEEDUP_THRESHOLD"]

COMMIT_SPEEDUP_THRESHOLD = config.COMMIT_SPEEDUP_THRESHOLD


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _StepLLMClock:
    """Start the step's LLM budget at the first LLM call, not at step start.

    GPU/NCU/compile time between LLM calls still passes while the deadline
    runs, but time before the first call (measuring the seed) does not.
    """

    def __init__(self, budget_s: float):
        self._budget_s = budget_s
        self._deadline: float | None = None

    def __call__(self) -> float | None:
        if self._budget_s <= 0:
            return None
        if self._deadline is None:
            self._deadline = time.monotonic() + self._budget_s
        return self._deadline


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
        candidate = self.test_code_path.parent / "ncu_driver.cpp"
        self.ncu_driver_path = candidate if candidate.exists() else None
        self._freeze_harness()
        self.test_code = self.test_code_path.read_text()
        self.init_code_path = Path(init_code_path)
        self.init_code = self.init_code_path.read_text()

        self.gpu_info = load_gpu_info(gpu_model, gpu_form_factor)
        self.knowledge = knowledge or KnowledgeBase.load()
        # Optional operator-family playbook, keyed by the task directory name.
        self.operator_family = self.knowledge.family_for(
            self.test_code_path.parent.name
        )
        self.chat = chat or OpenAIChatModel(
            model, self.agent_logger, trace_dir=self.folder
        )
        self.profiler = profiler or KernelProfiler(self.agent_logger)
        self.evaluator = evaluator or KernelEvaluator(
            self.test_code_path, gpu_sm, self.agent_logger
        )

        self.num_iterations = config.NUM_ITERATIONS
        self.initial_e2e = None
        self.version_count = 0
        self.step_count = 0
        self.last_technique = None
        # Per-operator outcome record: techniques and bottlenecks already tried.
        self.technique_attempts: dict[str, int] = {}
        self.technique_commits: dict[str, int] = {}
        self.technique_fails: dict[str, int] = {}
        self.bottleneck_attempts: dict[str, int] = {}
        self.bottleneck_commits: dict[str, int] = {}
        self.last_bottleneck = None
        self.last_commit_step = 0
        self.direction_failures = 0
        # State of the CURRENT code version; cleared on every commit, because
        # a new version is a new kernel with a new profile.
        self.tried_on_version: set[str] = set()
        self.diagnosed_on_version: dict[str, int] = {}
        self.lessons: list[str] = []
        # Drought length at which the early-stop question is next asked;
        # None means "the configured EARLY_STOP_DROUGHT" (no ask declined yet
        # on this version).
        self.next_drought_ask = None
        # One medium-confidence stop per version is deferred by the grace
        # period; high-confidence stops still take effect immediately.
        self._medium_grace_used_on_version = False
        # True when the driver cannot tell a correct kernel from an empty one.
        self.vacuous = False
        # Fixed for every GPU: 1.05x by default (config/env override for
        # experiments). No per-GPU calibration may change the commit gate.
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)
        self._harness_changed_warned = False

    def _freeze_harness(self) -> None:
        """Copy the driver into the run folder and use only that copy.

        The source directory can be edited while a run is in progress (it was
        during the 2026-12-06 regression); compiling from disk would then mix
        two harness versions inside one run.
        """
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

    async def _confirm_speedup(
        self,
        candidate_binary: Path,
        incumbent_e2e: float,
        candidate_e2e: float,
    ) -> tuple[float, float, bool, str]:
        """Alternate incumbent/candidate re-runs and compare medians.

        Returns (incumbent, candidate, confirmed, note). On any problem the
        single measurements are returned with ``confirmed=False``: a valid
        candidate must not be lost because a confirmation re-run failed.
        """
        runs = config.COMMIT_CONFIRM_RUNS
        if runs <= 0:
            return incumbent_e2e, candidate_e2e, False, "confirmation disabled"
        incumbent_binary = getattr(self, "current_binary", None)
        if incumbent_binary is None or not Path(incumbent_binary).exists():
            return (
                incumbent_e2e,
                candidate_e2e,
                False,
                "no incumbent binary to re-run",
            )
        if not Path(candidate_binary).exists():
            return incumbent_e2e, candidate_e2e, False, "no candidate binary"
        incumbent_runs: list[float] = []
        candidate_runs: list[float] = []
        try:
            for _ in range(runs):
                incumbent_runs.append(
                    await self.evaluator.measure_binary(
                        Path(incumbent_binary),
                        job_name=f"step {self.step_count} confirm incumbent",
                    )
                )
                candidate_runs.append(
                    await self.evaluator.measure_binary(
                        Path(candidate_binary),
                        job_name=f"step {self.step_count} confirm candidate",
                    )
                )
        except Exception as exc:
            self.agent_logger.warning(
                f"Step {self.step_count}: commit confirmation failed ({exc}); "
                "using the single validation measurement."
            )
            return incumbent_e2e, candidate_e2e, False, "confirmation failed"
        return (
            statistics.median(incumbent_runs),
            statistics.median(candidate_runs),
            True,
            f"{runs} paired runs",
        )

    # ------------------------------------------------------------------
    async def initialize(self):
        """Validate the seed, repair if needed, write it back, commit V0."""
        original = self.init_code
        # The seed may need several repair rounds. Allow twice the per-step
        # LLM budget; without this, initialize() had no LLM bound at all.
        init_budget = config.STEP_LLM_BUDGET_S
        init_deadline = (
            time.monotonic() + 2 * init_budget if init_budget > 0 else None
        )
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
                deadline=init_deadline,
            )
        except Exception as exc:
            report = extract_error_report(exc)
            artifacts.log_step(
                self.folder,
                step=0,
                bottleneck=None,
                technique=None,
                success=False,
                message=f"step 0: initialization failed: {report}",
            )
            raise RuntimeError(
                "Initial kernel could not be made correct: "
                f"{selection.repair_stop_text(exc)}. "
                f"Last error: {report}"
            ) from exc

        # Keep the seed binary: commit confirmation re-runs the incumbent and
        # the candidate alternately, and the incumbent is this binary until
        # the first commit.
        self.current_binary = Path(validation.binary_path)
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

        artifacts.commit_version(
            self.folder,
            step=0,
            version=0,
            code=validation.code,
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
        )
        self.version_count = 1
        artifacts.log_step(
            self.folder,
            step=0,
            bottleneck=None,
            technique=None,
            success=True,
            message="initialization succeeded (seed)",
        )
        self.agent_logger.info(
            f"Initial e2e: {validation.e2e_ms:.6f} ms"
        )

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
            success=False,
            message=message,
        )

    def _verification_warning(self) -> str:
        """Warning prepended to model evidence on a vacuous operator."""
        return selection.VERIFICATION_WARNING if self.vacuous else ""

    # ------------------------------------------------------------------
    def _technique_history(self) -> dict:
        """name -> (attempts, commits, consecutive failures).

        Keys are names, not (bottleneck, name): a technique name is the
        implementation idea, so the same code change failed regardless of
        which diagnosis proposed it. A name shared by several bottlenecks
        therefore shares one history and one blacklist entry on purpose.
        """
        names = (
            set(self.technique_attempts)
            | set(self.technique_commits)
            | set(self.technique_fails)
        )
        return {
            name: (
                self.technique_attempts.get(name, 0),
                self.technique_commits.get(name, 0),
                self.technique_fails.get(name, 0),
            )
            for name in names
        }

    def _failure_notes(self, limit: int = 8) -> str:
        """Why recent attempts on this operator produced nothing runnable.

        The selection prompt used to omit these: ``lessons`` only reached the
        diagnosis prompt, so a technique could be picked again without any
        sight of the error that stopped it last time.
        """
        notes = [
            lesson
            for lesson in self.lessons[-limit:]
            if "COMPILATION ERROR" in lesson
            or "numerics" in lesson.lower()
            or "TIMEOUT" in lesson
        ]
        return "\n".join(f"- {note}" for note in notes)

    def _unexplored_routes(self) -> str:
        """Never-implemented menu entries under the current bottleneck."""
        bottleneck = self.last_bottleneck
        if not bottleneck:
            return ""
        history = self._technique_history()
        names: list[str] = []
        for technique in self.knowledge.techniques_for(
            bottleneck, self.gpu_sm
        ):
            names.append(technique.name)
        for combination in self.knowledge.combinations_for(
            bottleneck, self.gpu_sm
        ):
            names.append(combination.name)
        names = list(dict.fromkeys(names))
        if not names:
            return ""
        fresh = [
            name
            for name in names
            if history.get(name, (0, 0, 0))[0] == 0
            and name not in self.tried_on_version
        ]
        if not fresh:
            return ""
        return (
            "never implemented under this bottleneck: "
            + ", ".join(fresh)
            + f" ({len(fresh)} of {len(names)})"
        )

    def _diagnosis_history(self) -> str:
        """What this kernel already diagnosed, and what it produced."""
        lines = []
        for name, attempts in sorted(self.bottleneck_attempts.items()):
            commits = self.bottleneck_commits.get(name, 0)
            lines.append(f"- {name}: diagnosed {attempts} times, committed {commits}")
        if self.lessons:
            lines.append(
                "Candidates already tried on this code version without a "
                "commit (each line says why):"
            )
            lines.extend(f"- {lesson}" for lesson in self.lessons[-6:])
        return "\n".join(lines)

    def _excluded_bottlenecks(self, route) -> dict:
        """Categories that cannot produce a new experiment on this version.

        A category is closed when every entry under it was already tried on
        the current code, or when it was diagnosed BOTTLENECK_SWITCH_LIMIT
        times on this code with no commit.
        """
        history = self._technique_history()
        excluded = {}
        for bottleneck in self.knowledge.bottlenecks_for_route(route):
            name = bottleneck.name
            techniques, combinations = selection.menu_entries(
                self.knowledge,
                name,
                self.gpu_sm,
                exclude=self.tried_on_version,
                history=history,
            )
            if not techniques and not combinations:
                excluded[name] = (
                    "every strategy under it was already tried on this code "
                    "version"
                )
            elif (
                self.diagnosed_on_version.get(name, 0)
                >= selection.BOTTLENECK_SWITCH_LIMIT
            ):
                excluded[name] = (
                    f"diagnosed {self.diagnosed_on_version[name]} times on "
                    "this code version with no commit"
                )
        return excluded

    async def _check_early_stop(
        self,
        current_code: str,
        current_e2e: float,
        measurement=None,
        deadline: float | None = None,
        operator_type: str = "",
    ) -> selection.EarlyStopDecision:
        """Ask whether the current kernel is at its practical ceiling.

        The caller passes the measurement: after a commit it comes from the
        shared cache (so the next step reuses it); after a step with no commit
        the step's own measurement already describes the current code.
        """
        try:
            if measurement is None:
                measurement = await selection.measure_and_route(
                    current_code=current_code,
                    current_e2e=current_e2e,
                    folder=self.folder,
                    driver_path=self.test_code_path,
                    ncu_driver_path=self.ncu_driver_path,
                    gpu_sm=self.gpu_sm,
                    profiler=self.profiler,
                    logger=self.agent_logger,
                )
            result = await selection.should_stop_early(
                chat=self.chat,
                measurement=measurement,
                code=current_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                initial_e2e=self.initial_e2e,
                current_e2e=current_e2e,
                version_count=self.version_count,
                step=self.step_count,
                steps_since_commit=self.step_count - self.last_commit_step,
                # The ceiling judgement needs the gate and what the recent
                # uncommitted candidates measured, not only the drought length.
                commit_gate=self.commit_gate,
                recent_results="\n".join(
                    f"- {lesson}" for lesson in self.lessons[-6:]
                ),
                verification_warning=self._verification_warning(),
                deadline=deadline,
                unexplored_routes=self._unexplored_routes(),
                operator_type=operator_type,
                logger=self.agent_logger,
            )
        except Exception as exc:
            self.agent_logger.warning(
                f"Early-stop check failed: {exc}; continuing optimization."
            )
            return selection.EarlyStopDecision(
                stop=False, confidence="error", skipped=str(exc)
            )
        if isinstance(result, selection.EarlyStopDecision):
            return result
        # Tests and older callers may hand back a plain bool.
        return selection.EarlyStopDecision(
            stop=bool(result), confidence="unknown"
        )

    # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/."""
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        current_code = self.init_code
        current_e2e = self.initial_e2e
        # A measured profile is valid until the code (or the route) changes.
        measurement_cache: dict[str, selection.Measurement] = {}

        for iteration in range(self.num_iterations):
            self.step_count = iteration + 1
            self._refresh_commit_gate()
            self._warn_if_harness_changed()
            self.agent_logger.info(
                f"=== Step {self.step_count}/{self.num_iterations} "
                f"(current e2e: {current_e2e} ms) ==="
            )
            # Cap the LLM wall clock for this step; a hung gateway must not
            # stall the whole operator. The clock starts at the step's first
            # LLM call, so measuring/profiling the seed does not use budget.
            llm_clock = _StepLLMClock(config.STEP_LLM_BUDGET_S)

            async def measure(force_kernel: bool = False):
                # Key on the current code at call time, not on a snapshot from
                # the start of the step: after a commit this closure must
                # profile the committed version and let the next step reuse it.
                key = hashlib.sha256(
                    current_code.encode("utf-8")
                ).hexdigest() + (":kernel" if force_kernel else "")
                if key not in measurement_cache:
                    measurement_cache[key] = await selection.measure_and_route(
                        current_code=current_code,
                        current_e2e=current_e2e,
                        folder=self.folder,
                        driver_path=self.test_code_path,
                        ncu_driver_path=self.ncu_driver_path,
                        gpu_sm=self.gpu_sm,
                        profiler=self.profiler,
                        logger=self.agent_logger,
                        force_kernel=force_kernel,
                    )
                return measurement_cache[key]

            try:
                measurement = await measure()
                if (
                    measurement.route == selection.Route.LAUNCHER
                    and selection.bare_launcher(current_code)
                ):
                    # One bare launch with no host work: the non-kernel share
                    # is fixed harness overhead and no launcher fix exists.
                    # Do this before the exhaustion check: the kernel route
                    # may still have untried strategies.
                    self.agent_logger.info(
                        "Launcher route with a bare single launch; "
                        "diagnosing the kernel instead."
                    )
                    measurement = await measure(force_kernel=True)
                excluded = self._excluded_bottlenecks(measurement.route)
                if len(excluded) >= len(
                    self.knowledge.bottlenecks_for_route(measurement.route)
                ):
                    self.agent_logger.info(
                        "Every applicable strategy was tried on the current "
                        "version without a commit; stopping."
                    )
                    break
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
                    exclude=excluded,
                    verification_warning=self._verification_warning(),
                    deadline=llm_clock(),
                )
                if diagnosis.bottleneck == selection.NO_LAUNCHER_BOTTLENECK:
                    self.agent_logger.info(
                        "No launcher bottleneck; collecting kernel NCU detail."
                    )
                    measurement = await measure(force_kernel=True)
                    excluded = self._excluded_bottlenecks(measurement.route)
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
                        exclude=excluded,
                        verification_warning=self._verification_warning(),
                        deadline=llm_clock(),
                    )
                choice = await selection.choose_technique(
                    kb=self.knowledge,
                    chat=self.chat,
                    diagnosis=diagnosis,
                    measurement=measurement,
                    code=current_code,
                    driver_code=self.test_code,
                    gpu_info=self.gpu_info,
                    folder=self.folder,
                    step=self.step_count,
                    logger=self.agent_logger,
                    model=self.model,
                    previous_technique=self.last_technique or "",
                    gpu_sm=self.gpu_sm,
                    history=self._technique_history(),
                    exclude=frozenset(self.tried_on_version),
                    verification_warning=self._verification_warning(),
                    deadline=llm_clock(),
                    family=self.operator_family,
                    failure_notes=self._failure_notes(),
                )
            except Exception as exc:
                report = extract_error_report(exc)
                if selection.stopped_on_llm_fault(exc):
                    # A budget/empty-reply fault says nothing about whether
                    # the direction itself is workable; end this step only.
                    self.direction_failures = 0
                    stop_text = selection.repair_stop_text(exc, "direction")
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage="direction_llm",
                        error_kind="llm",
                        error_type=selection.direction_error_type(exc),
                        raw_error=str(exc),
                        report=report,
                        code=current_code,
                    )
                    self.agent_logger.warning(
                        f"Step {self.step_count}: direction LLM fault: "
                        f"{stop_text}"
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        message=f"step {self.step_count}: {stop_text}",
                    )
                    continue
                if isinstance(exc, NetworkError):
                    # A service outage is not a direction failure: reset the
                    # consecutive-failure counter and end just this step.
                    self.direction_failures = 0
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
                    )
                    self.agent_logger.warning(
                        f"Step {self.step_count}: {error_type}; "
                        "continuing without a direction fault."
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        message=f"step {self.step_count}: {error_type}",
                    )
                    continue
                self.direction_failures += 1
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
                    success=False,
                    message=f"step {self.step_count}: {report}",
                )
                if self.direction_failures >= selection.DIRECTION_FAILURE_LIMIT:
                    raise RuntimeError(
                        "direction selection failed "
                        f"{self.direction_failures} times in a row: {report}"
                    ) from exc
                continue

            self.direction_failures = 0
            # A deterministic fallback (no usable LLM answer) must be visible
            # on this step's row, not only in error_events.jsonl.
            fallback_note = ""
            fallback_reason = (
                diagnosis.fallback
                or (choice.fallback if choice is not None else "")
            )
            if fallback_reason:
                fallback_note = f"; fallback: {fallback_reason}"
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
            if choice is None:
                # Nothing new under this category; it is excluded from the
                # next diagnosis (see _excluded_bottlenecks).
                self.diagnosed_on_version[diagnosis.bottleneck] = (
                    selection.BOTTLENECK_SWITCH_LIMIT
                )
                self.agent_logger.info(
                    f"No untried strategy under {diagnosis.bottleneck}; "
                    "re-diagnosing with that category closed."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=None,
                    success=False,
                    message=(
                        f"step {self.step_count}: no untried strategy under "
                        f"{diagnosis.bottleneck}{fallback_note}"
                    ),
                )
                continue

            self.last_technique = choice.name
            self.last_bottleneck = diagnosis.bottleneck
            self.diagnosed_on_version[diagnosis.bottleneck] = (
                self.diagnosed_on_version.get(diagnosis.bottleneck, 0) + 1
            )
            self.bottleneck_attempts[diagnosis.bottleneck] = (
                self.bottleneck_attempts.get(diagnosis.bottleneck, 0) + 1
            )
            self.agent_logger.info(
                f"Selected bottleneck: {diagnosis.bottleneck}, "
                f"technique: {choice.name}"
            )

            step_phase = "generate"
            try:
                candidate_code = await selection.generate(
                    kb=self.knowledge,
                    chat=self.chat,
                    diagnosis=diagnosis,
                    measurement=measurement,
                    choice=choice,
                    code=current_code,
                    driver_code=self.test_code,
                    gpu_info=self.gpu_info,
                    folder=self.folder,
                    step=self.step_count,
                    logger=self.agent_logger,
                    commit_rule=selection.commit_rule_text(),
                    verification_warning=self._verification_warning(),
                    deadline=llm_clock(),
                )
                step_phase = "repair"
                validation = await selection.repair_until_valid(
                    evaluator=self.evaluator,
                    chat=self.chat,
                    kb=self.knowledge,
                    driver_path=self.test_code_path,
                    gpu_sm=self.gpu_sm,
                    code=candidate_code,
                    driver_code=self.test_code,
                    gpu_info=self.gpu_info,
                    folder=self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    logger=self.agent_logger,
                    route=diagnosis.route.value,
                    target_kernel=diagnosis.target_kernel or "",
                    deadline=llm_clock(),
                )
            except Exception as exc:
                report = extract_error_report(exc)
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
                        error_kind=classify_failure(exc).value,
                        error_type=classify_error(exc),
                        raw_error=str(exc),
                        report=report,
                        code=current_code,
                    )
                if isinstance(exc, NetworkError):
                    # The candidate was generated but never judged; keep the
                    # strategy available on this code version.
                    self.tried_on_version.discard(choice.name)
                if step_phase != "generate" and not selection.stopped_on_llm_fault(
                    exc
                ):
                    # A generation/format failure is an LLM fault, not a
                    # strike against the technique's validity, and so is a
                    # repair cut short by a failed or code-less reply. Only a
                    # candidate that got its repairs and still failed
                    # validation counts toward the blacklist.
                    self.technique_fails[choice.name] = (
                        self.technique_fails.get(choice.name, 0) + 1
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
                    success=False,
                    message=(
                        f"step {self.step_count}: {stop_text}: {report}"
                        f"{fallback_note}"
                    ),
                    # ``retry`` counts repairs, like every other row: n
                    # validations means n - 1 repairs.
                    retry=(
                        max(0, exc.kb_attempts - 1)
                        if getattr(exc, "kb_attempts", None)
                        else None
                    ),
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
                continue

            candidate_binary = Path(validation.binary_path)
            # A validated candidate consumes this version's slot for the
            # technique and counts as an implemented try.  Both records are
            # written only after validation, so a compile or numerics failure
            # leaves the entry selectable on this code version.
            self.tried_on_version.add(choice.name)
            self.technique_attempts[choice.name] = (
                self.technique_attempts.get(choice.name, 0) + 1
            )
            # Producing a valid candidate clears this technique's failure
            # streak even if the candidate is too slow to commit.
            self.technique_fails.pop(choice.name, None)
            committed = False
            speedup = current_e2e / validation.e2e_ms
            seed_speedup = self.initial_e2e / validation.e2e_ms
            candidate_e2e = validation.e2e_ms
            confirmation_note = ""
            confirmed = False
            if speedup > self.commit_gate:
                (
                    incumbent_e2e,
                    candidate_e2e,
                    confirmed,
                    confirm_runs,
                ) = await self._confirm_speedup(
                    candidate_binary, current_e2e, validation.e2e_ms
                )
                if confirmed:
                    speedup = incumbent_e2e / candidate_e2e
                    seed_speedup = self.initial_e2e / candidate_e2e
                    if speedup <= self.commit_gate:
                        confirmation_note = (
                            f"; confirmation over {confirm_runs} measured "
                            f"{speedup:.3f}x, below the "
                            f"{self.commit_gate:g}x gate"
                        )
                    else:
                        confirmation_note = (
                            f"; confirmed over {confirm_runs}"
                        )
            if speedup > self.commit_gate:
                committed = True
                current_code = validation.code
                current_e2e = candidate_e2e
                self.technique_commits[choice.name] = (
                    self.technique_commits.get(choice.name, 0) + 1
                )
                self.bottleneck_commits[diagnosis.bottleneck] = (
                    self.bottleneck_commits.get(diagnosis.bottleneck, 0) + 1
                )
                self.last_commit_step = self.step_count
                # A new version is a new kernel: the experiments run on the
                # old code, and the lessons drawn from them, no longer apply.
                self.tried_on_version.clear()
                self.diagnosed_on_version.clear()
                self.lessons.clear()
                # technique_fails is deliberately NOT cleared here. It counts
                # implement failures for an entry that has never produced a
                # valid candidate; a commit by a different technique does not
                # make those failures go away. The streak ends only when that
                # technique itself yields a valid candidate (see above).
                artifacts.commit_version(
                    self.folder,
                    step=self.step_count,
                    version=self.version_count,
                    code=validation.code,
                    e2e_ms=candidate_e2e,
                    # Step-start incumbent profiling: the candidate itself
                    # was measured e2e only, never profiled with NCU.
                    kernel_ms=measurement.kernel_ms,
                    non_kernel_ms=measurement.non_kernel_ms,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    message=(
                        f"passed, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed)"
                        f"{confirmation_note}"
                    ),
                )
                self.version_count += 1
                # The committed binary becomes the incumbent for the next
                # confirmation; the previous one is no longer needed.
                previous_binary = getattr(self, "current_binary", None)
                if previous_binary is not None and Path(previous_binary) != (
                    candidate_binary
                ):
                    Path(previous_binary).unlink(missing_ok=True)
                self.current_binary = candidate_binary
                self.agent_logger.info(
                    f"Step {self.step_count}: new best "
                    f"{candidate_e2e:.6f} ms e2e "
                    f"({speedup:.2f}x vs previous) via {choice.name}"
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    message=(
                        f"step {self.step_count}: passed, committed "
                        f"V{self.version_count - 1}, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{vacuity_note}{confirmation_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
            else:
                candidate_binary.unlink(missing_ok=True)
                if speedup > 1.0:
                    # Correct and measured faster, but under the gate. That
                    # is not a failed direction - though a single timing this
                    # close to 1.0x can also be run-to-run noise, so say only
                    # what was measured and leave the direction open.
                    lesson = (
                        f"step {self.step_count} {choice.name}: correct, "
                        f"measured {speedup:.2f}x faster, below the "
                        f"{self.commit_gate:g}x commit gate so not "
                        "committed - a small gain or timing noise; this "
                        "direction is not ruled out"
                    )
                else:
                    lesson = (
                        f"step {self.step_count} {choice.name}: correct but "
                        f"slower ({speedup:.2f}x), not committed - do not "
                        "repeat"
                    )
                if confirmation_note:
                    lesson += confirmation_note
                if validation.first_error:
                    lesson += (
                        "; its first attempt failed with "
                        f"{validation.first_error[:200]}"
                    )
                self.lessons.append(lesson)
                self.agent_logger.info(
                    f"Step {self.step_count}: candidate below commit threshold "
                    f"({candidate_e2e:.6f} vs {current_e2e:.6f} ms e2e, "
                    f"{speedup:.3f}x < {self.commit_gate:g}x); "
                    "keeping current code."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    message=(
                        f"step {self.step_count}: passed, no commit, "
                        f"speedup {speedup:.3f}x "
                        f"< {self.commit_gate:g}x gate "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{confirmation_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )

            drought = self.step_count - self.last_commit_step
            if committed:
                # A new version is a new question.
                self.next_drought_ask = None
                self._medium_grace_used_on_version = False
            threshold = (
                self.next_drought_ask
                if self.next_drought_ask is not None
                else config.EARLY_STOP_DROUGHT
            )
            ask = committed or drought >= threshold
            # The step floor exists to avoid asking before there is evidence.
            # A settled profile is that evidence, so it uses the lower
            # settled floor instead of the normal minimum.
            settled = False
            if ask:
                settled = selection.saturation_settled(
                    measurement.ncu_summary or "",
                    self.test_code,
                    diagnosis.operator_type or "",
                )
            floor = (
                config.EARLY_STOP_SETTLED_MIN_STEPS
                if settled
                else config.EARLY_STOP_MIN_STEPS
            )
            if self.step_count >= floor and ask:
                if not committed:
                    # The code and its profile are unchanged, so asking again
                    # next step would repeat the same question. Re-ask only
                    # once the drought has doubled (4, 8, 16, ...).
                    self.next_drought_ask = drought * 2
                # After a commit the profile belongs to the new version; take
                # it here and put it in the cache the next step reads. With no
                # commit the step's own measurement already describes the
                # current code.
                probe = await measure() if committed else measurement
                decision = await self._check_early_stop(
                    current_code,
                    current_e2e,
                    measurement=probe,
                    deadline=llm_clock(),
                    operator_type=diagnosis.operator_type or "",
                )
                deferred = False
                grace = config.EARLY_STOP_MEDIUM_GRACE_STEPS
                if (
                    decision.stop
                    and decision.confidence == "medium"
                    and grace > 0
                    and not self._medium_grace_used_on_version
                ):
                    # A medium-confidence "stop" is deferred once per version:
                    # this is the bounded version of "observe two more steps"
                    # and costs at most `grace` extra steps.
                    self._medium_grace_used_on_version = True
                    self.next_drought_ask = drought + grace
                    deferred = True
                    self.agent_logger.info(
                        f"Early stop at step {self.step_count} has medium "
                        f"confidence; deferring for {grace} more step(s)."
                    )
                artifacts.log_early_stop(
                    self.folder,
                    step=self.step_count,
                    stop=decision.stop and not deferred,
                    model_stop=decision.model_stop,
                    confidence=decision.confidence,
                    resource=decision.resource,
                    reason=decision.reason,
                    skipped=decision.skipped,
                    deferred=deferred,
                )
                if decision.stop and not deferred:
                    break

        best_file = self.folder / f"V{self.version_count - 1}" / "init.cu"
        self.agent_logger.info(
            f"Optimization finished. Best result: {best_file} "
            f"({self.initial_e2e:.6f} -> {current_e2e:.6f} ms e2e)"
            + (
                " - UNVERIFIED: this operator's verification is vacuous"
                if self.vacuous
                else ""
            )
        )
        # The committed source lives under V*/init.cu; the temporary binary
        # exists only for commit confirmation.
        current_binary = getattr(self, "current_binary", None)
        if current_binary is not None:
            Path(current_binary).unlink(missing_ok=True)
