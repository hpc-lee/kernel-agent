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
from .adapters import compile_cu, load_gpu_info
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
        # The operator directory name is part of the resume identity; keep it
        # before _freeze_harness() points test_code_path at harness/.
        self.operator_dir = self.test_code_path.parent.name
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
        self.current_e2e = None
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
        self.direction_failures = 0
        # State of the CURRENT code version; cleared on every commit, because
        # a new version is a new kernel with a new profile.
        self.tried_on_version: set[str] = set()
        self.lessons: list[str] = []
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
    def _current_code_path(self) -> Path:
        if self.version_count <= 0:
            return self.init_code_path
        return self.folder / f"V{self.version_count - 1}" / "init.cu"

    def _working_code_path(self) -> Path:
        """The latest validated kernel, committed or not."""
        latest = self.folder / "latest_valid.cu"
        return latest if latest.exists() else self._current_code_path()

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

    def _snapshot(self, next_step: int) -> RunState:
        current_e2e = (
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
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
            current_code_sha=_sha256_file(self._working_code_path()),
            current_e2e=float(current_e2e),
            initial_e2e=float(self.initial_e2e),
            vacuous=bool(self.vacuous),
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
        latest = self.folder / "latest_valid.cu"
        candidates = [latest]
        if state.version_count > 0:
            candidates.append(
                self.folder / f"V{state.version_count - 1}" / "init.cu"
            )
        else:
            candidates.append(self.init_code_path)
        code_path = None
        for candidate in candidates:
            if not candidate.exists():
                continue
            if _sha256_file(candidate) == state.current_code_sha:
                code_path = candidate
                break
        if code_path is None:
            raise ResumeError(
                "the saved working code is missing or changed on disk "
                f"(expected sha {state.current_code_sha}, tried "
                + ", ".join(str(path) for path in candidates)
                + ")"
            )

        self.init_code = code_path.read_text(encoding="utf-8")
        self.initial_e2e = state.initial_e2e
        self.current_e2e = state.current_e2e
        self.version_count = state.version_count
        self.step_count = state.next_step - 1
        # The learning history is not duplicated in state.json: replay it from
        # the step log so the prompt sees the same soft statistics.
        history = replay_history(self.folder)
        self.technique_attempts = dict(history["technique_attempts"])
        self.technique_commits = dict(history["technique_commits"])
        self.technique_fails = dict(history["technique_fails"])
        self.bottleneck_attempts = dict(history["bottleneck_attempts"])
        self.bottleneck_commits = dict(history["bottleneck_commits"])
        self.tried_on_version = set(history["tried_on_version"])
        self.lessons = list(history["lessons"])
        self.last_technique = history["last_technique"]
        self.last_bottleneck = history["last_bottleneck"]
        self.direction_failures = history["direction_failures"]
        self.vacuous = state.vacuous

        # A fresh process has no binary; compile the committed source. This is
        # a build, not a seed measurement: the saved e2e values are reused.
        binary = await compile_cu(
            self.test_code_path,
            code_path,
            self.gpu_sm,
            timeout=600,
            job_name=f"resume V{state.version_count - 1}",
        )
        self.current_binary = Path(binary)
        self._resumed = True
        self.agent_logger.info(
            f"resumed at step {state.next_step} from state saved after step "
            f"{state.next_step - 1} (working code {code_path.name} from "
            f"{code_path.parent.name}, committed "
            f"V{state.version_count - 1}, e2e={state.current_e2e:.6f} ms)"
        )

    # ------------------------------------------------------------------
    async def initialize(self, resume: bool = False):
        """Validate the seed, repair if needed, write it back, commit V0."""
        if resume:
            await self._restore()
            self._save_state(self.step_count + 1)
            return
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
        self.current_e2e = validation.e2e_ms
        artifacts.write_latest_valid(self.folder, validation.code)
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

    # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/."""
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        current_code = self.init_code
        current_e2e = (
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
        )
        # A measured profile is valid until the code (or the route) changes.
        measurement_cache: dict[str, selection.Measurement] = {}

        for iteration in range(self.step_count, self.num_iterations):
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
                    deadline=llm_clock(),
                )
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
                    tried_on_version=frozenset(self.tried_on_version),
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
                    self._save_state(self.step_count + 1)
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
                    self._save_state(self.step_count + 1)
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
                self._save_state(self.step_count + 1)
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
                # The architecture-filtered menu is empty for this category.
                self.agent_logger.info(
                    f"No selectable strategy under {diagnosis.bottleneck}; "
                    "re-diagnosing."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=None,
                    success=False,
                    message=(
                        f"step {self.step_count}: no selectable strategy "
                        f"under {diagnosis.bottleneck}{fallback_note}"
                    ),
                )
                self._save_state(self.step_count + 1)
                continue

            self.last_technique = choice.name
            self.last_bottleneck = diagnosis.bottleneck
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
                self._save_state(self.step_count + 1)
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
            # The validated code is the working code from here on, whether or
            # not it clears the commit gate; persist it for resume.
            artifacts.write_latest_valid(self.folder, validation.code)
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
                current_code = validation.code
                current_e2e = candidate_e2e
                self.technique_commits[choice.name] = (
                    self.technique_commits.get(choice.name, 0) + 1
                )
                self.bottleneck_commits[diagnosis.bottleneck] = (
                    self.bottleneck_commits.get(diagnosis.bottleneck, 0) + 1
                )
                # A new version is a new kernel: the experiments run on the
                # old code, and the lessons drawn from them, no longer apply.
                self.tried_on_version.clear()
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
                self.current_e2e = candidate_e2e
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
                    f"{speedup:.3f}x < {self.commit_gate:g}x); continuing "
                    "from this candidate."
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
                # Not committed, but still the latest correct kernel: the
                # next step and any resume continue from it.
                current_code = validation.code
                current_e2e = candidate_e2e
                self.current_e2e = candidate_e2e
            self._save_state(self.step_count + 1)

        best_version, best_e2e = self._best_committed()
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
        # The committed source lives under V*/init.cu; the temporary binary
        # exists only for commit confirmation.
        current_binary = getattr(self, "current_binary", None)
        if current_binary is not None:
            Path(current_binary).unlink(missing_ok=True)
