"""Single-shape KernelAgent: initialize / run / commit state machine."""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
from pathlib import Path

from ..config import config
from . import (
    artifacts,
    cute_api,
    cute_examples,
    cute_fragment,
    cute_guard,
    cute_index,
    cute_probe,
    selection,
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
        self.knowledge = knowledge or KnowledgeBase.load()
        # Playbook family is keyed by the operator task directory name.
        self.operator_family = self.knowledge.family_for(self.operator_dir)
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
        # Per-operator counters shown to the model; they never filter the menu.
        self.technique_attempts: dict[str, int] = {}
        self.technique_commits: dict[str, int] = {}
        self.technique_fails: dict[str, int] = {}
        self.bottleneck_attempts: dict[str, int] = {}
        self.bottleneck_commits: dict[str, int] = {}
        self.last_bottleneck = None
        self.direction_failures = 0
        # Consecutive NCU collection failures; instrumentation, not direction.
        self.ncu_failures = 0
        # How many of those are deterministic (no kernels collected or an
        # unparseable CSV). Observability only: it never gates the run.
        self.ncu_deterministic_failures = 0
        # Consecutive shared-service failures on one step. Unlike a code
        # defect, a dead service means every operator would fail, so a
        # sustained outage aborts the whole run.
        self._outage_step: int | None = None
        self._outage_count = 0
        # State of the CURRENT code version; cleared on every commit, because
        # a new version is a new kernel with a new profile.
        self.tried_on_version: set[str] = set()
        self.lessons: list[str] = []
        # Cross-version per-technique attempt history. Survives commits:
        # a new code version does not erase what a strategy has measured.
        self.attempts: dict[str, dict] = {}
        # True when the driver cannot tell a correct kernel from an empty one.
        self.vacuous = False
        # Fixed for every GPU: 1.05x by default (config/env override for
        # experiments). No per-GPU calibration may change the commit gate.
        self.commit_gate = float(config.COMMIT_SPEEDUP_THRESHOLD)
        self._harness_changed_warned = False
        # One CuTe toolchain probe per run; a failure replaces the card with
        # an explicit "cards are disabled" message in the prompt.  A family
        # without a mainloop template keeps the card and prepends a notice
        # that it was not compile-checked.
        self._cute_probe_checked = False
        self._cute_probe_message: str | None = None
        self._cute_probe_notice: str | None = None
        self._cute_verified_shape: str | None = None
        self._ka_fragments: dict[str, str] | None = None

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
    def _current_code_path(self) -> Path:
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
            current_code_sha=_sha256_file(self._current_code_path()),
            current_e2e=float(current_e2e),
            initial_e2e=float(self.initial_e2e),
            vacuous=bool(self.vacuous),
            ncu_failures=self.ncu_failures,
            ncu_deterministic_failures=self.ncu_deterministic_failures,
            attempts=dict(self.attempts),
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

    def _attempt_diff(self, name: str) -> str:
        """Unified diff of the last validated attempt against its base."""
        record = self.attempts.get(name) or {}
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
            for line in difflib.unified_diff(
                base_lines, code_lines, n=2, lineterm=""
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
        speedup = record.get("last_code_speedup")
        speedup_text = f"{speedup:.3f}" if speedup is not None else "n/a"
        text = (
            f"last attempt: step {record.get('last_code_step')}, "
            f"{speedup_text}x, {record.get('last_code_kind')}"
        )
        if shown:
            text += "\n" + "\n".join(shown)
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

    def _retry_current_step(self) -> None:
        """Put the current step back so a service outage spends no budget."""
        self.step_count = max(0, self.step_count - 1)

    def _note_service_outage(self, step: int) -> None:
        """Count consecutive service failures on one step; abort when dead."""
        if self._outage_step == step:
            self._outage_count += 1
        else:
            self._outage_step = step
            self._outage_count = 1
        if self._outage_count >= config.INFRA_MAX_CONSECUTIVE_FAILURES:
            raise ServiceUnavailableAbort(
                f"shared service unavailable for {self._outage_count} "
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
        self.technique_attempts = dict(history["technique_attempts"])
        self.technique_commits = dict(history["technique_commits"])
        self.technique_fails = dict(history["technique_fails"])
        self.bottleneck_attempts = dict(history["bottleneck_attempts"])
        self.bottleneck_commits = dict(history["bottleneck_commits"])
        self.tried_on_version = set(history["tried_on_version"])
        self.lessons = list(history["lessons"])
        # Older state files predate the code-snapshot fields.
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
        self.direction_failures = history["direction_failures"]
        self.ncu_failures = state.ncu_failures
        self.ncu_deterministic_failures = state.ncu_deterministic_failures
        self.vacuous = state.vacuous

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
                success=False,
                outcome="failed",
                failure_kind="initialization",
                message=f"step 0: initialization failed: {report}",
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
            outcome="committed",
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
        )
        self.current_e2e = validation.e2e_ms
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
            outcome="failed",
            failure_kind="probe",
            message=message,
        )

    def _verification_warning(self) -> str:
        """Warning prepended to model evidence on a vacuous operator."""
        return selection.VERIFICATION_WARNING if self.vacuous else ""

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

    def _backfill_version_profile(self, code: str, measurement) -> None:
        """Give the last committed version its own profile, once.

        A commit row has no profile of its own; the committed code itself is
        profiled when the next step measures the then-current code.  That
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

    def _check_cute_capability(self) -> None:
        """Disable CuTe cards when the toolchain cannot compile the mainloop."""
        if self._cute_probe_checked:
            return
        self._cute_probe_checked = True
        try:
            include = cute_index.discover_include()
        except cute_api.CuteIndexError:
            # The index error is reported when a mapped technique asks for
            # a card; without headers there is nothing to probe.
            return
        result = cute_probe.probe(str(include), self.gpu_sm)
        self._cute_verified_shape = cute_probe.verified_shape(
            str(include), self.gpu_sm
        )
        if not result:
            return
        if cute_probe.is_unverified(result):
            self._cute_probe_notice = result
            self.agent_logger.warning(result)
            return
        location = re.search(r"([^\s:()]+)\((\d+)\)", result)
        where = (
            f"see {location.group(1)}:{location.group(2)}"
            if location
            else "see the nvcc error above"
        )
        self._cute_probe_message = (
            f"CuTe mainloop probe failed on {self.gpu_sm} with the installed "
            f"CUTLASS: {result}. CuTe cards are disabled for this run; "
            f"the installed CUTLASS may not support {self.gpu_sm}; {where}."
        )
        self.agent_logger.error(self._cute_probe_message)

    def _ka_fragment_statuses(self) -> dict[str, str]:
        """Probe the fragments once and log every unavailable one."""
        if self._ka_fragments is None:
            self._ka_fragments = cute_fragment.usable(self.gpu_sm)
            for fragment_id, status in self._ka_fragments.items():
                if status != "ok":
                    self.agent_logger.warning(
                        f"ka fragment unavailable: {fragment_id} ({status})"
                    )
        return self._ka_fragments

    # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/."""
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        self._check_cute_capability()
        current_code = self.init_code
        current_e2e = (
            self.current_e2e
            if self.current_e2e is not None
            else self.initial_e2e
        )
        # A measured profile is valid until the code (or the route) changes.
        measurement_cache: dict[str, selection.Measurement] = {}

        while self.step_count < self.num_iterations:
            self.step_count += 1
            self._refresh_commit_gate()
            self._warn_if_harness_changed()
            self.agent_logger.info(
                f"=== Step {self.step_count}/{self.num_iterations} "
                f"(current e2e: {current_e2e} ms) ==="
            )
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
                    self._backfill_version_profile(
                        current_code, measurement_cache[key]
                    )
                return measurement_cache[key]

            try:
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
                        outcome="failed",
                        failure_kind="llm",
                        message=f"step {self.step_count}: {stop_text}",
                    )
                    self._save_state(self.step_count + 1)
                    continue
                if isinstance(exc, NetworkError):
                    # A service outage is not a direction failure: retry the
                    # same step without spending its budget.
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
                        success=False,
                        outcome="failed",
                        failure_kind="network",
                        message=f"step {self.step_count}: {error_type}",
                    )
                    self._note_service_outage(self.step_count)
                    self._retry_current_step()
                    self._save_state(self.step_count + 1)
                    continue
                if isinstance(exc, NcuError):
                    # NCU failing is an instrumentation problem: it says
                    # nothing about whether the direction can help.
                    self.direction_failures = 0
                    self.ncu_failures += 1
                    if selection.is_deterministic_ncu_failure(str(exc)):
                        self.ncu_deterministic_failures += 1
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
                        f"({self.ncu_failures}/"
                        f"{selection.NCU_FAILURE_LIMIT}, deterministic="
                        f"{self.ncu_deterministic_failures}); instrumentation "
                        "problem, not a direction fault."
                    )
                    artifacts.log_step(
                        self.folder,
                        step=self.step_count,
                        bottleneck=None,
                        technique=None,
                        success=False,
                        outcome="failed",
                        failure_kind="ncu",
                        message=f"step {self.step_count}: {report}",
                    )
                    if self.ncu_failures >= selection.NCU_FAILURE_LIMIT:
                        raise RuntimeError(
                            f"NCU collection failed {self.ncu_failures} "
                            "times in a row (instrumentation unavailable, "
                            f"not a direction fault): {report}"
                        ) from exc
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
                    outcome="failed",
                    failure_kind="direction",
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
            self.ncu_failures = 0
            self.ncu_deterministic_failures = 0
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
                    success=False,
                    outcome="failed",
                    failure_kind="no_strategy",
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
            identical_note = ""
            try:
                in_cute_scope = choice.name in cute_api.TECHNIQUE_FAMILIES
                cute_example = ""
                cute_example_provenance = ""
                fragment_api = ""
                gemm_scope = (
                    in_cute_scope
                    and cute_fragment.gemm_technique(choice.name)
                )
                if gemm_scope and not self._cute_probe_message:
                    statuses = self._ka_fragment_statuses()
                    available = [
                        fragment_id
                        for fragment_id, status in statuses.items()
                        if status == "ok"
                    ]
                    api = cute_fragment.fragment_api()
                    if available and api:
                        fragment_api = (
                            f"{api}\n\nAvailable on this host: "
                            + ", ".join(available)
                        )
                if in_cute_scope and not fragment_api:
                    cute_card = self._cute_probe_message or cute_api.card_for(
                        self.gpu_sm, [choice.name]
                    )
                    if cute_card and self._cute_probe_notice:
                        cute_card = (
                            f"{self._cute_probe_notice}\n\n{cute_card}"
                        )
                    if cute_card and self._cute_verified_shape:
                        label = (
                            "smem"
                            if self._cute_verified_shape == "smem"
                            else "register-fragment"
                        )
                        cute_card = (
                            f"{cute_card}\nverified on this host: gemm "
                            f"accepts {label} operands"
                        )
                    if not self._cute_probe_message:
                        compatible = cute_api.compatible_arches(
                            self.gpu_sm
                        )
                        family = next(
                            (
                                int(tag[2:])
                                for tag in compatible
                                if tag.startswith("sm")
                                and tag[2:].isdigit()
                            ),
                            None,
                        )
                        if family is not None:
                            atoms = {
                                entry["name"]
                                for entry in cute_api.atom_entries(
                                    self.gpu_sm
                                )
                            }
                            try:
                                (
                                    cute_example,
                                    cute_example_provenance,
                                ) = cute_examples.reference_for(
                                    self.gpu_sm,
                                    family=family,
                                    atoms=atoms,
                                )
                            except Exception as exc:
                                self.agent_logger.warning(
                                    "CuTe example lookup failed: "
                                    f"{exc}"
                                )
                else:
                    cute_card = ""
                if fragment_api:
                    cute_card = ""
                    cute_example = ""
                    cute_example_provenance = ""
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
                    attempt_context=self._attempt_context(choice.name),
                    attempt_diff=self._attempt_diff(choice.name),
                    cute_card=cute_card,
                    cute_example=cute_example,
                    cute_example_provenance=cute_example_provenance,
                    fragment_api=fragment_api,
                )
                identical_note = self._identical_generation_note(
                    choice.name, candidate_code
                )
                guard_issue = cute_guard.check(candidate_code, self.gpu_sm)
                if guard_issue:
                    self.agent_logger.warning(
                        f"Step {self.step_count}: cute_guard: {guard_issue}"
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
                    precheck_issue=guard_issue or "",
                    fragment_api=fragment_api,
                )
            except Exception as exc:
                if isinstance(exc, cute_api.CuteIndexError):
                    # A mapped technique needs the host CUTLASS index; a
                    # missing install is a configuration error, not a
                    # technique failure to retry.
                    raise
                report = extract_error_report(exc)
                if isinstance(exc, NetworkError):
                    # The candidate was generated but never judged; retry the
                    # same step without spending its budget.
                    self.tried_on_version.discard(choice.name)
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage=f"{step_phase}_network",
                        error_kind="network",
                        error_type=classify_error(exc),
                        raw_error=str(exc),
                        report=report,
                        code=current_code,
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
                        success=False,
                        outcome="failed",
                        failure_kind=classify_failure(exc).value,
                        message=(
                            f"step {self.step_count}: {stop_text}: {report}"
                            f"{fallback_note}"
                        ),
                        retry=(
                            max(0, exc.kb_attempts - 1)
                            if getattr(exc, "kb_attempts", None)
                            else None
                        ),
                        retry_max=selection.MAX_REPAIR_CALLS,
                    )
                    self._note_service_outage(self.step_count)
                    self._retry_current_step()
                    self._save_state(self.step_count + 1)
                    continue
                self._record_attempt(
                    choice.name,
                    kind=(
                        "llm"
                        if selection.stopped_on_llm_fault(exc)
                        else classify_failure(exc).value
                    ),
                )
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
                if step_phase != "generate" and not selection.stopped_on_llm_fault(
                    exc
                ):
                    # A generation/format failure is an LLM fault, not a
                    # strike against the technique's validity, and so is a
                    # repair cut short by a failed or code-less reply. A
                    # candidate that used its repairs and still failed
                    # validation counts as an implementation failure for that
                    # technique.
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
                    outcome="failed",
                    failure_kind=classify_failure(exc).value,
                    message=(
                        f"step {self.step_count}: {stop_text}: {report}"
                        f"{fallback_note}{identical_note}"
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

            # Nothing re-runs the candidate binary after validation.
            Path(validation.binary_path).unlink(missing_ok=True)
            # A validated candidate counts as an implemented try for this
            # technique on this code version; the entry stays selectable.
            # Both records are written only after validation, so a compile or
            # numerics failure leaves the entry selectable on this version.
            self.tried_on_version.add(choice.name)
            self.technique_attempts[choice.name] = (
                self.technique_attempts.get(choice.name, 0) + 1
            )
            # Producing a valid candidate clears this technique's failure
            # streak even if the candidate is too slow to commit.
            self.technique_fails.pop(choice.name, None)
            speedup = current_e2e / validation.e2e_ms
            seed_speedup = self.initial_e2e / validation.e2e_ms
            candidate_e2e = validation.e2e_ms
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
                base_path = self._incumbent_path()
                artifacts.commit_version(
                    self.folder,
                    step=self.step_count,
                    version=self.version_count,
                    code=validation.code,
                    e2e_ms=candidate_e2e,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    message=(
                        f"passed, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed)"
                    ),
                )
                self.version_count += 1
                self._record_attempt(
                    choice.name,
                    kind="committed",
                    speedup=speedup,
                    committed=True,
                    version=self.version_count - 1,
                )
                self._save_attempt_snapshot(
                    choice.name, validation.code, base_path
                )
                self.current_e2e = candidate_e2e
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
                    outcome="committed",
                    e2e_ms=candidate_e2e,
                    speedup=speedup,
                    message=(
                        f"step {self.step_count}: passed, committed "
                        f"V{self.version_count - 1}, speedup {speedup:.2f}x "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{vacuity_note}{identical_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
            else:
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
                if validation.first_error:
                    lesson += (
                        "; its first attempt failed with "
                        f"{validation.first_error[:200]}"
                    )
                self.lessons.append(lesson)
                self._record_attempt(
                    choice.name, kind="no_commit", speedup=speedup
                )
                self._save_attempt_snapshot(
                    choice.name, validation.code, self._incumbent_path()
                )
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
                    outcome="no_commit",
                    e2e_ms=candidate_e2e,
                    speedup=speedup,
                    message=(
                        f"step {self.step_count}: passed, no commit, "
                        f"speedup {speedup:.3f}x "
                        f"< {self.commit_gate:g}x gate "
                        f"({seed_speedup:.2f}x vs seed){fallback_note}"
                        f"{identical_note}"
                    ),
                    retry=validation.attempt - 1,
                    retry_max=selection.MAX_REPAIR_CALLS,
                )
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
