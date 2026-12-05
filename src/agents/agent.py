"""Single-shape KernelAgent: initialize / run / commit state machine."""
from __future__ import annotations

from pathlib import Path

from ..config import config
from . import artifacts, selection
from .adapters import load_gpu_info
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

COMMIT_SPEEDUP_THRESHOLD = 1.02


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
        self.test_code = self.test_code_path.read_text()
        candidate = self.test_code_path.parent / "ncu_driver.cpp"
        self.ncu_driver_path = candidate if candidate.exists() else None
        self.init_code_path = Path(init_code_path)
        self.init_code = self.init_code_path.read_text()

        self.gpu_info = load_gpu_info(gpu_model, gpu_form_factor)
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
        self.version_count = 0
        self.step_count = 0
        self.last_technique = None

    # ------------------------------------------------------------------
    async def initialize(self):
        """Validate the seed, repair if needed, write it back, commit V0."""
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
                e2e_ms=None,
                message=f"step 0: initialization failed: {report}",
            )
            raise RuntimeError(
                "Initial kernel could not be made correct after "
                f"{selection.MAX_REPAIR_CALLS} repair attempts. "
                f"Last error: {report}"
            ) from exc

        self.init_code = validation.code
        if validation.code != original:
            self.init_code_path.write_text(validation.code, encoding="utf-8")
            self.agent_logger.info(
                f"Seed repaired; wrote corrected code back to {self.init_code_path}"
            )
        artifacts.write_current(self.folder, validation.code)
        self.initial_e2e = validation.e2e_ms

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
            e2e_ms=validation.e2e_ms,
            message="initialization succeeded (seed)",
        )
        self.agent_logger.info(
            f"Initial e2e (geomean over shapes): {validation.e2e_ms:.6f} ms"
        )

    # ------------------------------------------------------------------
    async def _check_early_stop(self, current_code: str, current_e2e: float) -> bool:
        """Re-profile the newly committed best and ask whether to stop."""
        try:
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
            return await selection.should_stop_early(
                chat=self.chat,
                measurement=measurement,
                code=current_code,
                driver_code=self.test_code,
                gpu_info=self.gpu_info,
                initial_e2e=self.initial_e2e,
                current_e2e=current_e2e,
                version_count=self.version_count,
                step=self.step_count,
                logger=self.agent_logger,
            )
        except Exception as exc:
            self.agent_logger.warning(
                f"Early-stop check failed: {exc}; continuing optimization."
            )
            return False

    # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the iterative loop; committed versions are written under V*/."""
        if self.initial_e2e is None:
            raise RuntimeError("initialize() must be called before run()")
        current_code = self.init_code
        current_e2e = self.initial_e2e

        for iteration in range(self.num_iterations):
            self.step_count = iteration + 1
            self.agent_logger.info(
                f"=== Step {self.step_count}/{self.num_iterations} "
                f"(current e2e: {current_e2e} ms) ==="
            )

            try:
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
                )
                if diagnosis.bottleneck == selection.NO_LAUNCHER_BOTTLENECK:
                    self.agent_logger.info(
                        "No launcher bottleneck; collecting kernel NCU detail."
                    )
                    measurement = await selection.measure_and_route(
                        current_code=current_code,
                        current_e2e=current_e2e,
                        folder=self.folder,
                        driver_path=self.test_code_path,
                        ncu_driver_path=self.ncu_driver_path,
                        gpu_sm=self.gpu_sm,
                        profiler=self.profiler,
                        logger=self.agent_logger,
                        force_kernel=True,
                    )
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
                )
            except Exception as exc:
                report = extract_error_report(exc)
                artifacts.log_error(
                    self.folder,
                    step=self.step_count,
                    attempt=None,
                    stage="direction",
                    error_kind=classify_failure(exc).value,
                    error_type=classify_error(exc),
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
                    e2e_ms=None,
                    message=f"step {self.step_count}: {report}",
                )
                continue

            if choice is None:
                self.agent_logger.info(
                    "All optimization techniques have been applied; stopping."
                )
                break

            self.last_technique = choice.name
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
                )
            except Exception as exc:
                report = extract_error_report(exc)
                if step_phase == "generate":
                    artifacts.log_error(
                        self.folder,
                        step=self.step_count,
                        attempt=None,
                        stage="generate",
                        error_kind=classify_failure(exc).value,
                        error_type=classify_error(exc),
                        raw_error=str(exc),
                        report=report,
                        code=current_code,
                    )
                self.agent_logger.error(
                    f"Step {self.step_count} applying '{choice.name}' failed "
                    f"after {selection.MAX_REPAIR_CALLS} repair attempts: "
                    f"{report}"
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=False,
                    e2e_ms=None,
                    message=(
                        f"step {self.step_count}, repair attempts exhausted "
                        f"({selection.MAX_REPAIR_CALLS}): {report}"
                    ),
                )
                continue

            committed = False
            speedup = current_e2e / validation.e2e_ms
            if speedup > COMMIT_SPEEDUP_THRESHOLD:
                committed = True
                current_code = validation.code
                current_e2e = validation.e2e_ms
                artifacts.commit_version(
                    self.folder,
                    step=self.step_count,
                    version=self.version_count,
                    code=validation.code,
                    e2e_ms=validation.e2e_ms,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    message=f"passed, speedup {speedup:.2f}x",
                )
                self.version_count += 1
                self.agent_logger.info(
                    f"Step {self.step_count}: new best "
                    f"{validation.e2e_ms:.6f} ms e2e "
                    f"({speedup:.2f}x vs previous) via {choice.name}"
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    e2e_ms=validation.e2e_ms,
                    message=(
                        f"step {self.step_count}, retry "
                        f"{validation.attempt}/{selection.MAX_FIX_ATTEMPTS}: "
                        f"passed, committed V{self.version_count - 1}, "
                        f"speedup {speedup:.2f}x"
                    ),
                    retry=validation.attempt,
                    retry_max=selection.MAX_FIX_ATTEMPTS,
                )
            else:
                self.agent_logger.info(
                    f"Step {self.step_count}: candidate below commit threshold "
                    f"({validation.e2e_ms:.6f} vs {current_e2e:.6f} ms e2e, "
                    f"{speedup:.2f}x); keeping current code."
                )
                artifacts.log_step(
                    self.folder,
                    step=self.step_count,
                    bottleneck=diagnosis.bottleneck,
                    technique=choice.name,
                    success=True,
                    e2e_ms=validation.e2e_ms,
                    message=(
                        f"step {self.step_count}, retry "
                        f"{validation.attempt}/{selection.MAX_FIX_ATTEMPTS}: "
                        f"passed, no commit, speedup {speedup:.2f}x"
                    ),
                    retry=validation.attempt,
                    retry_max=selection.MAX_FIX_ATTEMPTS,
                )

            if committed and self.step_count >= config.EARLY_STOP_MIN_STEPS:
                if await self._check_early_stop(current_code, current_e2e):
                    break

        best_file = self.folder / f"V{self.version_count - 1}" / "init.cu"
        self.agent_logger.info(
            f"Optimization finished. Best result: {best_file} "
            f"({self.initial_e2e:.6f} -> {current_e2e:.6f} ms e2e)"
        )
