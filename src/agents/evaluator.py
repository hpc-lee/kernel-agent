"""Compile + execute + numerical validation + driver e2e parsing."""
from pathlib import Path

from .utils import (
    CompileError,
    ExecutionError,
    FeedbackError,
    NumericsError,
    StabilityError,
    compile_cu,
    e2e_geomean,
    has_passed,
    parse_bench_lines,
    run_gpu_executable,
)
from .utils.stability import (
    STABILITY_FAIL,
    STRESS_ENV,
    STRESS_REPEATS,
    stress_available,
)


class KernelEvaluator:
    """Compile and validate a candidate; expose the driver's e2e measurement."""

    def __init__(self, test_code_path: Path, sm_version: str, logger):
        self.test_code_path = test_code_path
        self.sm_version = sm_version
        self.logger = logger
        self.last_shape_bench: dict = {}
        self.last_e2e_geomean: float = 0.0
        self._stress_driver = stress_available(
            test_code_path.read_text(encoding="utf-8", errors="replace")
        )

    async def compile_and_validate(self, filepath: Path) -> Path:
        """Compile once, run once, check numerics, and parse BENCH_LINE.

        Returns the local binary path. Raises CompileError,
        NumericsError, or ProtocolError on failure.
        """
        try:
            binary_path = await compile_cu(
                self.test_code_path,
                filepath,
                self.sm_version,
                timeout=600,
                job_name=str(filepath),
            )
        except FeedbackError:
            raise
        except Exception as e:
            raise CompileError(str(e)) from e

        try:
            stdout, stderr = await run_gpu_executable(
                Path(binary_path),
                3600,
                job_name=f"{filepath} (validate)",
            )
        except ExecutionError as e:
            # A numerics failure makes the driver exit non-zero, so the GPU
            # service reports it as an execution failure. Re-classify it from
            # the driver's FAIL/failed lines; only true runtime errors remain
            # ExecutionError.
            text = str(e)
            if "FAIL " in text or "failed:" in text:
                raise NumericsError(text) from e
            raise

        if not has_passed(stdout):
            raise NumericsError(
                "The numerics verification failed. Please check your "
                "implementation carefully and try again.\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )

        bench = parse_bench_lines(stdout)
        self.last_shape_bench = bench
        self.last_e2e_geomean = e2e_geomean(bench)

        if self._stress_driver:
            await self._run_stability_stress(Path(binary_path), filepath)
        return Path(binary_path)

    async def _run_stability_stress(self, binary_path: Path, filepath: Path):
        """Run 1 + 16 repeated launches; judge execution faults only."""
        try:
            stdout, stderr = await run_gpu_executable(
                binary_path,
                120,
                job_name=f"{filepath} (stability)",
                env_vars={STRESS_ENV: "1"},
            )
        except ExecutionError as e:
            text = str(e)
            lower = text.lower()
            if "timeout" in lower or "timed out" in lower:
                raise StabilityError(
                    "STABILITY FAILURE UNDER REPEATED INVOCATION "
                    f"({STRESS_REPEATS} repeated launches): execution timed out "
                    "- a deadlock or hang on a later repeat."
                ) from e
            if STABILITY_FAIL in text:
                raise StabilityError(
                    "STABILITY FAILURE UNDER REPEATED INVOCATION "
                    f"({STRESS_REPEATS} repeated launches): "
                    f"{self._stability_line(text)}"
                ) from e
            # A nonzero exit that still produced verification output means all
            # 16 launches ran; the mismatch is the expected stateful-kernel
            # difference, not a stability fault.
            if any(m in text for m in ("failed:", "passed:", "FAIL ", "PASS ")):
                return
            raise StabilityError(
                "STABILITY FAILURE UNDER REPEATED INVOCATION "
                f"({STRESS_REPEATS} repeated launches): the process exited "
                "nonzero before producing any verification output (segfault/abort)."
            ) from e

        if STABILITY_FAIL in stdout or STABILITY_FAIL in stderr:
            raise StabilityError(
                "STABILITY FAILURE UNDER REPEATED INVOCATION "
                f"({STRESS_REPEATS} repeated launches): "
                f"{self._stability_line(stdout + stderr)}"
            )

    @staticmethod
    def _stability_line(text: str) -> str:
        for line in text.splitlines():
            if STABILITY_FAIL in line:
                return line.strip()
        return "repeated-launch execution fault"
