"""Compile + execute + numerical validation + driver e2e parsing."""
from pathlib import Path

from .utils import (
    CompileError,
    ExecutionError,
    FeedbackError,
    NumericsError,
    compile_cu,
    e2e_geomean,
    has_passed,
    parse_bench_lines,
    run_gpu_executable,
)


class KernelEvaluator:
    """Compile and validate a candidate; expose the driver's e2e measurement."""

    def __init__(self, test_code_path: Path, sm_version: str, logger):
        self.test_code_path = test_code_path
        self.sm_version = sm_version
        self.logger = logger
        self.last_shape_bench: dict = {}
        self.last_e2e_geomean: float = 0.0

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
        return Path(binary_path)
