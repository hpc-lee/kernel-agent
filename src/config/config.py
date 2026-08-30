import os
from dotenv import load_dotenv
from loguru import logger

from .gpu_config import GPUType

load_dotenv()


class SystemConfig:
    API_KEY = os.getenv("OPENAI_API_KEY", "")
    LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
    MODEL = os.getenv("MODEL", "")
    STREAM = os.getenv("STREAM", "False")

    # Server URLs
    COMPILE_SERVER_URL = os.getenv("COMPILE_SERVER_URL", None)
    # Single GPU server URL, independent of the GPU model.
    GPU_SERVER_URL = os.getenv("GPU_SERVER_URL", None)

    assert (
        COMPILE_SERVER_URL is None or "http" in COMPILE_SERVER_URL
    ), "COMPILE_SERVER_URL must be unset or start with http"
    assert (
        GPU_SERVER_URL is None or "http" in GPU_SERVER_URL
    ), "GPU_SERVER_URL must be unset or start with http"

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    NUM_ITERATIONS = int(os.getenv("NUM_ITERATIONS", "200"))
    # Repair-attempt caps for LLM fixes of compile/validation failures:
    # the initial code (a failure aborts the run) and each iteration candidate
    # (a failure abandons the technique).
    INIT_MAX_FIX_ATTEMPTS = int(os.getenv("INIT_MAX_FIX_ATTEMPTS", "10"))
    ITER_MAX_FIX_ATTEMPTS = int(os.getenv("ITER_MAX_FIX_ATTEMPTS", "10"))
    # Resume an interrupted run from its last committed version (default);
    # set to "false" to wipe previous artifacts and start from scratch.
    RESUME = os.getenv("RESUME", "true").strip().lower() in ("true", "1", "yes", "on")
    # LLM internal reasoning (thinking) mode; set to "false" for lower latency
    # at the cost of answer quality.
    THINKING = os.getenv("THINKING", "true").strip().lower() in ("true", "1", "yes", "on")
    # Reasoning effort for thinking-mode calls: "low" / "high" / "max"
    # (empty = server default). Passed as {"reasoning_effort": ...}.
    REASONING_EFFORT = os.getenv("REASONING_EFFORT", "").strip()
    # Total NCU samples for the INITIAL code's cycles (1 full details run +
    # the rest cycles-only runs, all averaged).
    INIT_PROFILE_RUNS = int(os.getenv("INIT_PROFILE_RUNS", "5"))
    # A version is only committed when new_cycles < current_cycles * this
    # factor (e.g. 0.9 = at least 10% faster). Must be in (0, 1].
    COMMIT_THRESHOLD = float(os.getenv("COMMIT_THRESHOLD", "1.0"))
    assert 0 < COMMIT_THRESHOLD <= 1, "COMMIT_THRESHOLD must be in (0, 1]"

    @staticmethod
    def CUSTOM_LOGGER_FORMAT(record):
        attempt_id = record["extra"].get("attempt_id")
        if attempt_id is None:
            return (
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<green>{extra[agent_name]}</green> - <level>{message}</level> "
                "\n{exception}"
            )
        return (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<green>{extra[agent_name]}</green> | "
            "<green>Attempt {extra[attempt_id]} Task {extra[task_id]}</green> - <level>{message}</level>"
            "\n{exception}"
        )

    @classmethod
    def print_config(cls, logger):
        """Print the various hyperparameters to the logger."""
        config_str = f"""
- Using {cls.MODEL} for generation
- Compiler server: {cls.COMPILE_SERVER_URL}
- GPU server: {cls.GPU_SERVER_URL}
- Iterations: {cls.NUM_ITERATIONS}
- Init fix attempts: {cls.INIT_MAX_FIX_ATTEMPTS}
- Iter fix attempts: {cls.ITER_MAX_FIX_ATTEMPTS}
- Init profile runs: {cls.INIT_PROFILE_RUNS}
- Commit threshold: {cls.COMMIT_THRESHOLD}
"""
        logger.info(f"Config:\n{config_str}")


config = SystemConfig()
