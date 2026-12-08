import os
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

_GPU_MODEL = os.getenv("GPU_MODEL", "").strip()
_GPU_SM = os.getenv("GPU_SM", "").strip()


class SystemConfig:
    API_KEY = os.getenv("OPENAI_API_KEY", "")
    LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
    # Gateway model name (sent in the API request).
    MODEL = os.getenv("MODEL", "")
    # Directory name under output/ (filesystem-safe; may differ from MODEL).
    OUTPUT_MODEL_NAME = (
        os.getenv("OUTPUT_MODEL_NAME", "").strip()
        or MODEL.replace("/", "-").lower()
    )

    # Shared compile / GPU services. Only full URLs are supported; the runner
    # script writes them explicitly and the preflight checks them.
    COMPILE_SERVER_URL = os.getenv("COMPILE_SERVER_URL", "").strip()
    GPU_SERVER_URL = os.getenv("GPU_SERVER_URL", "").strip()

    # Fixed target GPU hardware, provided by the launcher script.
    # GPU_MODEL + GPU_FORM_FACTOR select knowledge_base/gpu/<model>_<form>.md;
    # GPU_SM is passed to nvcc.
    GPU_MODEL = _GPU_MODEL
    GPU_SM = _GPU_SM
    GPU_FORM_FACTOR = os.getenv("GPU_FORM_FACTOR", "").strip()

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    NUM_ITERATIONS = int(os.getenv("NUM_ITERATIONS", "200"))
    # Reasoning effort for thinking-mode calls. Supported levels: low, high, max.
    # Passed to the gateway as {"reasoning_effort": ...}; empty = server default.
    REASONING_EFFORT = os.getenv("REASONING_EFFORT", "max").strip()
    # Per-request output cap. A truncated response carries its reasoning into
    # the next request, up to LLM_MAX_LENGTH_ATTEMPTS times.
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "60000"))
    LLM_MAX_LENGTH_ATTEMPTS = int(
        os.getenv("LLM_MAX_LENGTH_ATTEMPTS", "10")
    )
    # Wall-clock budget for all LLM calls in one optimization step, measured
    # from the step's first LLM call (GPU/compile time before it does not
    # count). When it expires the step ends as an LLM fault (not a technique
    # failure) and the loop continues. Zero or negative disables the budget.
    STEP_LLM_BUDGET_S = float(os.getenv("STEP_LLM_BUDGET_S", "1800"))
    # Only consider early stopping after this many optimization steps and
    # only immediately after a new version has been committed.
    EARLY_STOP_MIN_STEPS = max(1, int(os.getenv("EARLY_STOP_MIN_STEPS", "25")))
    # A settled profile (saturation check passed with no removable blocker)
    # may ask the ceiling question much earlier than the normal floor.
    EARLY_STOP_SETTLED_MIN_STEPS = max(
        1, int(os.getenv("EARLY_STOP_SETTLED_MIN_STEPS", "3"))
    )
    # Also ask the sufficiency question after this many steps without a
    # commit: a saturated kernel otherwise grinds through the remaining
    # steps at ~1.00x (the drought x DRAM prior in the knowledge base).
    EARLY_STOP_DROUGHT = max(1, int(os.getenv("EARLY_STOP_DROUGHT", "10")))
    # A candidate is committed only when it is at least this much faster on
    # the driver's single-shape end-to-end time.
    COMMIT_SPEEDUP_THRESHOLD = float(
        os.getenv("COMMIT_SPEEDUP_THRESHOLD", "1.05")
    )
    # Before committing a candidate above the gate, alternate this many
    # re-runs of the incumbent and of the candidate and compare the medians.
    # A single 10-trial timing is noisy enough to pass the gate by chance.
    # Zero disables the confirmation and keeps the single measurement.
    COMMIT_CONFIRM_RUNS = max(
        0, int(os.getenv("COMMIT_CONFIRM_RUNS", "3"))
    )
    # Connection failures to the shared lint/compile service are retried in
    # place. These retries are not repairs: they do not consume the repair
    # budget, call the LLM, or count against the technique.
    NETWORK_RETRY_ATTEMPTS = max(
        1, int(os.getenv("NETWORK_RETRY_ATTEMPTS", "3"))
    )
    NETWORK_RETRY_BASE_DELAY_S = max(
        0.0, float(os.getenv("NETWORK_RETRY_BASE_DELAY_S", "1.0"))
    )
    # A medium-confidence early-stop verdict is deferred once per version by
    # this many steps, so the model sees the outcome of one more experiment
    # before ending the run. Zero disables the grace period.
    EARLY_STOP_MEDIUM_GRACE_STEPS = max(
        0, int(os.getenv("EARLY_STOP_MEDIUM_GRACE_STEPS", "2"))
    )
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
        config_str = f"""
- Using {cls.MODEL} for generation
- Output model directory: {cls.OUTPUT_MODEL_NAME}
- GPU: {cls.GPU_MODEL} / {cls.GPU_FORM_FACTOR} ({cls.GPU_SM})
- Compiler server: {cls.COMPILE_SERVER_URL}
- GPU server: {cls.GPU_SERVER_URL}
- Max steps: {cls.NUM_ITERATIONS}
"""
        logger.info(f"Config:\n{config_str}")


config = SystemConfig()
