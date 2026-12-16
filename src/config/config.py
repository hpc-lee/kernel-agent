import os
import time

from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Timestamps in logs and artifacts are Beijing time by contract. Setting TZ
# here (before any logging handler or datetime call) makes loguru,
# time.localtime and every naive datetime in the process agree, regardless of
# the host timezone. This assignment deliberately overrides a TZ from .env.
os.environ["TZ"] = "Asia/Shanghai"
if hasattr(time, "tzset"):
    time.tzset()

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
    # Continue an interrupted operator from folder/state.json when true.
    # Set RESUME=false in the runner's environment to start over.
    RESUME = os.getenv("RESUME", "true").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )
    # Reasoning effort for thinking-mode calls. Supported levels: low, high, max.
    # Passed to the gateway as {"reasoning_effort": ...}; empty = server default.
    REASONING_EFFORT = os.getenv("REASONING_EFFORT", "max").strip()
    # Per-request output cap. A truncated response carries its reasoning into
    # the next request, up to LLM_MAX_LENGTH_ATTEMPTS times.
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "60000"))
    LLM_MAX_LENGTH_ATTEMPTS = int(
        os.getenv("LLM_MAX_LENGTH_ATTEMPTS", "10")
    )
    # Empty answer retry (no truncation) before treating it as a model fault.
    LLM_EMPTY_RETRIES = max(0, int(os.getenv("LLM_EMPTY_RETRIES", "1")))
    # Timeout for one GPU-service job (compile/run/profile).
    GPU_JOB_TIMEOUT_S = max(
        1.0, float(os.getenv("GPU_JOB_TIMEOUT_S", "600"))
    )
    # Continuation: a correct but uncommitted candidate gets a deep analysis;
    # CONTINUE yes re-generates the same strategy with budget 1 + this value.
    MAX_CONTINUATION_STEPS = max(
        0, int(os.getenv("MAX_CONTINUATION_STEPS", "2"))
    )
    # Retry limits for repeated attempts (0 disables the version limit).
    MAX_ATTEMPTS_PER_VERSION = max(
        0, int(os.getenv("MAX_ATTEMPTS_PER_VERSION", "0"))
    )
    MAX_ATTEMPTS_PER_BOTTLENECK = max(
        0, int(os.getenv("MAX_ATTEMPTS_PER_BOTTLENECK", "4"))
    )
    MAX_ATTEMPTS_WITHOUT_COMMIT = max(
        0, int(os.getenv("MAX_ATTEMPTS_WITHOUT_COMMIT", "0"))
    )
    # Near-gate paired re-measurement.
    NEAR_GATE_REMEASURE = os.getenv(
        "NEAR_GATE_REMEASURE", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    NEAR_GATE_LOW = float(os.getenv("NEAR_GATE_LOW", "0.95"))
    NEAR_GATE_HIGH = float(os.getenv("NEAR_GATE_HIGH", "1.10"))
    NEAR_GATE_RUNS = max(1, int(os.getenv("NEAR_GATE_RUNS", "3")))
    # Backup bases.
    BACKUP_BASE = os.getenv("BACKUP_BASE", "false").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )
    BACKUP_LIMIT = max(1, int(os.getenv("BACKUP_LIMIT", "2")))
    BACKUP_MIN_SHARE = float(os.getenv("BACKUP_MIN_SHARE", "0.9"))
    BACKUP_KEEP_SHARE = max(
        1.0, float(os.getenv("BACKUP_KEEP_SHARE", "1.2"))
    )
    # Reference time and reference-parity stop.
    REFERENCE_TIMES_PATH = os.getenv("REFERENCE_TIMES_PATH", "").strip()
    STOP_AT_REFERENCE_PARITY = os.getenv(
        "STOP_AT_REFERENCE_PARITY", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    # Commit-time recompute probe and candidate observation.
    RECOMPUTE_PROBE = os.getenv(
        "RECOMPUTE_PROBE", "true"
    ).strip().lower() in ("true", "1", "yes", "on")
    CANDIDATE_PROFILE = os.getenv(
        "CANDIDATE_PROFILE", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    # Feature switches (off by default).
    GENERATION_FAILURE_MEMORY = os.getenv(
        "GENERATION_FAILURE_MEMORY", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    OPERATOR_TYPE_FILTER = os.getenv(
        "OPERATOR_TYPE_FILTER", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    DIAGNOSIS_SHORTLIST = os.getenv(
        "DIAGNOSIS_SHORTLIST", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    PHASE_REASONING_EFFORT = os.getenv(
        "PHASE_REASONING_EFFORT", "false"
    ).strip().lower() in ("true", "1", "yes", "on")
    PHASE_REASONING_EFFORT_LOW = os.getenv(
        "PHASE_REASONING_EFFORT_LOW", "low"
    ).strip()
    PHASE_REASONING_EFFORT_PURPOSES = os.getenv(
        "PHASE_REASONING_EFFORT_PURPOSES",
        "diagnose,repair_diagnose,technique,reformat",
    ).strip()
    # A candidate is committed only when it is at least this much faster on
    # the driver's single-shape end-to-end time.
    COMMIT_SPEEDUP_THRESHOLD = float(
        os.getenv("COMMIT_SPEEDUP_THRESHOLD", "1.05")
    )
    # Connection failures to the shared lint/compile service are retried in
    # place. These retries are not repairs: they do not consume the repair
    # budget, call the LLM, or count against the technique.
    NETWORK_RETRY_ATTEMPTS = max(
        1, int(os.getenv("NETWORK_RETRY_ATTEMPTS", "10"))
    )
    NETWORK_RETRY_BASE_DELAY_S = max(
        0.0, float(os.getenv("NETWORK_RETRY_BASE_DELAY_S", "1.0"))
    )
    # A service restart can take minutes: the exponential backoff is capped
    # and each request gets a finite total sleep budget. This is the tradeoff
    # between waiting for the service and never retrying forever.
    NETWORK_RETRY_MAX_DELAY_S = max(
        0.0, float(os.getenv("NETWORK_RETRY_MAX_DELAY_S", "60"))
    )
    NETWORK_RETRY_BUDGET_S = max(
        0.0, float(os.getenv("NETWORK_RETRY_BUDGET_S", "1800"))
    )
    # Consecutive service failures on the same step before aborting the whole
    # run. A dead shared service is not an operator failure.
    INFRA_MAX_CONSECUTIVE_FAILURES = max(
        1, int(os.getenv("INFRA_MAX_CONSECUTIVE_FAILURES", "10"))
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
- Resume from state.json: {cls.RESUME}
"""
        logger.info(f"Config:\n{config_str}")


config = SystemConfig()
