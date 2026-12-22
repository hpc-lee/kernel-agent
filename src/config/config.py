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
    # Client timeout for one GPU-service job. The aiohttp timeout covers
    # queueing on the shared service plus execution; 3600 (the old value)
    # let one hung job hold a card for an hour (one worker per card),
    # stalling every short job behind it. Measured jobs: evaluate p95
    # ~21s, NCU detail ~12s, so 600s is queue headroom, not execution
    # time. A client timeout is a NetworkError (the candidate was never
    # judged), never a HANG repair.
    GPU_JOB_TIMEOUT_S = float(os.getenv("GPU_JOB_TIMEOUT_S", "600"))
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
    # Use a lower reasoning effort for diagnosis and selection while keeping
    # the global effort for generation. Off by default.
    PHASE_REASONING_EFFORT = os.getenv(
        "PHASE_REASONING_EFFORT", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    PHASE_REASONING_EFFORT_LOW = os.getenv(
        "PHASE_REASONING_EFFORT_LOW", "low"
        ).strip()
    PHASE_REASONING_EFFORT_PURPOSES = os.getenv(
        "PHASE_REASONING_EFFORT_PURPOSES",
        "diagnose,technique,reformat",
    ).strip()
    # Per-request output cap. A truncated response carries its reasoning into
    # the next request, up to LLM_MAX_LENGTH_ATTEMPTS times.
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "60000"))
    LLM_MAX_LENGTH_ATTEMPTS = int(
        os.getenv("LLM_MAX_LENGTH_ATTEMPTS", "10")
        )
    # A reply that carries reasoning but no answer is asked for again this
    # many times before the call is reported as empty.
    LLM_EMPTY_RETRIES = max(0, int(os.getenv("LLM_EMPTY_RETRIES", "1")))
    # A candidate is committed only when it is at least this much faster on
    # the driver's single-shape end-to-end time.
    COMMIT_SPEEDUP_THRESHOLD = float(
        os.getenv("COMMIT_SPEEDUP_THRESHOLD", "1.05")
        )
    # Record a validated candidate's own NCU profile, SASS mechanism, and
    # diff against its base. Observation only: it never changes the commit
    # decision. Off by default so a baseline run is unchanged.
    CANDIDATE_PROFILE = os.getenv(
        "CANDIDATE_PROFILE", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Stage-1 search-shell archive capture. When enabled, correct but
    # uncommitted candidates whose mechanism is present in their SASS are
    # appended to archive.jsonl with a code snapshot for later re-sampling.
    # Off by default: baseline runs do no extra SASS detection and write no
    # archive artifacts. Observation only; it never changes the decision.
    SEARCH_ARCHIVE_ENABLED = os.getenv(
        "SEARCH_ARCHIVE_ENABLED", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Maximum archived candidates; 0 means unlimited (still deduplicated by
    # code_sha256).
    SEARCH_ARCHIVE_MAX = max(
        0, int(os.getenv("SEARCH_ARCHIVE_MAX", "50"))
        )
    # Reserved for a source-review fallback in archive admission. Stage 1
    # only exposes the switch; it never triggers an extra LLM call.
    SEARCH_ARCHIVE_SOURCE_REVIEW = os.getenv(
        "SEARCH_ARCHIVE_SOURCE_REVIEW", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Stage-2 rule-based monitor/selector. Off by default so a stage-1 run
    # keeps the exact single-chain behavior until node selection is wired.
    SEARCH_MONITOR_ENABLED = os.getenv(
        "SEARCH_MONITOR_ENABLED", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Plateau detector window, relative noise floor, and minimum number of
    # steps without a commit before a plateau may trigger.
    SEARCH_PLATEAU_WINDOW = max(
        1, int(os.getenv("SEARCH_PLATEAU_WINDOW", "3"))
        )
    SEARCH_PLATEAU_NOISE_FLOOR = max(
        0.0, float(os.getenv("SEARCH_PLATEAU_NOISE_FLOOR", "0.015"))
        )
    SEARCH_PLATEAU_MIN_STEPS = max(
        1, int(os.getenv("SEARCH_PLATEAU_MIN_STEPS", "10"))
        )
    # After a FALLBACK decision, hold the selected fallback node as the base
    # for this many subsequent steps (or until its next commit releases it).
    SEARCH_FALLBACK_HOLD_STEPS = max(
        0, int(os.getenv("SEARCH_FALLBACK_HOLD_STEPS", "10"))
        )
    # Headroom selector: require at least this many extra missing features
    # and allow a node to be at most this much slower than the best node.
    SEARCH_HEADROOM_MIN_GAP = max(
        0, int(os.getenv("SEARCH_HEADROOM_MIN_GAP", "2"))
        )
    SEARCH_HEADROOM_MAX_SLOWDOWN = max(
        1.0, float(os.getenv("SEARCH_HEADROOM_MAX_SLOWDOWN", "1.5"))
        )
    # Stage-3 clean-slate large-step channel. Off by default; the agent
    # trigger/wiring arrives in a later module. K samples per decision and
    # the per-node cap are defined here for that wiring.
    SEARCH_LARGE_STEP_ENABLED = os.getenv(
        "SEARCH_LARGE_STEP_ENABLED", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    SEARCH_SAMPLE_COUNT = max(
        1, int(os.getenv("SEARCH_SAMPLE_COUNT", "1"))
        )
    SEARCH_LARGE_STEP_MAX_PER_NODE = max(
        0, int(os.getenv("SEARCH_LARGE_STEP_MAX_PER_NODE", "1"))
        )
    # Stage-4 UCB node selection. Off by default: selection keeps the
    # stage-2 selector behavior; reward accounting on nodes is passive.
    SEARCH_UCB_ENABLED = os.getenv(
        "SEARCH_UCB_ENABLED", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    SEARCH_UCB_C = max(
        0.0, float(os.getenv("SEARCH_UCB_C", "1.4"))
        )
    # Every N-th step explores by UCB; <= 0 disables scheduled exploration.
    SEARCH_UCB_EXPLORE_EVERY = int(
        os.getenv("SEARCH_UCB_EXPLORE_EVERY", "5")
        )
    # Align with the global best in the commit gate: a candidate on an
    # exploration base must beat min(base, global best). Off by default.
    SEARCH_GATE_VS_BEST = os.getenv(
        "SEARCH_GATE_VS_BEST", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # On an exploration step (base != global best), exclude techniques
    # already tried on that base node from the technique menu. Off by default.
    SEARCH_ROTATE_ON_EXPLORATION = os.getenv(
        "SEARCH_ROTATE_ON_EXPLORATION", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Archive non-selected valid K-sample candidates as archive nodes.
    # Requires SEARCH_ARCHIVE_ENABLED as well. Off by default.
    SEARCH_SAMPLE_ARCHIVE = os.getenv(
        "SEARCH_SAMPLE_ARCHIVE", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Priority-class menu rules (C2). Off by default so the menu is unchanged.
    SEARCH_PRIORITY_CLASSES = os.getenv(
        "SEARCH_PRIORITY_CLASSES", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    SEARCH_P1_STALE_LIMIT = max(
        1, int(os.getenv("SEARCH_P1_STALE_LIMIT", "15"))
        )
    SEARCH_P3_HEADROOM_GATE = max(
        1e-6, float(os.getenv("SEARCH_P3_HEADROOM_GATE", "1.15"))
        )
    SEARCH_P3_TECHNIQUES = os.getenv(
        "SEARCH_P3_TECHNIQUES",
        "instruction_scheduling_optimization,instruction_reordering,"
        "loop_unrolling,register_pressure_reduction,bank_conflict_padding,"
        "integer_arithmetic_optimization,instruction_footprint_trim,"
        "divergence_instruction_balance,fence_light_sync",
        )
    # C3 GEMM uplift: inject sm90 tensor-core GEMM recipes into the menu
    # when the driver is GEMM and the diagnosis is not compute-bound.
    SEARCH_GEMM_UPLIFT = os.getenv(
        "SEARCH_GEMM_UPLIFT", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Before a candidate is committed, rebuild it against a driver that
    # poisons the output before every launch: a kernel that skips its work
    # on later calls is rejected instead of committed. Verified on the
    # shared services: a kernel that only computes on its first four calls
    # passes the normal validation at 0.002 ms and fails this probe.
    RECOMPUTE_PROBE = os.getenv(
        "RECOMPUTE_PROBE", "true"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Cold restart probe: run the same compiled binary in two fresh
    # processes before committing; a failed second launch rejects the
    # candidate. Infrastructure faults return no verdict and do not block.
    COLD_RESTART_PROBE = os.getenv(
        "COLD_RESTART_PROBE", "true"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Apply the cold restart probe as an extra gate before archiving a
    # correct uncommitted candidate. Off by default.
    ARCHIVE_COLD_RESTART_GATE = os.getenv(
        "ARCHIVE_COLD_RESTART_GATE", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # A single timing near the commit gate can flip the decision. When the
    # single-run speedup falls in [NEAR_GATE_LOW, NEAR_GATE_HIGH], measure
    # the candidate and the incumbent NEAR_GATE_RUNS times each and decide
    # on the medians. Off by default; the single validation timing remains
    # the default behaviour.
    NEAR_GATE_REMEASURE = os.getenv(
        "NEAR_GATE_REMEASURE", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    NEAR_GATE_LOW = float(os.getenv("NEAR_GATE_LOW", "0.95"))
    NEAR_GATE_HIGH = float(os.getenv("NEAR_GATE_HIGH", "1.10"))
    NEAR_GATE_RUNS = max(1, int(os.getenv("NEAR_GATE_RUNS", "3")))
    # Keep a correct, uncommitted candidate as a backup base when it is
    # within BACKUP_MIN_SHARE of the incumbent's time and has a mechanism
    # the incumbent lacks. A later technique whose expected mechanism the
    # incumbent lacks can start from that backup.
    BACKUP_BASE = os.getenv("BACKUP_BASE", "false").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
        )
    BACKUP_LIMIT = max(1, int(os.getenv("BACKUP_LIMIT", "2")))
    BACKUP_MIN_SHARE = float(os.getenv("BACKUP_MIN_SHARE", "0.9"))
    # A backup kept across a commit must still have a feature the new
    # incumbent lacks and be within this share of the new incumbent's time.
    # A missing mechanism can be worth a slower starting point.
    BACKUP_KEEP_SHARE = max(
        1.0, float(os.getenv("BACKUP_KEEP_SHARE", "1.2"))
        )
    # Optional JSON with the measured time of an existing implementation per
    # operator (see src/agents/reference.py). Empty disables the comparison.
    REFERENCE_TIMES_PATH = os.getenv("REFERENCE_TIMES_PATH", "").strip()
    # Optional precomputed analytic roofline JSON; empty disables the
    # evidence line (no file is read).
    ROOFLINE_PATH = os.getenv("ROOFLINE_PATH", "").strip()
    # Stop an operator before its step limit when its current version's
    # speed-of-light metric is saturated and the version is not slower than
    # the measured PyTorch eager (TF32) reference. This is reference parity, not
    # a roofline result. Needs REFERENCE_TIMES_PATH.
    # Off by default: the step limit is otherwise the only stop condition.
    STOP_AT_REFERENCE_PARITY = os.getenv(
        "STOP_AT_REFERENCE_PARITY", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Stop early when NCU has failed consecutively, the reference time is
    # already reached, and no new commit appeared for enough stale rounds.
    NCU_DEGRADED_STOP = os.getenv(
        "NCU_DEGRADED_STOP", "true"
        ).strip().lower() in ("true", "1", "yes", "on")
    NCU_DEGRADED_STOP_FAILURES = max(
        1, int(os.getenv("NCU_DEGRADED_STOP_FAILURES", "5"))
        )
    NCU_DEGRADED_STOP_STALE_ROUNDS = max(
        0, int(os.getenv("NCU_DEGRADED_STOP_STALE_ROUNDS", "1"))
        )
    # After an entry has been implemented this many times on the current
    # version without producing a faster version, it is not offered again
    # until the version changes (0 disables the limit).
    MAX_ATTEMPTS_PER_VERSION = max(
        0, int(os.getenv("MAX_ATTEMPTS_PER_VERSION", "0"))
        )
    # Cross-version limit: an entry validated this many times without a commit
    # since its last commit (or since the operator started when it never
    # committed) is no longer offered, even after a version change (0 disables
    # the limit).
    MAX_ATTEMPTS_WITHOUT_COMMIT = max(
        0, int(os.getenv("MAX_ATTEMPTS_WITHOUT_COMMIT", "0"))
        )
    # How many candidates one diagnosis may produce on the same base without a
    # commit before the loop stops selecting it and looks from a different
    # angle. Bounds a dead end at the diagnosis level rather than the entry
    # level, so a menu with many entries cannot hold the loop for as many
    # steps as it has entries (0 disables the limit).
    MAX_ATTEMPTS_PER_BOTTLENECK = max(
        0, int(os.getenv("MAX_ATTEMPTS_PER_BOTTLENECK", "4"))
        )
    # How many continuation rounds (same-strategy regeneration with the deep
    # analysis's CAUSE/FIX) one strategy may take without a commit. One
    # initial attempt plus this many rounds without a commit retires the
    # strategy and the loop re-diagnoses. Minimum 1.
    MAX_CONTINUATION_STEPS = max(
        1, int(os.getenv("MAX_CONTINUATION_STEPS", "2"))
        )
    # Ask the diagnosis for a confidence and up to two ranked alternatives.
    # The technique selector sees the diagnosis reason and the shortlist; if
    # the primary bottleneck has no selectable strategy, the alternatives are
    # tried in the same step. Off by default.
    DIAGNOSIS_SHORTLIST = os.getenv(
        "DIAGNOSIS_SHORTLIST", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Pass the operator's recent failure notes to the generation prompt as
    # well as the selection prompt. Off by default; the extra prompt text
    # needs its own A/B.
    GENERATION_FAILURE_MEMORY = os.getenv(
        "GENERATION_FAILURE_MEMORY", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
    # Filter the strategy menu by the diagnosed operator type. Only entries
    # that explicitly declare Operator types are filtered; others stay
    # selectable. Off by default.
    OPERATOR_TYPE_FILTER = os.getenv(
        "OPERATOR_TYPE_FILTER", "false"
        ).strip().lower() in ("true", "1", "yes", "on")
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
