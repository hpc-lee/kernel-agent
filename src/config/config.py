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

    # Shared compile / GPU services. Full URLs take precedence; otherwise the
    # URL is built from host/port.
    COMPILE_SERVER_HOST = os.getenv("COMPILE_SERVER_HOST", "localhost")
    COMPILE_SERVER_PORT = int(os.getenv("COMPILE_SERVER_PORT", "2011"))
    GPU_SERVER_HOST = os.getenv("GPU_SERVER_HOST", "localhost")
    GPU_SERVER_PORT = int(os.getenv("GPU_SERVER_PORT", "2002"))
    COMPILE_SERVER_URL = os.getenv("COMPILE_SERVER_URL", "").strip() or (
        f"http://{COMPILE_SERVER_HOST}:{COMPILE_SERVER_PORT}"
    )
    GPU_SERVER_URL = os.getenv("GPU_SERVER_URL", "").strip() or (
        f"http://{GPU_SERVER_HOST}:{GPU_SERVER_PORT}"
    )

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
- Iterations: {cls.NUM_ITERATIONS}
"""
        logger.info(f"Config:\n{config_str}")


config = SystemConfig()
