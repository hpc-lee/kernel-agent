from copy import deepcopy
import openai
import re
import time
import asyncio
import random
from typing import Optional
from loguru import logger
from dataclasses import dataclass, asdict

from ...config import config

__all__ = [
    "generate_code_openai",
    "generate_code",
    "generate_code_retry",
    "LLMResponse",
    "to_dict_recursive",
    "extract_code_from_response",
]

# Per-call LLM timeout. Normal calls finish in seconds (up to ~1min with
# thinking); a hung request should fail fast enough for the retry logic to
# take over instead of stalling an operator for half an hour.
TIMEOUT = 300

# Single OpenAI-compatible client configured from config (OPENAI_API_KEY /
# OPENAI_BASE_URL, e.g. from the project .env file).
oai_client = None
if config.API_KEY and config.LLM_BASE_URL:
    oai_client = openai.AsyncOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.API_KEY,
        timeout=TIMEOUT,
    )


class NoResponseError(Exception):
    pass


def _retryable_llm_error(e: Exception) -> bool:
    """Transient LLM-service errors worth retrying with backoff."""
    if isinstance(
        e,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.InternalServerError,
            openai.APIConnectionError,
            NoResponseError,
        ),
    ):
        return True
    msg = str(e).lower()
    return any(
        s in msg
        for s in (
            "timeout",
            "timed out",
            "time-out",
            "502",
            "bad gateway",
            "rate limit",
            "rate_limited",
            "invalid client",
            "inference connection error",
            "device or resource busy",
        )
    )


def to_dict_recursive(obj):
    obj = dict(obj)
    for k, v in obj.items():
        obj[k] = to_dict_recursive(v) if hasattr(v, "__dict__") else v
    return obj


def extract_code_from_response(response_text, tags=("cuda", "cu", "cpp")) -> str | None:
    # First remove any content inside <think></think> tags if they exist
    # to avoid picking up any code content within the reasoning process.
    cleaned_text = re.sub(r".*?</think>", "", response_text, flags=re.DOTALL)
    # Accept cuda / cu / cpp code fences, in order of preference.
    for tag in tags:
        code_blocks = re.findall(f"```{tag}\n(.*?)```", cleaned_text, re.DOTALL)
        if code_blocks:
            return code_blocks[0]
    return None


@dataclass
class LLMResponse:
    input_messages: list[dict]
    generations: list[str]
    usage: dict
    model: str
    num_tasks: int
    elapsed_time: int

    def __str__(self):
        return str(asdict(self))


async def generate_code_openai(
    client, messages, n_tasks, model: str, thinking: Optional[bool] = None
) -> LLMResponse:
    args = {
        "model": model,
        "messages": messages,
        "stream": config.STREAM
        and config.STREAM.lower() in ("true", "1", "yes", "y", "on"),
        "n": n_tasks,
    }
    # Per-call override wins; otherwise follow the global THINKING config.
    use_thinking = config.THINKING if thinking is None else thinking
    if not use_thinking:
        # Disable the model's hidden internal reasoning (reasoning_content):
        # execution-type tasks (code generation / repair) are faster without
        # it; the strategy document is already in the prompt.
        args["extra_body"] = {"thinking": {"type": "disabled"}}
    elif config.REASONING_EFFORT:
        # Thinking enabled with an explicit effort level (low/high/max).
        args["extra_body"] = {"reasoning_effort": config.REASONING_EFFORT}

    start = time.time()

    if not args.get("stream", False):
        # Handle non-streaming response
        response = await client.chat.completions.create(**args)
        outputs = [choice.message.content for choice in response.choices]

        end = time.time()
        return LLMResponse(
            deepcopy(messages),
            outputs,
            to_dict_recursive(response.usage),
            model,
            n_tasks,
            end - start,
        )
    else:
        # Handle streaming response
        outputs = [""] * n_tasks
        usage_info = None

        try:
            stream = await client.chat.completions.create(**args)
            async for chunk in stream:
                # Check if usage information is available in this chunk
                if hasattr(chunk, "usage") and chunk.usage:
                    usage_info = to_dict_recursive(chunk.usage)

                for i, choice in enumerate(chunk.choices):
                    if i >= len(outputs):
                        # Just in case more choices are returned than requested
                        continue

                    if (
                        hasattr(choice, "delta")
                        and hasattr(choice.delta, "content")
                        and choice.delta.content
                    ):
                        outputs[i] += choice.delta.content
                    elif (
                        hasattr(choice, "message")
                        and hasattr(choice.message, "content")
                        and choice.message.content
                    ):
                        # Some clients might return full messages even in streaming mode
                        outputs[i] = choice.message.content

            # Get final timing
            end = time.time()

            # If we didn't get usage info from the stream, estimate it
            if not usage_info:
                usage_info = {
                    "completion_tokens": sum(
                        len(output.split()) * 4 // 3 for output in outputs
                    ),
                    "prompt_tokens": sum(
                        len(message["content"].split()) * 4 // 3 for message in messages
                    ),
                    "total_tokens": 0,
                }
                usage_info["total_tokens"] = (
                    usage_info["completion_tokens"] + usage_info["prompt_tokens"]
                )

            return LLMResponse(
                deepcopy(messages),
                outputs,
                usage_info,
                model,
                n_tasks,
                end - start,
            )
        except Exception as e:
            logger.error(f"Error during streaming response: {e}")
            raise


async def generate_code(messages, n_tasks=1, model=None, thinking=None) -> LLMResponse:
    """Generate code using the OpenAI-compatible client from config."""
    if oai_client is None:
        raise RuntimeError(
            "No LLM client configured. Set OPENAI_API_KEY and OPENAI_BASE_URL in .env."
        )
    if not model:
        raise RuntimeError("No model configured. Set MODEL in the environment or .env.")

    return await generate_code_openai(oai_client, messages, n_tasks, model, thinking)


async def generate_code_retry(
    messages,
    model,
    logger=None,
    n_tasks: int = 1,
    max_retries: int = 3,
    thinking: Optional[bool] = None,
    **kwargs,
) -> LLMResponse:
    """Robust wrapper around generate_code that automatically retries.

    Parameters
    ----------
    messages : list[dict]
        Chat completion messages (same format as OpenAI/other providers).
    model : str
        LLM model name.
    logger : logging.Logger | None, optional
        Logger for debug/warning messages. A default logger will be created if
        ``None`` is supplied.
    n_tasks : int, default 1
        Number of completions to request.
    max_retries : int | None, optional
        Retry attempts before giving up. If ``None`` the call will keep retrying
        indefinitely.
    **kwargs : Any
        Silently-ignored extra keyword arguments.
    """

    # ------------------------------------------------------------------
    # Backwards-compatibility handling of newly introduced kwargs
    # ------------------------------------------------------------------
    system_prompt: str | None = kwargs.pop("system_prompt", None)
    max_attempts = kwargs.pop("max_attempts", None)
    if max_attempts is not None:
        max_retries = max_attempts

    # If any other unexpected kwargs remain, just ignore them but emit a trace.
    if kwargs:
        import warnings as _warnings
        _warnings.warn(
            f"[generate_code_retry] Ignoring unrecognised kwargs: {list(kwargs.keys())}",
            RuntimeWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------------
    # Ensure we always have a logger instance.
    # ------------------------------------------------------------------
    if logger is None:
        import logging as _logging
        logger = _logging.getLogger(__name__)

    # ------------------------------------------------------------------
    # Prepend system prompt if provided (LLM APIs expect it as first message)
    # ------------------------------------------------------------------
    if system_prompt:
        # Avoid mutating caller-provided list in-place
        messages = [{"role": "system", "content": system_prompt}] + list(messages)

    response = None
    tries = 0
    while max_retries is None or tries < max_retries:
        try:
            response = await generate_code(
                messages, n_tasks=n_tasks, model=model, thinking=thinking
            )
            break
        except openai.AuthenticationError as e:
            # 401 will never succeed on retry.
            logger.error(f"LLM authentication error (401): {e}")
            raise
        except Exception as e:
            if _retryable_llm_error(e):
                # Exponential backoff with jitter to smooth out concurrent requests
                delay = (2**tries) + random.uniform(0, 60)
                logger.warning(
                    f"LLM request failed (attempt {tries}/{max_retries}). "
                    f"Retrying in {delay:.2f} seconds: {e}"
                )
            else:
                logger.error(f"LLM request failed: {e}")
                raise
            await asyncio.sleep(delay)
            tries += 1
    if not response:
        logger.error("Failed to generate code exceeding max retries.")
        raise RuntimeError("Exceeded max retries")
    return response
