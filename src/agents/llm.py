"""LLM client, retries, and structured-response parsing.

This is the only module that talks to the model service. Business code uses
the ``ChatModel`` protocol so tests can supply a fake.
"""
from __future__ import annotations

import asyncio
import random
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import openai
from loguru import logger

from ..config import config

__all__ = [
    "ChatModel",
    "OpenAIChatModel",
    "ParseError",
    "LLMResponse",
    "NoResponseError",
    "llm_request",
    "llm_request_openai",
    "llm_request_retry",
    "extract_code_from_response",
    "parse_field",
    "parse_block",
    "parse_code_fence",
    "parse_operator_type",
    "parse_optimal",
    "to_dict_recursive",
]

# Per-call LLM timeout. Max-effort thinking with long strategy prompts can
# take several minutes; a hung request still fails in time for the retry logic.
TIMEOUT = 900

oai_client = None
if config.API_KEY and config.LLM_BASE_URL:
    oai_client = openai.AsyncOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.API_KEY,
        timeout=TIMEOUT,
    )


class ParseError(ValueError):
    """The model response did not contain the required field or code block."""


@runtime_checkable
class ChatModel(Protocol):
    async def complete(self, prompt: str, *, purpose: str = "") -> str: ...


class OpenAIChatModel:
    """``ChatModel`` backed by the shared OpenAI-compatible client."""

    def __init__(self, model: str | None = None, logger=None, max_retries: int = 3):
        self.model = model or config.MODEL
        self.logger = logger
        self.max_retries = max_retries

    async def complete(self, prompt: str, *, purpose: str = "") -> str:
        response = await llm_request_retry(
            [{"role": "user", "content": prompt}],
            model=self.model,
            logger=self.logger,
            max_retries=self.max_retries,
        )
        return response.generations[0] if response.generations else ""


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
    cleaned_text = re.sub(r".*?</think>", "", response_text or "", flags=re.DOTALL)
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


async def llm_request_openai(
    client, messages, n_tasks, model: str
) -> LLMResponse:
    """Streaming generation; thinking is always enabled."""
    args = {
        "model": model,
        "messages": messages,
        "stream": True,
        "n": n_tasks,
    }
    if config.REASONING_EFFORT:
        args["extra_body"] = {"reasoning_effort": config.REASONING_EFFORT}

    start = time.time()
    outputs = [""] * n_tasks
    usage_info = None

    try:
        stream = await client.chat.completions.create(**args)
        async for chunk in stream:
            if hasattr(chunk, "usage") and chunk.usage:
                usage_info = to_dict_recursive(chunk.usage)

            for i, choice in enumerate(chunk.choices):
                if i >= len(outputs):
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
                    outputs[i] = choice.message.content

        end = time.time()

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


async def llm_request(messages, n_tasks=1, model=None) -> LLMResponse:
    """Send a streaming LLM request using the OpenAI-compatible client."""
    if oai_client is None:
        raise RuntimeError(
            "No LLM client configured. Set OPENAI_API_KEY and OPENAI_BASE_URL in .env."
        )
    if not model:
        raise RuntimeError("No model configured. Set MODEL in the environment or .env.")

    return await llm_request_openai(oai_client, messages, n_tasks, model)


async def llm_request_retry(
    messages,
    model,
    logger=None,
    n_tasks: int = 1,
    max_retries: int = 3,
    **kwargs,
) -> LLMResponse:
    """Robust wrapper around llm_request that automatically retries."""
    system_prompt: str | None = kwargs.pop("system_prompt", None)
    max_attempts = kwargs.pop("max_attempts", None)
    if max_attempts is not None:
        max_retries = max_attempts

    if kwargs:
        import warnings as _warnings

        _warnings.warn(
            f"[llm_request_retry] Ignoring unrecognised kwargs: {list(kwargs.keys())}",
            RuntimeWarning,
            stacklevel=2,
        )

    if logger is None:
        import logging as _logging

        logger = _logging.getLogger(__name__)

    if system_prompt:
        messages = [{"role": "system", "content": system_prompt}] + list(messages)

    response = None
    tries = 0
    while max_retries is None or tries < max_retries:
        try:
            response = await llm_request(messages, n_tasks=n_tasks, model=model)
            break
        except openai.AuthenticationError as e:
            logger.error(f"LLM authentication error (401): {e}")
            raise
        except Exception as e:
            if _retryable_llm_error(e):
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
        logger.error("Failed to get an LLM response after max retries.")
        raise RuntimeError("Exceeded max retries")
    return response


# ---------------------------------------------------------------------------
# Structured response parsing
# ---------------------------------------------------------------------------
def parse_field(text: str, field: str) -> str | None:
    """Parse a single-line ``<FIELD>: value`` field."""
    for line in (text or "").splitlines():
        if line.strip().startswith(field + ":"):
            return line.split(":", 1)[1].strip()
    return None


def parse_block(text: str, field: str) -> str | None:
    """Parse a possibly multi-line ``<FIELD>: value`` block."""
    lines = (text or "").splitlines()
    marker = field + ":"
    for i, line in enumerate(lines):
        if line.strip().startswith(marker):
            first = line.split(":", 1)[1].strip()
            body = [first] if first else []
            for nxt in lines[i + 1:]:
                if re.match(r"^[A-Z][A-Z0-9_]*\s*:", nxt.strip()):
                    break
                body.append(nxt)
            value = "\n".join(body).strip()
            return value or None
    return None


def parse_code_fence(text: str) -> str:
    """Extract the first cuda/cu/cpp code block, or raise ``ParseError``."""
    code = extract_code_from_response(text)
    if code is None:
        raise ParseError(
            "The response did not contain a ```cuda/```cu/```cpp code block."
        )
    return code


def parse_operator_type(text: str) -> str | None:
    """Parse OPERATOR_TYPE / OPERATOR, normalized to a lowercase token."""
    value = parse_field(text, "OPERATOR_TYPE") or parse_field(text, "OPERATOR")
    return value.strip().lower() if value else None


def parse_optimal(text: str) -> bool:
    """Parse KERNEL_OPTIMAL; missing field means not optimal."""
    value = parse_field(text, "KERNEL_OPTIMAL")
    return bool(value) and value.strip().lower() in ("true", "yes", "1")
