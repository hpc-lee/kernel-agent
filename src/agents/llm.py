"""LLM client, retries, and structured-response parsing.

This is the only module that talks to the model service. Business code uses
the ``ChatModel`` protocol so tests can supply a fake.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import openai
from loguru import logger

from ..config import config
from . import artifacts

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
    async def complete(
        self,
        prompt: str,
        *,
        step: int,
        purpose: str = "",
        attempt: int | None = None,
    ) -> str: ...


def _estimate_tokens(text: str) -> int:
    """Rough fallback when the service does not return usage."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _token_stats(
    *,
    usage: dict | None,
    prompt: str,
    reasoning: str,
    response: str,
    usage_estimated: bool = False,
) -> dict:
    """Split usage into prompt / reasoning / answer token counts.

    The gateway reports exact ``prompt_tokens``, ``completion_tokens``, and
    ``completion_tokens_details.reasoning_tokens``. Missing fields fall back to
    a character-based estimate and are marked as such.
    """
    usage = usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    decode_tokens = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        details.get("reasoning_tokens") if isinstance(details, dict) else None
    )

    has_prompt = prompt_tokens is not None
    has_decode = decode_tokens is not None
    has_reasoning = reasoning_tokens is not None

    if not has_prompt:
        prompt_tokens = _estimate_tokens(prompt)
    if not has_decode:
        decode_tokens = _estimate_tokens(reasoning) + _estimate_tokens(response)
    if not has_reasoning:
        reasoning_chars = len(reasoning or "")
        answer_chars = len(response or "")
        total_chars = reasoning_chars + answer_chars
        reasoning_tokens = (
            round(decode_tokens * reasoning_chars / total_chars)
            if total_chars
            else 0
        )

    decode_tokens = max(int(decode_tokens), int(reasoning_tokens))
    reasoning_tokens = int(reasoning_tokens)
    answer_tokens = decode_tokens - reasoning_tokens

    if usage_estimated or not (has_prompt or has_decode or has_reasoning):
        source = "estimated"
    elif has_prompt and has_decode and has_reasoning:
        source = "api"
    else:
        source = "mixed"

    return {
        "prompt_tokens": int(prompt_tokens),
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "decode_tokens": decode_tokens,
        "token_source": source,
    }


class OpenAIChatModel:
    """``ChatModel`` backed by the shared OpenAI-compatible client.

    When ``trace_dir`` is provided, every logical call is stored under that
    operator folder as request / reasoning / response text files plus a
    ``llm_calls.jsonl`` index. Files are named ``step{step}_{purpose}``;
    retries within one step add ``_{attempt}`` (e.g. ``step2_repair_1``).
    """

    def __init__(
        self,
        model: str | None = None,
        logger=None,
        max_retries: int = 3,
        trace_dir: str | Path | None = None,
    ):
        self.model = model or config.MODEL
        self.logger = logger
        self.max_retries = max_retries
        self.trace_dir = Path(trace_dir) if trace_dir else None

    async def complete(
        self,
        prompt: str,
        *,
        step: int,
        purpose: str = "",
        attempt: int | None = None,
    ) -> str:
        call_id = f"step{step}_{self._purpose_slug(purpose)}"
        if attempt is not None:
            call_id += f"_{attempt}"
        if self.trace_dir:
            self._write_text(
                self.trace_dir / "llm_requests" / f"{call_id}.txt", prompt
            )

        start = time.monotonic()
        try:
            response = await llm_request_retry(
                [{"role": "user", "content": prompt}],
                model=self.model,
                logger=self.logger,
                max_retries=self.max_retries,
            )
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            self._record_call(
                call_id,
                step,
                purpose,
                attempt,
                prompt,
                error=exc,
                elapsed_ms=elapsed_ms,
            )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000
        text = response.generations[0] if response.generations else ""
        reasoning = response.reasonings[0] if response.reasonings else ""
        self._record_call(
            call_id,
            step,
            purpose,
            attempt,
            prompt,
            reasoning=reasoning,
            response=text,
            response_obj=response,
            elapsed_ms=elapsed_ms,
        )
        return text

    @staticmethod
    def _purpose_slug(purpose: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", purpose or "call").strip("_")
        return slug or "call"

    def _warn(self, message: str) -> None:
        target = self.logger or logger
        target.warning(message)

    def _write_text(self, path: Path, text: str) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text or "", encoding="utf-8")
            return True
        except Exception as exc:
            self._warn(f"LLM trace write failed for {path}: {exc}")
            return False

    def _record_call(
        self,
        call_id: str,
        step: int,
        purpose: str,
        attempt: int | None,
        prompt: str,
        *,
        reasoning: str | None = None,
        response: str | None = None,
        error: Exception | None = None,
        response_obj: LLMResponse | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        if not self.trace_dir:
            return

        reasoning_written = (
            self._write_text(
                self.trace_dir / "llm_reasonings" / f"{call_id}.txt", reasoning
            )
            if reasoning is not None
            else False
        )
        response_written = (
            self._write_text(
                self.trace_dir / "llm_responses" / f"{call_id}.txt", response
            )
            if response is not None
            else False
        )

        status = "error" if error is not None else "ok"
        record = {
            "time": artifacts.now_str(),
            "call": call_id,
            "purpose": purpose,
            "model": self.model,
            "status": status,
            "request": f"llm_requests/{call_id}.txt",
            "reasoning": (
                f"llm_reasonings/{call_id}.txt" if reasoning_written else None
            ),
            "response": (
                f"llm_responses/{call_id}.txt" if response_written else None
            ),
            "request_chars": len(prompt or ""),
            "reasoning_chars": len(reasoning or ""),
            "response_chars": len(response or ""),
            "usage": response_obj.usage if response_obj else None,
            "elapsed_time": response_obj.elapsed_time if response_obj else None,
            "error": str(error) if error is not None else None,
        }

        stats = _token_stats(
            usage=response_obj.usage if response_obj else None,
            prompt=prompt,
            reasoning=reasoning or "",
            response=response or "",
            usage_estimated=(
                response_obj.usage_estimated if response_obj else False
            ),
        )
        usage_record = {
            "time": artifacts.now_str(),
            "step": step,
            "type": purpose,
            "attempt": attempt,
            "call": call_id,
            "status": status,
            **stats,
            "elapsed_ms": (
                round(elapsed_ms, 1) if elapsed_ms is not None else None
            ),
        }

        for name, entry in (
            ("llm_calls.jsonl", record),
            ("llm_usage.jsonl", usage_record),
        ):
            try:
                artifacts.append_jsonl(self.trace_dir / name, entry)
            except Exception as exc:
                self._warn(f"LLM trace write failed for {name}: {exc}")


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
    reasonings: list[str] = field(default_factory=list)
    usage_estimated: bool = False

    def __str__(self):
        return str(asdict(self))


_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")


def _reasoning_text(obj) -> str:
    """Collect streamed reasoning text from common provider fields."""
    if obj is None:
        return ""
    if isinstance(obj, dict):
        extra = obj

        def get_value(name):
            return obj.get(name)

    else:
        extra = getattr(obj, "model_extra", None) or {}

        def get_value(name):
            return getattr(obj, name, None)

    parts: list[str] = []
    seen: set[str] = set()
    for name in _REASONING_FIELDS:
        value = get_value(name)
        if value is None and isinstance(extra, dict):
            value = extra.get(name)
        if not value:
            continue
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, default=str)
        )
        if text and text not in seen:
            seen.add(text)
            parts.append(text)

    details = get_value("reasoning_details")
    if details is None and isinstance(extra, dict):
        details = extra.get("reasoning_details")
    if details:
        text = (
            details
            if isinstance(details, str)
            else json.dumps(details, ensure_ascii=False, default=str)
        )
        if text not in seen:
            parts.append(text)
    return "".join(parts)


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
    reasonings = [""] * n_tasks
    usage_info = None

    try:
        stream = await client.chat.completions.create(**args)
        async for chunk in stream:
            if hasattr(chunk, "usage") and chunk.usage:
                usage_info = to_dict_recursive(chunk.usage)

            for i, choice in enumerate(chunk.choices):
                if i >= len(outputs):
                    continue

                delta = getattr(choice, "delta", None)
                delta_content = (
                    getattr(delta, "content", None) if delta is not None else None
                )
                delta_reasoning = (
                    _reasoning_text(delta) if delta is not None else ""
                )
                if delta_content or delta_reasoning:
                    if delta_content:
                        outputs[i] += delta_content
                    reasonings[i] += delta_reasoning
                else:
                    message = getattr(choice, "message", None)
                    if message is not None:
                        content = getattr(message, "content", None)
                        if content:
                            outputs[i] = content
                        reasonings[i] += _reasoning_text(message)

        end = time.time()
        usage_estimated = not usage_info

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
            reasonings=reasonings,
            usage_estimated=usage_estimated,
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
