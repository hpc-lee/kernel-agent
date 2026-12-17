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
from .code_block import CODE_BLOCK_MARKER, CODE_BLOCK_TAGS

__all__ = [
    "ChatModel",
    "OpenAIChatModel",
    "ParseError",
    "LLMResponse",
    "NoResponseError",
    "llm_request",
    "llm_request_openai",
    "llm_request_retry",
    "parse_field",
    "parse_block",
    "parse_code_fence",
    "parse_operator_type",
    "to_dict_recursive",
]

# Per-request LLM timeout, from sending the initial request to the end of the
# streamed output, including the retry loop. A continuation after max_tokens
# is a new request with a fresh limit; there is no per-step budget.
TIMEOUT = 1800

oai_client = None
if config.API_KEY and config.LLM_BASE_URL:
    oai_client = openai.AsyncOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.API_KEY,
        timeout=TIMEOUT,
    )


class ParseError(ValueError):
    """The model response did not contain the required field or code block."""


def _effort_for(purpose: str) -> str:
    """Reasoning effort for one request.

    The global effort is used unless PHASE_REASONING_EFFORT is on, in which
    case diagnosis and selection use PHASE_REASONING_EFFORT_LOW and
    generation/repair keep the global effort.
    """
    if not getattr(config, "PHASE_REASONING_EFFORT", False):
        return config.REASONING_EFFORT
    purposes = {
        item.strip()
        for item in str(
            getattr(config, "PHASE_REASONING_EFFORT_PURPOSES", "")
        ).split(",")
        if item.strip()
    }
    if purpose in purposes:
        return config.PHASE_REASONING_EFFORT_LOW or config.REASONING_EFFORT
    return config.REASONING_EFFORT


@runtime_checkable
class ChatModel(Protocol):
    async def complete(
        self,
        prompt: str,
        *,
        step: int,
        purpose: str = "",
        attempt: int | None = None,
        format_issue: str = "",
    ) -> str: ...


# CJK ideographs / kana / hangul cost roughly one token per character; ASCII
# prose is about four characters per token, and identifiers are split by the
# tokenizer into their ``_``-separated fragments.
_CJK_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\uf900-\ufaff]"
)
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_]+")


def _estimate_tokens(text: str) -> int:
    """Mixed fallback estimate when the gateway does not report usage.

    CJK characters are counted ~1 token each, other characters ~4 chars per
    token, and identifiers are charged per ``_``-separated fragment (a
    tokenizer does not treat ``my_kernel_name`` as a single word).
    """
    if not text:
        return 0
    cjk_tokens = len(_CJK_RE.findall(text))
    remainder = _CJK_RE.sub("", text)
    tokens = cjk_tokens
    for match in _IDENTIFIER_RE.finditer(remainder):
        fragments = [part for part in match.group(0).split("_") if part]
        if fragments:
            tokens += sum(max(1, (len(part) + 3) // 4) for part in fragments)
        else:
            tokens += 1
    non_identifier = _IDENTIFIER_RE.sub("", remainder)
    tokens += (len(non_identifier) + 3) // 4
    return max(1, tokens)


def _token_stats(
    *,
    usage: dict | None,
    prompt: str,
    reasoning: str,
    response: str,
) -> dict:
    """Split usage into prompt / reasoning / answer token counts.

    The gateway reports exact ``prompt_tokens``, ``completion_tokens``, and
    ``completion_tokens_details.reasoning_tokens``. Missing fields fall back to
    the mixed CJK/ASCII estimate, and ``usage_source`` records which applied.
    """
    usage = usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    decode_tokens = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        details.get("reasoning_tokens") if isinstance(details, dict) else None
    )

    if prompt_tokens is None:
        prompt_tokens = _estimate_tokens(prompt)
    if decode_tokens is None:
        decode_tokens = _estimate_tokens(reasoning) + _estimate_tokens(response)
    if reasoning_tokens is None:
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

    usage_source = (
        usage.get("usage_source", "gateway") if usage else "estimated"
    )
    return {
        "prompt_tokens": int(prompt_tokens),
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "usage_source": usage_source,
    }


_TRUNCATED_FINISH_REASONS = {"length", "max_tokens"}
_FINISH_LABELS = {
    "stop": "completed",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
}


def _is_truncated(finish_reason: str | None) -> bool:
    return (finish_reason or "").lower() in _TRUNCATED_FINISH_REASONS


def _finish_label(finish_reason: str | None) -> str | None:
    """Human-readable finish state for the trace log."""
    if not finish_reason:
        return None
    return _FINISH_LABELS.get(finish_reason.lower(), finish_reason)


def _truncation_type(
    finish_reason: str | None, response: str
) -> str | None:
    """Distinguish reasoning truncation from answer truncation.

    ``reasoning``: the output limit was hit before any answer text appeared.
    ``answer``: reasoning finished and the answer was cut off mid-output.
    """
    if not _is_truncated(finish_reason):
        return None
    return "answer" if (response or "").strip() else "reasoning"


_EMPTY_ANSWER_NUDGE = (
    "\n\n---\nYour previous reply contained no answer. Do not repeat your "
    "earlier reasoning; write the final answer now."
)


_CONTINUE_INSTRUCTION = (
    "Your previous reply hit the output limit. Do not repeat the text above. "
    "Write the complete final answer now (one closed ```cuda block), and "
    "keep any further thinking short so the whole file fits the limit."
)


def _scan_splice(text: str) -> tuple[int, int | None, list[str]]:
    """Last safe line end, an unclosed-literal line start, and any issues.

    Safe means: lexically normal, every bracket closed, and not a
    backslash-continued line. Comments and literals never provide a safe point
    until they close. ``fallback`` is the start offset of the line containing
    an unterminated comment/literal; brackets alone do not set it because
    continuing inside a function body is normal.
    """
    state = "normal"
    paren = bracket = brace = 0
    stack: list[tuple[str, int]] = []
    issues: list[str] = []
    literal_start = 1
    literal_line_start = 0
    line_start = 0
    raw_terminator = ""
    last_safe = 0
    line = 1
    i = 0
    n = len(text)

    def continued(pos: int) -> bool:
        j = pos - 1
        while j >= 0 and text[j] in " \t\r":
            j -= 1
        return j >= 0 and text[j] == "\\"

    while i < n:
        ch = text[i]
        if state == "normal":
            if ch == "\n":
                if paren == bracket == brace == 0 and not continued(i):
                    last_safe = i + 1
                line += 1
                line_start = i + 1
                i += 1
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line_comment"
                literal_line_start = line_start
                i += 2
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block_comment"
                literal_start = line
                literal_line_start = line_start
                i += 2
                continue
            if ch == '"':
                state = "string"
                literal_start = line
                literal_line_start = line_start
                i += 1
                continue
            if ch == "'":
                state = "char"
                literal_start = line
                literal_line_start = line_start
                i += 1
                continue
            if ch == "R" and i + 1 < n and text[i + 1] == '"':
                j = i + 2
                while j < n and text[j] not in "(\n" and j - (i + 2) <= 16:
                    j += 1
                if j < n and text[j] == "(":
                    raw_terminator = ")" + text[i + 2 : j] + '"'
                    state = "raw_string"
                    literal_start = line
                    literal_line_start = line_start
                    i = j + 1
                    continue
            if ch == "(":
                paren += 1
                stack.append(("(", line))
            elif ch == "[":
                bracket += 1
                stack.append(("[", line))
            elif ch == "{":
                brace += 1
                stack.append(("{", line))
            elif ch == ")":
                paren = max(0, paren - 1)
                if stack and stack[-1][0] == "(":
                    stack.pop()
                else:
                    issues.append(f"unexpected ')' at line {line}")
            elif ch == "]":
                bracket = max(0, bracket - 1)
                if stack and stack[-1][0] == "[":
                    stack.pop()
                else:
                    issues.append(f"unexpected ']' at line {line}")
            elif ch == "}":
                brace = max(0, brace - 1)
                if stack and stack[-1][0] == "{":
                    stack.pop()
                else:
                    issues.append(f"unexpected '}}' at line {line}")
            i += 1
            continue

        if state == "line_comment":
            if ch == "\n":
                if paren == bracket == brace == 0 and not continued(i):
                    last_safe = i + 1
                state = "normal"
                line += 1
                line_start = i + 1
            i += 1
            continue

        if state == "block_comment":
            if ch == "*" and i + 1 < n and text[i + 1] == "/":
                state = "normal"
                i += 2
                continue
            if ch == "\n":
                line += 1
                line_start = i + 1
            i += 1
            continue

        if state in ("string", "char"):
            quote = '"' if state == "string" else "'"
            if ch == "\\" and i + 1 < n:
                if text[i + 1] == "\n":
                    line += 1
                    line_start = i + 2
                i += 2
                continue
            if ch == quote:
                state = "normal"
                i += 1
                continue
            if ch == "\n":
                line += 1
                line_start = i + 1
            i += 1
            continue

        # raw_string: only the delimiter terminator closes it
        if text.startswith(raw_terminator, i):
            i += len(raw_terminator)
            state = "normal"
            continue
        if ch == "\n":
            line += 1
            line_start = i + 1
        i += 1

    if state == "string":
        issues.append(f"unclosed string starting on line {literal_start}")
    elif state == "char":
        issues.append(f"unclosed char literal starting on line {literal_start}")
    elif state == "block_comment":
        issues.append(f"unclosed block comment starting on line {literal_start}")
    elif state == "raw_string":
        issues.append(f"unclosed raw string starting on line {literal_start}")
    for symbol, opened_line in stack:
        issues.append(f"unclosed '{symbol}' opened on line {opened_line}")
    fallback = (
        literal_line_start
        if state in ("line_comment", "block_comment", "string", "char", "raw_string")
        else None
    )
    return last_safe, fallback, issues


class OpenAIChatModel:
    """``ChatModel`` backed by the shared OpenAI-compatible client.

    When ``trace_dir`` is provided, every logical call is stored under that
    operator folder as request / reasoning / response text files plus a
    ``llm_calls.jsonl`` index. Files are named ``step{step}_{purpose}``;
    repair retries add ``_{attempt}`` (e.g. ``step2_repair_1``). A response
    truncated by the output limit is retried with the accumulated reasoning
    only (partial answers are discarded); those requests add ``_continue{n}``.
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
        format_issue: str = "",
    ) -> str:
        base_call_id = f"step{step}_{self._purpose_slug(purpose)}"
        if attempt is not None:
            base_call_id += f"_{attempt}"

        max_attempts = max(1, config.LLM_MAX_LENGTH_ATTEMPTS)
        max_empty_retries = max(0, int(getattr(config, "LLM_EMPTY_RETRIES", 0)))
        empty_retries = 0
        continuation = ""
        reasoning_parts: list[str] = []
        last_truncation: str | None = None
        for round_index in range(1, max_attempts + 1):
            continuations = round_index - 1 - empty_retries
            call_id = base_call_id
            if continuations:
                call_id += f"_continue{continuations}"
            if empty_retries:
                call_id += f"_empty{empty_retries}"
            # Reasoning truncation carries the latest thinking; answer
            # truncation carries the accumulated partial answer so it can be
            # continued. The original prompt stays fixed.
            request_prompt = prompt + continuation
            if empty_retries:
                request_prompt += _EMPTY_ANSWER_NUDGE

            if self.trace_dir:
                self._write_text(
                    self.trace_dir / "llm_requests" / f"{call_id}.txt",
                    request_prompt,
                )

            start = time.monotonic()
            try:
                request = llm_request_retry(
                    [{"role": "user", "content": request_prompt}],
                    model=self.model,
                    logger=self.logger,
                    max_retries=self.max_retries,
                    max_tokens=config.LLM_MAX_TOKENS,
                    reasoning_effort=_effort_for(purpose),
                )
                # This round's limit covers the request and its retries. A
                # continuation after max_tokens starts a new round and limit.
                response = await asyncio.wait_for(request, timeout=TIMEOUT)
            except asyncio.TimeoutError as exc:
                elapsed_s = time.monotonic() - start
                self._record_call(
                    call_id,
                    step,
                    attempt,
                    request_prompt,
                    error=exc,
                    elapsed_s=elapsed_s,
                    format_issue=format_issue,
                )
                self._warn(
                    f"LLM call {base_call_id} exceeded the {TIMEOUT} s "
                    "request time limit"
                )
                raise _request_timeout_error(base_call_id) from exc
            except Exception as exc:
                elapsed_s = time.monotonic() - start
                self._record_call(
                    call_id,
                    step,
                    attempt,
                    request_prompt,
                    error=exc,
                    elapsed_s=elapsed_s,
                    format_issue=format_issue,
                )
                raise

            elapsed_s = time.monotonic() - start
            text = response.generations[0] if response.generations else ""
            reasoning = response.reasonings[0] if response.reasonings else ""
            finish_reason = (
                response.finish_reasons[0] if response.finish_reasons else None
            )
            truncation = _truncation_type(finish_reason, text)
            dropped_answer_chars = (
                len(text) if truncation == "answer" else 0
            )
            carried = ""
            if truncation is not None and round_index < max_attempts:
                if reasoning:
                    reasoning_parts.append(reasoning)
                carried = "\n".join(reasoning_parts)
                continuation = "\n\n---\n"
                if carried:
                    continuation += (
                        "Reasoning produced so far:\n\n" + carried + "\n\n"
                    )
                continuation += _CONTINUE_INSTRUCTION + "\n"

            self._record_call(
                call_id,
                step,
                attempt,
                request_prompt,
                reasoning=reasoning,
                response=text,
                response_obj=response,
                elapsed_s=elapsed_s,
                dropped_answer_chars=dropped_answer_chars,
                carried_reasoning_chars=len(carried),
                format_issue=format_issue,
            )

            if truncation is None:
                answer = text
                if not answer.strip():
                    if empty_retries < max_empty_retries:
                        # A reply with reasoning but no answer ends the step
                        # for a reason that says nothing about the request;
                        # ask for the answer once more before giving up.
                        empty_retries += 1
                        self._warn(
                            f"LLM call {base_call_id} returned an empty "
                            f"answer; asking again "
                            f"({empty_retries}/{max_empty_retries})"
                        )
                        continue
                    self._warn(
                        f"LLM call {base_call_id} returned an empty answer"
                    )
                    raise _no_response_error(
                        f"LLM call {base_call_id} returned an empty answer"
                    )
                _, _, issues = _scan_splice(answer)
                if issues:
                    self._warn(
                        f"LLM call {base_call_id} (step {step}) final answer "
                        f"is unbalanced after {last_truncation or 'no'} "
                        "truncation: " + "; ".join(issues)
                    )
                return answer

            if round_index >= max_attempts:
                self._warn(
                    f"LLM call {base_call_id} hit the output limit on all "
                    f"{max_attempts} attempts; no usable answer was produced"
                )
                raise _no_response_error(
                    f"LLM call {base_call_id} produced no usable answer "
                    f"after {max_attempts} truncated attempts"
                )

            last_truncation = truncation
            self._warn(
                f"LLM call {call_id} was truncated during {truncation} "
                f"({finish_reason}); retrying "
                f"({round_index}/{max_attempts})"
            )

        raise _no_response_error(
            f"LLM call {base_call_id} produced no usable answer"
        )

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
        attempt: int | None,
        prompt: str,
        *,
        reasoning: str | None = None,
        response: str | None = None,
        error: Exception | None = None,
        response_obj: LLMResponse | None = None,
        elapsed_s: float | None = None,
        dropped_answer_chars: int = 0,
        carried_reasoning_chars: int = 0,
        format_issue: str = "",
    ) -> None:
        if not self.trace_dir:
            return

        if reasoning is not None:
            self._write_text(
                self.trace_dir / "llm_reasonings" / f"{call_id}.txt", reasoning
            )
        if response is not None:
            self._write_text(
                self.trace_dir / "llm_responses" / f"{call_id}.txt", response
            )

        stats = _token_stats(
            usage=response_obj.usage if response_obj else None,
            prompt=prompt,
            reasoning=reasoning or "",
            response=response or "",
        )
        finish_reason = (
            response_obj.finish_reasons[0]
            if response_obj and response_obj.finish_reasons
            else None
        )
        record = {
            "time": artifacts.now_str(),
            "step": step,
            "call": call_id,
            "attempt": attempt,
            "model": self.model,
            "finish": _finish_label(finish_reason),
            "truncation": _truncation_type(finish_reason, response or ""),
            "prompt_tokens": stats["prompt_tokens"],
            "reasoning_tokens": stats["reasoning_tokens"],
            "answer_tokens": stats["answer_tokens"],
            "usage_source": stats["usage_source"],
            "elapsed_s": (
                round(elapsed_s, 3) if elapsed_s is not None else None
            ),
            "error": str(error) if error is not None else None,
            "dropped_answer_chars": dropped_answer_chars,
            "carried_reasoning_chars": carried_reasoning_chars,
        }
        if format_issue:
            record["format_issue"] = format_issue
        if response and any(
            part in call_id for part in ("generate", "repair", "reformat")
        ):
            record["boundary"] = analyze_cuda_boundary(response)
        try:
            artifacts.append_jsonl(self.trace_dir / "llm_calls.jsonl", record)
        except Exception as exc:
            self._warn(f"LLM trace index write failed: {exc}")


class NoResponseError(Exception):
    pass


def _no_response_error(message: str) -> NoResponseError:
    """An LLM call that produced no usable text (empty or fully truncated)."""
    exc = NoResponseError(message)
    exc.kb_stop = "empty-response"
    return exc


def _request_timeout_error(call_id: str) -> NoResponseError:
    """One LLM request exceeded its wall-clock limit."""
    exc = NoResponseError(
        f"LLM call {call_id} exceeded the {TIMEOUT} s request time limit"
    )
    exc.kb_stop = "request-timeout"
    return exc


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


_FENCE_RE = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})(?P<info>.*)$")


def _scan_cuda_fences(text: str) -> tuple[str, list[dict], int]:
    """Strip think segments and locate every fenced block.

    Tilde fences are recorded so the boundary check can reject them; only
    backtick fences are accepted as the reply format.
    """
    cleaned = re.sub(r".*?</think>", "", text or "", flags=re.DOTALL)
    lines = cleaned.splitlines(keepends=True)
    blocks: list[dict] = []
    outside: list[str] = []
    in_block = False
    current: dict | None = None
    offset = 0
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        match = _FENCE_RE.match(line)
        if not in_block:
            if match:
                fence = match.group("fence")
                info = match.group("info").strip()
                tag = info.split()[0] if info else ""
                current = {
                    "char": fence[0],
                    "length": len(fence),
                    "tag": tag,
                    "content_start": offset + len(raw_line),
                    "content_end": len(cleaned),
                    "closed": False,
                }
                in_block = True
            else:
                outside.append(raw_line)
        elif (
            match
            and match.group("fence")[0] == current["char"]
            and len(match.group("fence")) >= current["length"]
            and not match.group("info").strip()
        ):
            current["content_end"] = offset
            current["closed"] = True
            blocks.append(current)
            in_block = False
            current = None
        offset += len(raw_line)
    if in_block and current is not None:
        blocks.append(current)
    outside_chars = sum(
        1 for line in outside for ch in line if not ch.isspace()
    )
    return cleaned, blocks, outside_chars


def _first_block_code(text: str) -> str:
    cleaned, blocks, _ = _scan_cuda_fences(text)
    if not blocks:
        return ""
    first = blocks[0]
    return cleaned[first["content_start"]: first["content_end"]]


def analyze_cuda_boundary(text: str) -> dict:
    """Check whether a reply follows the one-fenced-CUDA-block convention.

    Think segments are removed first. This function only reports; the
    acceptance rules live in ``parse_code_fence``.
    """
    cleaned, blocks, outside_chars = _scan_cuda_fences(text)
    found = bool(blocks)
    first = blocks[0] if blocks else None
    code = (
        cleaned[first["content_start"]: first["content_end"]]
        if first is not None
        else ""
    )
    tag = first["tag"] if first is not None else None
    closed = bool(first["closed"]) if first is not None else False
    marker = first["char"] * first["length"] if first is not None else None
    entry_found = "launch_gpu_implementation" in code

    issues: list[str] = []
    if not found:
        issues.append("no fenced code block")
    else:
        if not closed:
            issues.append(
                "code fence opened but never closed (reply truncated?)"
            )
        if len(blocks) != 1:
            issues.append(
                f"{len(blocks)} code blocks; exactly one is required"
            )
        if outside_chars:
            issues.append(
                f"{outside_chars} characters outside the code block"
            )
        if marker is not None and marker.startswith("~"):
            issues.append(
                f"fenced with {marker} instead of {CODE_BLOCK_MARKER}"
            )
        if tag not in CODE_BLOCK_TAGS:
            issues.append(f"code block tagged '{tag}'")
        if not entry_found:
            issues.append("launch_gpu_implementation not found in the block")

    return {
        "found": found,
        "tag": tag,
        "closed": closed,
        "marker": marker,
        "blocks": len(blocks),
        "code_chars": len(code),
        "outside_chars": outside_chars,
        "entry_found": entry_found,
        "issues": issues,
    }


@dataclass
class LLMResponse:
    input_messages: list[dict]
    generations: list[str]
    usage: dict
    model: str
    num_tasks: int
    reasonings: list[str] = field(default_factory=list)
    finish_reasons: list[str | None] = field(default_factory=list)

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


def _is_bad_request(exc: Exception) -> bool:
    """True for an HTTP 400 rejection from the OpenAI-compatible gateway."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    return status == 400


async def llm_request_openai(
    client,
    messages,
    n_tasks,
    model: str,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    """Streaming generation; thinking is always enabled.

    ``stream_options.include_usage`` asks the gateway to send a final
    usage-only chunk.  Gateways that predate the option answer HTTP 400; the
    request is retried once without it and token counts are estimated
    locally instead of failing the call.
    """
    args = {
        "model": model,
        "messages": messages,
        "stream": True,
        "n": n_tasks,
        "stream_options": {"include_usage": True},
    }
    if max_tokens is not None:
        args["max_tokens"] = max_tokens
    effort = (
        reasoning_effort
        if reasoning_effort is not None
        else config.REASONING_EFFORT
    )
    if effort:
        args["extra_body"] = {"reasoning_effort": effort}

    outputs = [""] * n_tasks
    reasonings = [""] * n_tasks
    finish_reasons: list[str | None] = [None] * n_tasks
    usage_info = None

    try:
        try:
            stream = await client.chat.completions.create(**args)
        except Exception as exc:
            # Usage reporting is optional; do not fail the call for a
            # gateway that does not know stream_options.
            if "stream_options" not in args or not _is_bad_request(exc):
                raise
            logger.warning(
                "Gateway rejected stream_options.include_usage with HTTP 400; "
                "retrying without usage reporting (token counts will be "
                f"estimated): {exc}"
            )
            args.pop("stream_options", None)
            stream = await client.chat.completions.create(**args)

        async for chunk in stream:
            # The usage-only chunk has an empty choices list; read usage
            # before iterating so it is never missed.
            if hasattr(chunk, "usage") and chunk.usage:
                usage_info = to_dict_recursive(chunk.usage)
                usage_info["usage_source"] = "gateway"

            for i, choice in enumerate(
                getattr(chunk, "choices", None) or []
            ):
                if i >= len(outputs):
                    continue

                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason:
                    finish_reasons[i] = finish_reason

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
                        # A non-delta chunk after delta chunks: some
                        # gateways send the full message on the final
                        # chunk. Appending would duplicate content
                        # that already arrived as deltas; overwriting
                        # (the old behaviour) discards deltas when
                        # the message carries the full text. Keep
                        # whichever is the complete text: the full
                        # message wins only when it is at least as
                        # long as what was accumulated.
                        if content and len(content) >= len(outputs[i]):
                            outputs[i] = content
                        reasonings[i] += _reasoning_text(message)

        if not usage_info:
            prompt_tokens = sum(
                _estimate_tokens(message.get("content") or "")
                for message in messages
            )
            completion_tokens = sum(
                _estimate_tokens(output) for output in outputs
            )
            usage_info = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "usage_source": "estimated",
            }

        return LLMResponse(
            deepcopy(messages),
            outputs,
            usage_info,
            model,
            n_tasks,
            reasonings=reasonings,
            finish_reasons=finish_reasons,
        )
    except Exception as e:
        logger.error(f"Error during streaming response: {e}")
        raise


async def llm_request(
    messages,
    n_tasks=1,
    model=None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    """Send a streaming LLM request using the OpenAI-compatible client."""
    if oai_client is None:
        raise RuntimeError(
            "No LLM client configured. Set OPENAI_API_KEY and OPENAI_BASE_URL in .env."
        )
    if not model:
        raise RuntimeError("No model configured. Set MODEL in the environment or .env.")

    return await llm_request_openai(
        oai_client,
        messages,
        n_tasks,
        model,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )


async def llm_request_retry(
    messages,
    model,
    logger=None,
    n_tasks: int = 1,
    max_retries: int = 3,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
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
            response = await llm_request(
                messages,
                n_tasks=n_tasks,
                model=model,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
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
    """Parse a single-line ``<FIELD>: value`` field.

    Models often decorate fields with a list bullet or markdown emphasis
    (``- FIELD:``, ``**FIELD**:``, ``1. FIELD:``, backticks). Strip that
    decoration at the parsing layer so a valid answer is not silently
    treated as missing.
    """
    pattern = re.compile(
        rf"^\s*(?:[-*+]\s+|\d+[.)]\s+)?\**\s*`?"
        rf"{re.escape(field)}\**\s*`?\s*:\s*(?:\*\*\s*)?(.*)$"
    )
    for line in (text or "").splitlines():
        match = pattern.match(line)
        if match:
            return match.group(1).strip()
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


def parse_code_fence(text: str, *, require_entry: bool = True) -> str:
    """Validate and extract one closed backtick-fenced cuda/cu code block.

    Exactly one closed block tagged ``cuda`` or ``cu`` is required, with no
    non-whitespace text outside it. Tilde fences are rejected. ``require_entry``
    rejects a block without the ``launch_gpu_implementation`` entry point.
    """
    boundary = analyze_cuda_boundary(text)
    if not boundary["found"]:
        raise ParseError("no fenced code block")
    if boundary["marker"].startswith("~"):
        raise ParseError(
            f"fenced with {boundary['marker']} instead of {CODE_BLOCK_MARKER}"
        )
    if not boundary["closed"]:
        raise ParseError(
            "code fence opened but never closed (reply truncated?)"
        )
    if boundary["blocks"] != 1:
        raise ParseError(
            f"{boundary['blocks']} code blocks; exactly one is required"
        )
    if boundary["tag"] not in CODE_BLOCK_TAGS:
        raise ParseError(
            f"code block tagged '{boundary['tag']}' is not "
            + "/".join(CODE_BLOCK_TAGS)
        )
    code = _first_block_code(text)
    if not code.strip():
        raise ParseError("code block is empty")
    if boundary["outside_chars"]:
        raise ParseError(
            f"{boundary['outside_chars']} characters outside the code block"
        )
    if require_entry and "launch_gpu_implementation" not in code:
        raise ParseError(
            "launch_gpu_implementation not found in the code block"
        )
    return code


def parse_operator_type(text: str) -> str | None:
    """Parse OPERATOR_TYPE / OPERATOR, normalized to a lowercase token."""
    value = parse_field(text, "OPERATOR_TYPE") or parse_field(text, "OPERATOR")
    return value.strip().lower() if value else None


