import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.agents.llm import (
    ChatModel,
    LLMResponse,
    NoResponseError,
    OpenAIChatModel,
    ParseError,
    _estimate_tokens,
    _reasoning_text,
    _token_stats,
    llm_request_openai,
    parse_block,
    parse_code_fence,
    parse_field,
    parse_operator_type,
)
from src.config import config


class ParseTests(unittest.TestCase):
    def test_parse_field(self):
        text = "SELECTED_BOTTLENECK: memory_bandwidth_saturated\nREASON: x"
        self.assertEqual(
            parse_field(text, "SELECTED_BOTTLENECK"),
            "memory_bandwidth_saturated",
        )
        self.assertIsNone(parse_field(text, "MISSING"))

    def test_parse_field_tolerates_markdown_decoration(self):
        expected = "memory_bandwidth_saturated"
        for line in (
            "- SELECTED_BOTTLENECK: memory_bandwidth_saturated",
            "* SELECTED_BOTTLENECK: memory_bandwidth_saturated",
            "1. SELECTED_BOTTLENECK: memory_bandwidth_saturated",
            "**SELECTED_BOTTLENECK**: memory_bandwidth_saturated",
            "**SELECTED_BOTTLENECK:** memory_bandwidth_saturated",
            "`SELECTED_BOTTLENECK`: memory_bandwidth_saturated",
            "  - **SELECTED_BOTTLENECK**: memory_bandwidth_saturated",
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    parse_field(line, "SELECTED_BOTTLENECK"), expected
                )

    def test_parse_block(self):
        text = (
            "REASON: first line\n"
            "second line\n"
            "NEXT_FIELD: value\n"
        )
        self.assertEqual(parse_block(text, "REASON"), "first line\nsecond line")

    def test_parse_code_fence(self):
        text = (
            "```cuda\n"
            "void launch_gpu_implementation() {}\n```\n"
        )
        self.assertEqual(
            parse_code_fence(text),
            "void launch_gpu_implementation() {}\n",
        )
        with self.assertRaises(ParseError):
            parse_code_fence("no code block")

    def test_parse_operator_type(self):
        text = "OPERATOR_TYPE: GEMM\n"
        self.assertEqual(parse_operator_type(text), "gemm")
        self.assertIsNone(parse_operator_type("no field"))


class FakeChat:
    async def complete(
        self,
        prompt: str,
        *,
        step: int,
        purpose: str = "",
        attempt: int | None = None,
    ) -> str:
        return "ok"


class ChatProtocolTests(unittest.TestCase):
    def test_fake_matches_protocol(self):
        self.assertIsInstance(FakeChat(), ChatModel)


class ReasoningTests(unittest.TestCase):
    def test_common_reasoning_fields(self):
        obj = SimpleNamespace(
            reasoning_content="think ",
            reasoning="more",
            thinking=None,
            reasoning_details=[{"text": "details"}],
        )
        text = _reasoning_text(obj)
        self.assertIn("think ", text)
        self.assertIn("more", text)
        self.assertIn("details", text)

    def test_empty(self):
        self.assertEqual(_reasoning_text(None), "")
        self.assertEqual(_reasoning_text(SimpleNamespace()), "")


class TokenStatsTests(unittest.TestCase):
    def test_exact_api_usage(self):
        stats = _token_stats(
            usage={
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "completion_tokens_details": {"reasoning_tokens": 6},
            },
            prompt="prompt",
            reasoning="thinking",
            response="answer",
        )
        self.assertEqual(stats["prompt_tokens"], 20)
        self.assertEqual(stats["reasoning_tokens"], 6)
        self.assertEqual(stats["answer_tokens"], 4)

    def test_fallback_estimate(self):
        stats = _token_stats(
            usage=None,
            prompt="abcd",
            reasoning="abcdefgh",
            response="abcdefghijkl",
        )
        self.assertEqual(stats["prompt_tokens"], 1)
        self.assertEqual(stats["reasoning_tokens"], 2)
        self.assertEqual(stats["answer_tokens"], 3)


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _FakeCompletions:
    def __init__(self, client):
        self._client = client

    async def create(self, **kwargs):
        self._client.calls.append(kwargs)
        effect = self._client.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return _FakeStream(effect)


class _FakeClient:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = []
        self.chat = SimpleNamespace(completions=_FakeCompletions(self))


class _HTTP400(Exception):
    status_code = 400


def _chunk(content=None, finish=None, usage=None, choices=None):
    if choices is None:
        delta = SimpleNamespace(content=content, reasoning_content=None)
        choices = [
            SimpleNamespace(delta=delta, finish_reason=finish, message=None)
        ]
    return SimpleNamespace(choices=choices, usage=usage)


class UsageReportingTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_asks_the_gateway_for_usage(self):
        client = _FakeClient(
            [[_chunk("hello", finish="stop"), _chunk(choices=[])]]
        )
        response = await llm_request_openai(
            client, [{"role": "user", "content": "hi"}], 1, "m"
        )
        self.assertEqual(
            client.calls[0]["stream_options"], {"include_usage": True}
        )
        self.assertEqual(response.generations, ["hello"])

    async def test_usage_only_chunk_with_empty_choices_is_parsed(self):
        usage = {
            "prompt_tokens": 20,
            "completion_tokens": 7,
            "total_tokens": 27,
        }
        client = _FakeClient(
            [[_chunk("hello", finish="stop"), _chunk(usage=usage, choices=[])]]
        )
        response = await llm_request_openai(
            client, [{"role": "user", "content": "hi"}], 1, "m"
        )
        self.assertEqual(response.generations, ["hello"])
        self.assertEqual(response.usage["prompt_tokens"], 20)
        self.assertEqual(response.usage["completion_tokens"], 7)
        self.assertEqual(response.usage["usage_source"], "gateway")

    async def test_stream_options_400_is_retried_without_the_option(self):
        client = _FakeClient(
            [_HTTP400("stream_options is unsupported"), [_chunk("hello")]]
        )
        with patch("src.agents.llm.logger.warning") as warn:
            response = await llm_request_openai(
                client, [{"role": "user", "content": "hi"}], 1, "m"
            )
        self.assertEqual(len(client.calls), 2)
        self.assertIn("stream_options", client.calls[0])
        self.assertNotIn("stream_options", client.calls[1])
        self.assertEqual(response.generations, ["hello"])
        self.assertEqual(response.usage["usage_source"], "estimated")
        self.assertTrue(warn.called)
        self.assertIn("stream_options", str(warn.call_args))

    async def test_missing_usage_uses_the_mixed_cjk_estimate(self):
        prompt = "这是一个没有空格的中文提示"
        answer = "回答也没有空格"
        client = _FakeClient([[_chunk(answer, finish="stop")]])
        response = await llm_request_openai(
            client, [{"role": "user", "content": prompt}], 1, "m"
        )
        self.assertEqual(response.usage["usage_source"], "estimated")
        old_whitespace_estimate = len(prompt.split()) * 4 // 3
        self.assertGreater(
            response.usage["prompt_tokens"], old_whitespace_estimate
        )
        self.assertGreaterEqual(
            response.usage["prompt_tokens"], len(prompt)
        )
        self.assertGreaterEqual(
            response.usage["completion_tokens"], len(answer)
        )

    def test_identifiers_are_counted_by_fragments(self):
        self.assertGreater(
            _estimate_tokens("a_b_c_d_e_f"), _estimate_tokens("abcdef")
        )


class TraceTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _response(text, reasoning, finish_reason):
        return LLMResponse(
            input_messages=[{"role": "user", "content": "prompt"}],
            generations=[text],
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
            model="m",
            num_tasks=1,
            reasonings=[reasoning],
            finish_reasons=[finish_reason],
        )

    async def test_writes_request_reasoning_response_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            usage = {
                "prompt_tokens": 11,
                "completion_tokens": 5,
                "total_tokens": 16,
                "completion_tokens_details": {"reasoning_tokens": 2},
            }
            response = LLMResponse(
                input_messages=[{"role": "user", "content": "prompt"}],
                generations=["answer"],
                usage=usage,
                model="m",
                num_tasks=1,
                reasonings=["thinking"],
                finish_reasons=["stop"],
            )
            with patch(
                "src.agents.llm.llm_request_retry",
                new=AsyncMock(return_value=response),
            ):
                text = await chat.complete(
                    "prompt", step=1, purpose="generate"
                )

            self.assertEqual(text, "answer")
            self.assertEqual(
                (root / "llm_requests" / "step1_generate.txt").read_text(),
                "prompt",
            )
            self.assertEqual(
                (root / "llm_reasonings" / "step1_generate.txt").read_text(),
                "thinking",
            )
            self.assertEqual(
                (root / "llm_responses" / "step1_generate.txt").read_text(),
                "answer",
            )
            record = json.loads(
                (root / "llm_calls.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(record),
                {
                    "time",
                    "step",
                    "call",
                    "attempt",
                    "model",
                    "finish",
                    "truncation",
                    "prompt_tokens",
                    "reasoning_tokens",
                    "answer_tokens",
                    "usage_source",
                    "elapsed_s",
                    "error",
                    "boundary",
                    "dropped_answer_chars",
                    "carried_reasoning_chars",
                },
            )
            self.assertEqual(record["step"], 1)
            self.assertEqual(record["call"], "step1_generate")
            self.assertIsNone(record["attempt"])
            self.assertEqual(record["prompt_tokens"], 11)
            self.assertEqual(record["reasoning_tokens"], 2)
            self.assertEqual(record["answer_tokens"], 3)
            self.assertEqual(record["usage_source"], "gateway")
            self.assertEqual(record["finish"], "completed")
            self.assertIsNone(record["truncation"])
            self.assertIsNotNone(record["elapsed_s"])
            self.assertGreaterEqual(record["elapsed_s"], 0)

    async def test_reformat_records_the_format_issue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            with patch(
                "src.agents.llm.llm_request_retry",
                new=AsyncMock(
                    return_value=self._response("answer", "", "stop")
                ),
            ):
                await chat.complete(
                    "prompt",
                    step=1,
                    purpose="reformat",
                    format_issue="2 code blocks; exactly one is required",
                )
            record = json.loads(
                (root / "llm_calls.jsonl").read_text(encoding="utf-8")
            )
        self.assertEqual(
            record["format_issue"], "2 code blocks; exactly one is required"
        )

    async def test_records_error_and_keeps_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            with patch(
                "src.agents.llm.llm_request_retry",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ):
                with self.assertRaises(RuntimeError):
                    await chat.complete(
                        "prompt", step=2, purpose="repair", attempt=3
                    )

            self.assertTrue(
                (root / "llm_requests" / "step2_repair_3.txt").exists()
            )
            record = json.loads(
                (root / "llm_calls.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(record["step"], 2)
            self.assertEqual(record["call"], "step2_repair_3")
            self.assertEqual(record["attempt"], 3)
            self.assertEqual(record["error"], "boom")
            self.assertIsNone(record["finish"])
            self.assertEqual(record["prompt_tokens"], 2)
            self.assertEqual(record["reasoning_tokens"], 0)
            self.assertEqual(record["answer_tokens"], 0)
            self.assertEqual(record["usage_source"], "estimated")
            self.assertIsNotNone(record["elapsed_s"])

    async def test_reasoning_truncation_continues_with_reasoning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            mock = AsyncMock(
                side_effect=[
                    self._response("", "first thought", "length"),
                    self._response("final answer", "second thought", "stop"),
                ]
            )
            with patch("src.agents.llm.llm_request_retry", new=mock):
                text = await chat.complete(
                    "prompt", step=1, purpose="generate"
                )

            self.assertEqual(text, "final answer")
            self.assertEqual(mock.await_count, 2)
            first_prompt = mock.await_args_list[0].args[0][0]["content"]
            second_prompt = mock.await_args_list[1].args[0][0]["content"]
            self.assertEqual(first_prompt, "prompt")
            self.assertTrue(second_prompt.startswith("prompt"))
            self.assertIn("first thought", second_prompt)
            self.assertEqual(
                mock.call_args_list[0].kwargs["max_tokens"],
                config.LLM_MAX_TOKENS,
            )
            self.assertTrue(
                (root / "llm_requests" / "step1_generate_continue1.txt").exists()
            )
            calls = [
                json.loads(line)
                for line in (root / "llm_calls.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [call["call"] for call in calls],
                ["step1_generate", "step1_generate_continue1"],
            )
            self.assertEqual(calls[0]["finish"], "max_tokens")
            self.assertEqual(calls[0]["truncation"], "reasoning")
            self.assertEqual(calls[0]["dropped_answer_chars"], 0)
            self.assertEqual(
                calls[0]["carried_reasoning_chars"],
                len("first thought"),
            )
            self.assertEqual(calls[1]["finish"], "completed")
            self.assertIsNone(calls[1]["truncation"])

    async def test_reasoning_accumulates_across_truncated_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            mock = AsyncMock(
                side_effect=[
                    self._response("", "first thought", "length"),
                    self._response("", "second thought", "length"),
                    self._response("final answer", "", "stop"),
                ]
            )
            with patch("src.agents.llm.llm_request_retry", new=mock):
                text = await chat.complete(
                    "prompt", step=1, purpose="generate"
                )

            self.assertEqual(text, "final answer")
            third_prompt = mock.await_args_list[2].args[0][0]["content"]
            self.assertIn("first thought", third_prompt)
            self.assertIn("second thought", third_prompt)
            calls = [
                json.loads(line)
                for line in (root / "llm_calls.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                calls[1]["carried_reasoning_chars"],
                len("first thought\nsecond thought"),
            )

    async def test_answer_truncation_discards_the_partial_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            mock = AsyncMock(
                side_effect=[
                    self._response(
                        "partial answer ", "complete thought", "length"
                    ),
                    self._response("rest of answer", "", "stop"),
                ]
            )
            with patch("src.agents.llm.llm_request_retry", new=mock):
                text = await chat.complete(
                    "prompt", step=1, purpose="generate"
                )

            self.assertEqual(text, "rest of answer")
            second_prompt = mock.await_args_list[1].args[0][0]["content"]
            self.assertNotIn("partial answer", second_prompt)
            self.assertIn("complete thought", second_prompt)
            self.assertIn("hit the output limit", second_prompt)
            calls = [
                json.loads(line)
                for line in (root / "llm_calls.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(calls[0]["finish"], "max_tokens")
            self.assertEqual(calls[0]["truncation"], "answer")
            self.assertEqual(
                calls[0]["dropped_answer_chars"], len("partial answer ")
            )
            self.assertEqual(
                calls[0]["carried_reasoning_chars"],
                len("complete thought"),
            )
            self.assertEqual(calls[1]["finish"], "completed")
            self.assertIsNone(calls[1]["truncation"])

    async def test_request_timeout_covers_the_retry_loop(self):
        async def slow(*args, **kwargs):
            await asyncio.sleep(0.05)

        chat = OpenAIChatModel(model="m")
        with patch("src.agents.llm.llm_request_retry", new=slow), patch(
            "src.agents.llm.TIMEOUT", 0.01
        ):
            with self.assertRaises(NoResponseError) as ctx:
                await chat.complete("prompt", step=1, purpose="generate")
        self.assertEqual(
            getattr(ctx.exception, "kb_stop", ""), "request-timeout"
        )

    async def test_each_continuation_gets_a_fresh_time_limit(self):
        responses = [
            self._response("partial answer ", "thought", "length"),
            self._response("final answer", "", "stop"),
        ]

        async def request(*args, **kwargs):
            await asyncio.sleep(0.03)
            return responses.pop(0)

        chat = OpenAIChatModel(model="m")
        with patch("src.agents.llm.llm_request_retry", new=request), patch(
            "src.agents.llm.TIMEOUT", 0.05
        ):
            text = await chat.complete("prompt", step=1, purpose="generate")
        self.assertEqual(text, "final answer")

    async def test_empty_answer_with_a_normal_finish_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            chat = OpenAIChatModel(model="m", trace_dir=Path(tmp))
            with patch(
                "src.agents.llm.llm_request_retry",
                new=AsyncMock(return_value=self._response("", "thought", "stop")),
            ):
                with self.assertRaises(NoResponseError) as ctx:
                    await chat.complete("prompt", step=1, purpose="generate")
        self.assertEqual(
            getattr(ctx.exception, "kb_stop", ""), "empty-response"
        )

    async def test_raises_no_response_after_max_truncations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            attempts = config.LLM_MAX_LENGTH_ATTEMPTS
            mock = AsyncMock(
                side_effect=[
                    self._response("", f"thought {i}", "length")
                    for i in range(1, attempts + 1)
                ]
            )
            with patch("src.agents.llm.llm_request_retry", new=mock):
                with self.assertRaises(NoResponseError) as ctx:
                    await chat.complete(
                        "prompt", step=1, purpose="diagnose"
                    )

            self.assertEqual(
                getattr(ctx.exception, "kb_stop", ""), "empty-response"
            )
            self.assertEqual(mock.await_count, attempts)
            self.assertTrue(
                (
                    root
                    / "llm_requests"
                    / f"step1_diagnose_continue{attempts - 1}.txt"
                ).exists()
            )
            calls = [
                json.loads(line)
                for line in (root / "llm_calls.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(calls), attempts)
            self.assertTrue(
                all(call["finish"] == "max_tokens" for call in calls)
            )
            self.assertTrue(
                all(call["truncation"] == "reasoning" for call in calls)
            )


if __name__ == "__main__":
    unittest.main()
