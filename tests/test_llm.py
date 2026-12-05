import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.agents.llm import (
    ChatModel,
    LLMResponse,
    OpenAIChatModel,
    ParseError,
    _reasoning_text,
    parse_block,
    parse_code_fence,
    parse_field,
    parse_optimal,
    parse_operator_type,
)


class ParseTests(unittest.TestCase):
    def test_parse_field(self):
        text = "SELECTED_BOTTLENECK: memory_bandwidth_saturated\nREASON: x"
        self.assertEqual(
            parse_field(text, "SELECTED_BOTTLENECK"),
            "memory_bandwidth_saturated",
        )
        self.assertIsNone(parse_field(text, "MISSING"))

    def test_parse_block(self):
        text = (
            "REASON: first line\n"
            "second line\n"
            "NEXT_FIELD: value\n"
        )
        self.assertEqual(parse_block(text, "REASON"), "first line\nsecond line")

    def test_parse_code_fence(self):
        text = "prefix\n```cuda\nint x;\n```\n"
        self.assertEqual(parse_code_fence(text), "int x;\n")
        with self.assertRaises(ParseError):
            parse_code_fence("no code block")

    def test_parse_operator_and_optimal(self):
        text = "OPERATOR_TYPE: GEMM\nKERNEL_OPTIMAL: true\n"
        self.assertEqual(parse_operator_type(text), "gemm")
        self.assertTrue(parse_optimal(text))
        self.assertFalse(parse_optimal("KERNEL_OPTIMAL: false\n"))
        self.assertFalse(parse_optimal("no field"))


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


class TraceTests(unittest.IsolatedAsyncioTestCase):
    async def test_writes_request_reasoning_response_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            response = LLMResponse(
                input_messages=[{"role": "user", "content": "prompt"}],
                generations=["answer"],
                usage={"total_tokens": 3},
                model="m",
                num_tasks=1,
                elapsed_time=0.25,
                reasonings=["thinking"],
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
            self.assertEqual(record["call"], "step1_generate")
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["purpose"], "generate")
            self.assertEqual(record["usage"], {"total_tokens": 3})
            self.assertEqual(record["elapsed_time"], 0.25)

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
            self.assertEqual(record["call"], "step2_repair_3")
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["error"], "boom")
            self.assertIsNone(record["response"])


if __name__ == "__main__":
    unittest.main()
