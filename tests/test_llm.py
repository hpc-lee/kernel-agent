import unittest

from src.agents.llm import (
    ChatModel,
    ParseError,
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
    async def complete(self, prompt: str, *, purpose: str = "") -> str:
        return "ok"


class ChatProtocolTests(unittest.TestCase):
    def test_fake_matches_protocol(self):
        self.assertIsInstance(FakeChat(), ChatModel)


if __name__ == "__main__":
    unittest.main()
