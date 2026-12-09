import json
import tempfile
import unittest
from pathlib import Path

from src.agents.llm import (
    OpenAIChatModel,
    ParseError,
    analyze_cuda_boundary,
    parse_code_fence,
)

CODE = "void launch_gpu_implementation() {}\n"


class CudaBoundaryTests(unittest.TestCase):
    def test_clean_reply_has_no_issues(self):
        analysis = analyze_cuda_boundary(f"```cuda\n{CODE}```")
        self.assertTrue(analysis["found"])
        self.assertTrue(analysis["closed"])
        self.assertEqual(analysis["tag"], "cuda")
        self.assertEqual(analysis["blocks"], 1)
        self.assertTrue(analysis["entry_found"])
        self.assertEqual(analysis["issues"], [])

    def test_prose_outside_the_block_is_rejected(self):
        text = f"Here is the kernel:\n```cuda\n{CODE}```\nIt should pass."
        analysis = analyze_cuda_boundary(text)
        self.assertGreater(analysis["outside_chars"], 0)
        self.assertIn(
            f"{analysis['outside_chars']} characters outside the code block",
            analysis["issues"],
        )
        with self.assertRaisesRegex(
            ParseError, "characters outside the code block"
        ):
            parse_code_fence(text)

    def test_two_blocks_are_rejected(self):
        text = f"```cuda\n{CODE}```\n```cuda\n{CODE}```"
        analysis = analyze_cuda_boundary(text)
        self.assertEqual(analysis["blocks"], 2)
        self.assertIn(
            "2 code blocks; exactly one is required", analysis["issues"]
        )
        with self.assertRaisesRegex(
            ParseError, "exactly one is required"
        ):
            parse_code_fence(text)

    def test_unclosed_fence_is_reported_as_truncation(self):
        text = "```cuda\nvoid launch_gpu_implementation() {"
        analysis = analyze_cuda_boundary(text)
        self.assertFalse(analysis["closed"])
        self.assertIn(
            "code fence opened but never closed (reply truncated?)",
            analysis["issues"],
        )
        with self.assertRaisesRegex(ParseError, "never closed"):
            parse_code_fence(text)

    def test_wrong_tag_is_reported(self):
        analysis = analyze_cuda_boundary("```python\nprint(1)\n```")
        self.assertEqual(analysis["tag"], "python")
        self.assertIn("code block tagged 'python'", analysis["issues"])
        with self.assertRaisesRegex(ParseError, "tagged 'python'"):
            parse_code_fence("```python\nprint(1)\n```")

    def test_cpp_tag_is_rejected(self):
        with self.assertRaisesRegex(ParseError, "tagged 'cpp'"):
            parse_code_fence(f"```cpp\n{CODE}```")

    def test_empty_block_is_rejected(self):
        with self.assertRaisesRegex(ParseError, "code block is empty"):
            parse_code_fence("```cuda\n   \n```")

    def test_missing_entry_point_is_rejected(self):
        with self.assertRaisesRegex(
            ParseError, "launch_gpu_implementation not found"
        ):
            parse_code_fence("```cuda\nint x;\n```")

    def test_no_fence_is_reported(self):
        analysis = analyze_cuda_boundary("no code here")
        self.assertFalse(analysis["found"])
        self.assertEqual(analysis["issues"], ["no fenced code block"])
        with self.assertRaisesRegex(ParseError, "no fenced code block"):
            parse_code_fence("no code here")

    def test_tilde_fence_is_rejected_instead_of_backticks(self):
        text = f"~~~cuda\n{CODE}~~~"
        analysis = analyze_cuda_boundary(text)
        self.assertEqual(analysis["marker"], "~~~")
        self.assertIn(
            "fenced with ~~~ instead of ```cuda", analysis["issues"]
        )
        with self.assertRaises(ParseError) as ctx:
            parse_code_fence(text)
        self.assertEqual(
            str(ctx.exception), "fenced with ~~~ instead of ```cuda"
        )

    def test_think_segment_is_ignored(self):
        text = (
            "<think>\n```cuda\nnot the answer\n```\n</think>\n"
            f"```cuda\n{CODE}```"
        )
        analysis = analyze_cuda_boundary(text)
        self.assertEqual(analysis["blocks"], 1)
        self.assertGreater(analysis["code_chars"], 0)
        self.assertTrue(analysis["entry_found"])
        self.assertEqual(analysis["issues"], [])
        self.assertEqual(parse_code_fence(text), CODE)

    def test_llm_calls_record_boundary_for_generate_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chat = OpenAIChatModel(model="m", trace_dir=root)
            response = f"```cuda\n{CODE}```"
            chat._record_call(
                "step1_generate", 1, None, "prompt", response=response
            )
            chat._record_call(
                "step1_diagnose", 1, None, "prompt", response=response
            )
            rows = [
                json.loads(line)
                for line in (root / "llm_calls.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        generate, diagnose = rows
        self.assertIn("boundary", generate)
        self.assertTrue(generate["boundary"]["found"])
        self.assertTrue(generate["boundary"]["closed"])
        self.assertNotIn("boundary", diagnose)


if __name__ == "__main__":
    unittest.main()
