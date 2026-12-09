import unittest

from src.agents.llm import trim_to_safe_splice


class SafeSpliceTests(unittest.TestCase):
    def test_truncated_inside_string_falls_back_before_the_line(self):
        text = 'int a = 1;\nconst char* s = "abc\ndef'
        safe, trimmed = trim_to_safe_splice(text)
        self.assertTrue(trimmed)
        self.assertEqual(safe, "int a = 1;\n")

    def test_truncated_inside_line_comment_falls_back_before_the_line(self):
        text = "int a = 1;\n// unfinished comment"
        safe, trimmed = trim_to_safe_splice(text)
        self.assertTrue(trimmed)
        self.assertEqual(safe, "int a = 1;\n")

    def test_truncated_inside_block_comment_falls_back_before_the_block(self):
        text = "int a = 1;\n/* unfinished\ncomment"
        safe, trimmed = trim_to_safe_splice(text)
        self.assertTrue(trimmed)
        self.assertEqual(safe, "int a = 1;\n")

    def test_unclosed_brace_falls_back_to_the_last_balanced_line(self):
        text = "int a = 1;\nvoid f() {\n    int b = 2;\n"
        safe, trimmed = trim_to_safe_splice(text)
        self.assertTrue(trimmed)
        self.assertEqual(safe, "int a = 1;\n")

    def test_asm_string_truncation_does_not_leave_a_half_quote(self):
        text = (
            "#include <cuda_runtime.h>\n"
            "__global__ void k() {\n"
            '    asm volatile("mov.u32 %0, %%laneid;\n'
        )
        safe, trimmed = trim_to_safe_splice(text)
        self.assertTrue(trimmed)
        self.assertEqual(safe, "#include <cuda_runtime.h>\n")
        self.assertNotIn('"', safe)
        self.assertNotIn("asm volatile", safe)

    def test_complete_text_is_returned_unchanged(self):
        text = "int a = 1;\nint b = 2;\n"
        safe, trimmed = trim_to_safe_splice(text)
        self.assertFalse(trimmed)
        self.assertEqual(safe, text)


if __name__ == "__main__":
    unittest.main()
