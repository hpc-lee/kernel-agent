import unittest

from src.agents import cute_failure_patterns as patterns


class CuteFailurePatternTests(unittest.TestCase):
    def test_gemm_overload_pattern(self):
        found = patterns.load(
            'error: no instance of overloaded function "cute::gemm" '
            "matches the argument list"
        )
        self.assertEqual([entry.number for entry in found], [1])
        self.assertIn("partition", found[0].cause)

    def test_sm120_pattern(self):
        found = patterns.load(
            'static assertion failed with "No MMA matches SM120 for '
            'given data types."'
        )
        self.assertEqual([entry.number for entry in found], [5])

    def test_runtime_pattern_is_not_a_compile_match(self):
        text = 'identifier "__syncthreads" is undefined'
        self.assertEqual(patterns.load(text, kind="compile"), [])
        runtime = patterns.load(text, kind="runtime")
        self.assertEqual([entry.number for entry in runtime], [10])

    def test_render_is_bounded_and_carries_cause_fix_evidence(self):
        found = patterns.load(
            'no instance of overloaded function "cute::gemm"\n'
            'static assertion failed with "No MMA matches SM120"'
        )
        text = patterns.render(found, limit=2)
        self.assertIn("Cause:", text)
        self.assertIn("Fix:", text)
        self.assertIn("Evidence:", text)
        self.assertLessEqual(text.count("Evidence:"), 2)

    def test_library_has_ten_complete_entries(self):
        entries = patterns._parse(
            patterns.PATTERNS_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(len(entries), 10)
        for entry in entries:
            self.assertTrue(entry.match, entry.number)
            self.assertTrue(entry.cause, entry.number)
            self.assertTrue(entry.fix, entry.number)
            self.assertTrue(entry.evidence, entry.number)


if __name__ == "__main__":
    unittest.main()
