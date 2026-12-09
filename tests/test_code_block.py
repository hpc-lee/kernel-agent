import re
import unittest

from src.agents.code_block import (
    CODE_BLOCK_MARKER,
    CODE_BLOCK_TAGS,
    code_block_rule,
)
from src.agents.knowledge import KnowledgeBase
from src.agents.prompts import (
    build_generation_prompt,
    build_reformat_prompt,
    build_repair_prompt,
)

CODE = 'extern "C" void launch_gpu_implementation(float* x, int n) {}\n'
DRIVER = "void launch_gpu_implementation(float* x, int n);\n"
GPU = "A40 / sm_86"
EVIDENCE = "- Route: kernel\n- e2e: 2.0 ms"


def _response_format(prompt):
    for section in prompt.sections:
        if section.name == "RESPONSE FORMAT":
            return section.text
    raise AssertionError("prompt has no RESPONSE FORMAT section")


class CodeBlockTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def _format_texts(self):
        generation = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        repair = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: boom",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
        )
        reformat = build_reformat_prompt(code=CODE)
        return {
            "generation": _response_format(generation),
            "repair": _response_format(repair),
            "reformat": _response_format(reformat),
        }

    def test_three_response_format_sections_share_one_rule(self):
        rule = code_block_rule()
        for name, text in self._format_texts().items():
            with self.subTest(prompt=name):
                self.assertEqual(text[: len(rule)], rule)
                supplement = text[len(rule):]
                self.assertNotIn("```", supplement)
                self.assertNotIn("~~~", supplement)

    def test_rule_and_tag_constants_do_not_drift(self):
        rule = code_block_rule()
        described = set(re.findall(r"```([A-Za-z0-9_+-]+)", rule))
        self.assertEqual(described, set(CODE_BLOCK_TAGS))
        self.assertEqual(CODE_BLOCK_MARKER, "```" + CODE_BLOCK_TAGS[0])
        self.assertIn(CODE_BLOCK_MARKER, rule)


if __name__ == "__main__":
    unittest.main()
