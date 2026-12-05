import os
import unittest
from pathlib import Path

from src.agents.knowledge import KnowledgeBase
from src.agents.prompts import (
    POLICIES,
    build_bottleneck_prompt,
    build_generation_prompt,
    build_launcher_prompt,
    build_repair_prompt,
    build_technique_prompt,
)

CODE = 'extern "C" void launch_gpu_implementation(float* x, int n) {}\n'
DRIVER = "void launch_gpu_implementation(float* x, int n);\n"
GPU = "A40 / sm_86"
NCU = "Kernel: k\nDuration: 1.0 ms"
EVIDENCE = "- Route: kernel\n- e2e: 2.0 ms"
GOLDEN_DIR = Path(__file__).parent / "golden"


class PromptBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    @staticmethod
    def names(prompt):
        return [section.name for section in prompt.sections]

    def test_bottleneck_sections(self):
        prompt = build_bottleneck_prompt(
            self.kb,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
            history="- tried x",
        )
        names = self.names(prompt)
        for required in (
            "ROLE",
            "STEP 1 — READ THE CODE FIRST",
            "STEP 2 — IF THE CODE IS CLEAN, DIAGNOSE WITH NCU",
            "OPERATOR TYPE",
            "NCU PROFILE",
            "HISTORICAL STATISTICS ANCHOR",
            "CURRENT KERNEL CODE",
            "TEST HARNESS CONTRACT",
            "HISTORY",
            "TARGET GPU",
            "AVAILABLE BOTTLENECK CATEGORIES",
            "RESPONSE FORMAT",
        ):
            self.assertIn(required, names)
        self.assertIn("KERNEL_OPTIMAL", prompt.text)
        self.assertEqual(prompt.char_count, len(prompt.text))

    def test_launcher_has_no_ncu(self):
        prompt = build_launcher_prompt(
            self.kb,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=EVIDENCE,
            history="",
        )
        names = self.names(prompt)
        self.assertNotIn("NCU PROFILE", names)
        self.assertIn("MEASURED TIME SPLIT", names)
        self.assertIn("CATEGORY A — TRANSFER_BANDWIDTH_LIMITED", names)
        self.assertIn("CATEGORY B — API_OVERHEAD_DOMINANT", names)

    def test_technique_has_no_pitfalls(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
            history="",
        )
        names = self.names(prompt)
        self.assertIn("MEASURED SYNERGY", names)
        self.assertIn("AVAILABLE OPTIMIZATIONS", names)
        self.assertIn("COMBINED OPTIMIZATIONS", names)
        self.assertNotIn("RELEVANT CODE PITFALLS", names)

    def test_generation_injects_only_matched_cheating(self):
        injected = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            precision_note="fp32",
        )
        names = self.names(injected)
        self.assertIn("ANTI-CHEAT", names)
        self.assertIn("C2.", injected.text)
        self.assertIn("C4.", injected.text)
        self.assertIn("C9.", injected.text)
        self.assertNotIn("C1.", injected.text)
        self.assertIn("Do NOT use external libraries", injected.text)
        self.assertNotIn("RELEVANT CODE PITFALLS", names)

        clean = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertNotIn("ANTI-CHEAT", self.names(clean))

    def test_repair_has_no_strategy_ncu_or_history(self):
        error = "error: expression must have a constant value"
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report=error,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
            error_kind="compile",
            pitfalls=self.kb.match_pitfall(error),
        )
        names = self.names(prompt)
        self.assertIn("ERROR KIND", names)
        self.assertIn("compile", prompt.text)
        self.assertIn("CANDIDATE CODE PITFALLS", names)
        self.assertIn("failure kind `compile`", prompt.text)
        self.assertIn("verify before applying", prompt.text)
        self.assertIn("Pitfall 1", prompt.text)
        self.assertNotIn("NCU PROFILE", names)
        self.assertNotIn("HISTORY", names)
        self.assertNotIn("ANTI-CHEAT", names)
        self.assertNotIn("OPTIMIZATION STRATEGY", prompt.text)
        self.assertIn("Do NOT introduce external libraries", prompt.text)
        self.assertEqual(prompt.char_count, len(prompt.text))

    def test_repair_numerics_explains_driver_format(self):
        prompt = build_repair_prompt(
            error_type="NUMERICS VERIFICATION FAILURE",
            error_report="FAIL 001 dist=0 fp16 maxdiff=0.125",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Check precision and indexing.",
            error_kind="numerics",
        )
        self.assertIn("DRIVER OUTPUT FORMAT", self.names(prompt))
        self.assertIn("ERROR KIND", self.names(prompt))
        self.assertIn("FAIL <key> dist=<n> <tag> maxdiff=<x>", prompt.text)
        self.assertIn("failed: N/M checks", prompt.text)

    def test_repair_compile_has_no_driver_format(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: bad thing",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
        )
        self.assertNotIn("DRIVER OUTPUT FORMAT", self.names(prompt))

    def test_policy_table(self):
        self.assertFalse(POLICIES["generation"].include_pitfalls)
        self.assertTrue(POLICIES["generation"].include_cheating)
        self.assertFalse(POLICIES["repair"].include_cheating)
        self.assertTrue(POLICIES["repair"].include_pitfalls)
        self.assertTrue(POLICIES["repair"].include_repair_contract)
        self.assertFalse(POLICIES["bottleneck_launcher"].include_ncu)
        self.assertFalse(POLICIES["technique"].include_pitfalls)


class PromptGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def _assert_golden(self, name, prompt):
        path = GOLDEN_DIR / name
        if os.environ.get("UPDATE_GOLDEN") == "1":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(prompt.text, encoding="utf-8")
        self.assertTrue(path.exists(), f"missing golden file: {path}")
        self.assertEqual(prompt.text, path.read_text(encoding="utf-8"))

    def test_generation_with_cheating(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            precision_note="fp32",
        )
        self._assert_golden("generation_with_cheating.txt", prompt)

    def test_repair_with_pitfall(self):
        error = "error: expression must have a constant value"
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report=error,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
            error_kind="compile",
            pitfalls=self.kb.match_pitfall(error),
        )
        self._assert_golden("repair_with_pitfall.txt", prompt)


if __name__ == "__main__":
    unittest.main()
