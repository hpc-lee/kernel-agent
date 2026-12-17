import unittest

from src.agents.knowledge import KnowledgeBase
from src.agents import prompts


CODE = 'extern "C" void launch_gpu_implementation(float* x, int n) {}\n'
FP32_DRIVER = (
    "auto a = torch::randn({4}, torch::TensorOptions().dtype(torch::kFloat32));\n"
    "void launch_gpu_implementation(float*, int);\n"
)
NCU_WITH_ADVICE = "Kernel: k\n  DRAM throughput: 50.0 %\nNCU ADVICE:\n  - [rule] do x\n"


class SyncPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_generation_has_faithfulness_and_precision_contracts(self):
        prompt = prompts.build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence="- e",
            technique_name="algorithmic_changes",
            generation_excerpt="Apply it.",
            code=CODE,
            driver_code=FP32_DRIVER,
            gpu_info="A40",
            ncu_summary=NCU_WITH_ADVICE,
        )
        self.assertIn("STRATEGY FAITHFULNESS CONTRACT", prompt.text)
        self.assertIn("PRECISION CONTRACT", prompt.text)
        self.assertIn("fp16", prompt.text)
        self.assertIn("TF32", prompt.text)
        self.assertNotIn("NCU ADVICE", prompt.text)

    def test_profile_without_advice_strips_the_tail(self):
        self.assertEqual(
            prompts._profile_without_advice(NCU_WITH_ADVICE),
            "Kernel: k\n  DRAM throughput: 50.0 %",
        )
        self.assertEqual(prompts._profile_without_advice(""), "")

    def test_clip_code_keeps_head_and_tail(self):
        long_code = "A" * 20000 + "//END"
        clipped = prompts._clip_code(long_code, 1000)
        self.assertLessEqual(len(clipped), 1000)
        self.assertTrue(clipped.startswith("AAAA"))
        self.assertIn("code clipped", clipped)
        self.assertTrue(clipped.endswith("//END"))
        self.assertEqual(prompts._clip_code("short"), "short")

    def test_continuation_prompt_shape(self):
        prompt = prompts.build_continuation_prompt(
            self.kb,
            bottleneck="memory_latency_bound",
            technique_name="cp_async_pipelining",
            diagnosis_reason="why",
            generation_excerpt="excerpt",
            code=CODE,
            base_code=CODE,
            diff="+x",
            evidence="- e",
            driver_code=FP32_DRIVER,
            gpu_info="A40",
            ncu_summary=NCU_WITH_ADVICE,
            attempt_number=1,
            budget=3,
        )
        for needle in (
            "CAUSE:",
            "DECISION: CONTINUE: yes|no",
            "FIX:",
            "Continuation attempt 1 of 3",
        ):
            self.assertIn(needle, prompt.text)
        self.assertNotIn("NCU ADVICE", prompt.text)

    def test_commit_audit_and_mechanism_review_prompts(self):
        audit = prompts.build_commit_audit_prompt(
            self.kb,
            strategy_name="cp_async_pipelining",
            reported_strategy="cp_async_pipelining",
            witness_text="any cp_async",
            sass_features="cp_async: false",
            metric_table="DRAM throughput | 50 | 50 | 0",
            evidence="- e",
            code=CODE,
            driver_code=FP32_DRIVER,
            gpu_info="A40",
            rule_verdict="MISMATCH",
        )
        self.assertIn("STRATEGY:", audit.text)
        self.assertIn("EVIDENCE:", audit.text)
        self.assertIn("MISMATCH", audit.text)
        review = prompts.build_mechanism_review_prompt(
            self.kb,
            strategy_name="cp_async_pipelining",
            witness_text="any cp_async",
            sass_features="cp_async: false",
            source_code=CODE,
            evidence="- e",
        )
        self.assertIn("VERDICT: IMPLEMENTED|NOT_IMPLEMENTED|UNCLEAR", review.text)
        self.assertIn("REASON:", review.text)


if __name__ == "__main__":
    unittest.main()
