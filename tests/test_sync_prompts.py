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
        self.assertIn("STRATEGY FIDELITY", prompt.text)
        self.assertIn("HARD CONSTRAINTS", prompt.text)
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
        self.assertIn("(truncated)", clipped)
        self.assertTrue(clipped.endswith("//END"))
        self.assertEqual(prompts._clip_code("short"), "short")

    def test_continuation_prompt_shape(self):
        prompt = prompts.build_continuation_prompt(
            technique_name="cp_async_pipelining",
            bottleneck="memory_latency_bound",
            attribution_text="near_miss: the kernel is faster, but not by the margin",
            mechanism_text="cp_async: found in the compiled code",
            metric_table="metric | version | this | change",
            attempt_summary="last attempt: step 1, 1.01x vs version to beat",
            attempt_diff="@@ -1 +1 @@\n-x\n+y",
            strategy_text="cp.async pipelines global loads",
            candidate_evidence="- Route: kernel",
            candidate_code=CODE,
            failure_notes="- none",
        )
        for needle in (
            "CAUSE:",
            "DECISION: CONTINUE: yes or CONTINUE: no",
            "FIX:",
            "ANALYSIS METHOD",
            "MECHANISM CHECK",
            "SOURCE DIFF (base -> candidate)",
        ):
            self.assertIn(needle, prompt.text)
        self.assertEqual(prompt.name, "continue")
        self.assertNotIn("NCU ADVICE", prompt.text)

    def test_commit_audit_and_mechanism_review_prompts(self):
        audit = prompts.build_commit_audit_prompt(
            technique_name="cp_async_pipelining",
            bottleneck="memory_bandwidth_saturated",
            speedup=1.25,
            rule_audit="witness absent: MISMATCH",
            candidate_features={"cp_async": False, "tma_tensor": True},
            base_features={"cp_async": True},
            newcomers=["tma_tensor"],
            relabel_candidates=["tma_async_copy", "cp_async_pipelining"],
            strategy_text="pipeline the loads",
            attempt_diff="+ cp.async;",
            candidate_evidence="- Route: kernel",
            metric_table="DRAM throughput | 50 | 60 | +10",
        )
        self.assertIn("STRATEGY:", audit.text)
        self.assertIn("EVIDENCE:", audit.text)
        self.assertIn("KEEP:", audit.text)
        self.assertIn("MISMATCH", audit.text)
        self.assertEqual(audit.name, "commit_audit")
        review = prompts.build_mechanism_review_prompt(
            technique_name="cp_async_pipelining",
            strategy_text="pipeline the loads",
            diff_text="@@ -1 +1 @@\n-x\n+cp.async",
            diff_stat="+1/-1 lines",
        )
        self.assertIn("IMPLEMENTED", review.text)
        self.assertIn("NOT_IMPLEMENTED", review.text)
        self.assertIn("UNCLEAR", review.text)
        self.assertIn("DIFF (base -> candidate)", review.text)
        self.assertEqual(review.name, "mechanism_review")


if __name__ == "__main__":
    unittest.main()
