import unittest

from src.agents.errors import FailureKind
from src.agents.knowledge import (
    COMBINATION_SECTIONS,
    STRATEGY_SECTIONS,
    KnowledgeBase,
    Route,
)


class KnowledgeLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_counts(self):
        expected = {
            "bottlenecks": 19,
            "optimizations": 139,
            "unique_techniques": 102,
            "combination_refs": 38,
            "strategy_docs": 102,
            "combination_docs": 30,
            "bind_rules": 1,
            "constraints": 10,
            "cheat_mappings": 19,
            "pitfalls": 12,
        }
        self.assertEqual(self.kb.stats(), expected)

    def test_strategy_document_shape(self):
        doc = self.kb.strategy_doc("access_pattern_swizzling")
        self.assertIsNotNone(doc)
        self.assertEqual(tuple(doc.sections), STRATEGY_SECTIONS)
        self.assertTrue(doc.generation_excerpt.startswith("## Principle"))
        self.assertIn("Implementation Notes", doc.generation_excerpt)
        self.assertTrue(doc.sections["References"])
        self.assertNotIn("## References", doc.generation_excerpt)

    def test_combination_document_shape(self):
        combo = self.kb.combination_doc("sm80_gemm_cpasync_multistage")
        self.assertIsNotNone(combo)
        self.assertEqual(tuple(combo.sections), COMBINATION_SECTIONS)
        self.assertIn("cp_async_pipelining", combo.members)
        self.assertTrue(combo.generation_excerpt.startswith("## Principle"))
        self.assertIn("Code Example", combo.generation_excerpt)
        self.assertTrue(combo.sections["References"])
        self.assertNotIn("## References", combo.generation_excerpt)

    def test_common_strategy_omits_code_example_from_prompt(self):
        doc = self.kb.strategy_doc("vectorized_memory_access")
        self.assertFalse(doc.include_code_example)
        self.assertTrue(doc.sections["Code Example"])
        self.assertNotIn("## Code Example", doc.generation_excerpt)

    def test_complex_strategy_keeps_code_example_from_prompt(self):
        doc = self.kb.strategy_doc("tma_async_copy")
        self.assertTrue(doc.include_code_example)
        self.assertIn("## Code Example", doc.generation_excerpt)

    def test_vendor_code_example_is_not_injected(self):
        for name in (
            "tcgen05_blackwell",
            "tma_swizzle_bank_conflicts",
        ):
            with self.subTest(name=name):
                doc = self.kb.strategy_doc(name)
                self.assertFalse(doc.include_code_example)
                self.assertNotIn("## Code Example", doc.generation_excerpt)

    def test_tensor_core_precision_example_is_native_cuda(self):
        doc = self.kb.strategy_doc("tensor_core_precision_tuning")
        self.assertTrue(doc.include_code_example)
        self.assertNotIn("cublas", doc.sections["Code Example"].lower())

    def test_routes_and_diagnosis(self):
        self.assertEqual(len(self.kb.bottlenecks_for_route(Route.LAUNCHER)), 2)
        self.assertEqual(len(self.kb.bottlenecks_for_route(Route.KERNEL)), 17)
        self.assertEqual(
            self.kb.bottleneck("thread_divergence_high").diagnosis_method,
            "code+ncu",
        )
        self.assertEqual(
            self.kb.bottleneck("instruction_mix_suboptimal").diagnosis_method,
            "ncu",
        )

    def test_dram_bind_rule(self):
        rules = self.kb.bind_rules()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].rule, "DRAM saturation")
        self.assertEqual(rules[0].verdict, "memory_bandwidth_saturated")
        self.assertEqual(rules[0].recall, "99%")

    def test_launcher_combinations_are_reachable(self):
        api = {c.name for c in self.kb.combinations_for("api_overhead_dominant")}
        transfer = {
            c.name
            for c in self.kb.combinations_for("transfer_bandwidth_limited")
        }
        self.assertEqual(api, {"api_overhead_stack"})
        self.assertEqual(transfer, {"pcie_transfer_pipeline"})
        # a recipe is mounted only under the bottleneck its own Overview names
        compute = {
            c.name
            for c in self.kb.combinations_for("compute_throughput_saturated")
        }
        self.assertIn("sm80_gemm_cpasync_multistage", compute)
        self.assertNotIn("api_overhead_stack", compute)

    def test_architecture_filter_uses_family_not_numeric_order(self):
        def techniques(sm):
            return {
                t.name
                for t in self.kb.techniques_for(
                    "compute_throughput_saturated", sm
                )
            }

        sm90 = techniques("sm_90")
        sm90a = techniques("sm_90a")
        sm103a = techniques("sm_103a")
        sm120 = techniques("sm_120")

        # sm_90a features do not follow the numeric floor to later families.
        self.assertNotIn("wgmma_async", sm90)
        self.assertIn("wgmma_async", sm90a)
        self.assertNotIn("wgmma_async", sm103a)
        self.assertNotIn("wgmma_async", sm120)

        # tcgen05 is Blackwell-datacenter, not consumer Blackwell.
        self.assertNotIn("tcgen05_blackwell", sm90a)
        self.assertIn("tcgen05_blackwell", sm103a)
        self.assertNotIn("tcgen05_blackwell", sm120)

        combos120 = {
            c.name
            for c in self.kb.combinations_for(
                "compute_throughput_saturated", "sm_120"
            )
        }
        self.assertNotIn("sm90_gemm_tma_warpspecialized", combos120)
        self.assertNotIn("sm100_gemm_tcgen05_mainline", combos120)
        self.assertIn("sm80_gemm_cpasync_multistage", combos120)


class MatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_single_strategy_cheat(self):
        text = self.kb.match_cheating("algorithmic_changes")
        self.assertIn("C2.", text)
        self.assertIn("C4.", text)
        self.assertIn("C9.", text)
        self.assertNotIn("C1.", text)

    def test_combination_cheat_union(self):
        text = self.kb.match_cheating("splitk_reduction")
        self.assertIn("inherited", text.lower())
        self.assertIn("not separately audited", text)
        self.assertIn("C1.", text)
        self.assertIn("C2.", text)
        self.assertIn("C9.", text)

    def test_direct_combination_cheat_is_labelled_combination(self):
        text = self.kb.match_cheating("api_overhead_stack")
        self.assertTrue(
            text.startswith("ANTI-CHEAT — COMBINATION `api_overhead_stack`")
        )
        self.assertIn("C1.", text)

    def test_unknown_strategy_cheat_is_empty(self):
        self.assertEqual(self.kb.match_cheating("not_a_strategy"), "")

    def test_four_pitfall_examples(self):
        cases = [
            ("error: expression must have a constant value", "Pitfall 1"),
            ("CUDA error: misaligned address", "Pitfall 10"),
            (
                "error: Arguments mismatch for instruction 'wgmma.mma_async'",
                "Pitfall 12",
            ),
            ("ptxas error: ... uses too much shared data", "Pitfall 9"),
        ]
        for error_text, expected in cases:
            with self.subTest(error_text=error_text):
                self.assertIn(expected, self.kb.match_pitfall(error_text))

    def test_unknown_pitfall_is_empty(self):
        self.assertEqual(self.kb.match_pitfall("everything is fine"), "")

    def test_pitfall_prefers_matching_failure_kind(self):
        text = (
            "CUDA error: misaligned address\n"
            "error: expression must have a constant value"
        )
        runtime = self.kb.match_pitfall(text, kind=FailureKind.RUNTIME)
        self.assertIn("Pitfall 10 -", runtime)
        self.assertNotIn("Pitfall 1 -", runtime)

    def test_pitfall_returns_up_to_two_matches(self):
        result = self.kb.match_pitfall(
            "CUDA error: misaligned address\n"
            "error: expression must have a constant value"
        )
        self.assertEqual(result.count("Pitfall "), 2)

    def test_pitfall_returns_one_when_only_one_matches(self):
        result = self.kb.match_pitfall(
            "error: expression must have a constant value"
        )
        self.assertEqual(result.count("Pitfall "), 1)

    def test_pitfall_falls_back_to_text_match(self):
        compile_text = "error: expression must have a constant value"
        self.assertIn(
            "Pitfall 1",
            self.kb.match_pitfall(compile_text, kind=FailureKind.COMPILE),
        )
        self.assertIn(
            "Pitfall 1",
            self.kb.match_pitfall(compile_text, kind=FailureKind.RUNTIME),
        )
        self.assertIn(
            "Pitfall 10",
            self.kb.match_pitfall(
                "CUDA error: misaligned address",
                kind=FailureKind.NUMERICS,
            ),
        )


if __name__ == "__main__":
    unittest.main()
