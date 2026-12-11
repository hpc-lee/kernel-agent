import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from src.agents.errors import FailureKind
from src.agents.knowledge import (
    COMBINATION_SECTIONS,
    DEFAULT_ROOT,
    STRATEGY_SECTIONS,
    KnowledgeBase,
    KnowledgeError,
    Route,
    _needs_code_example,
    _parse_sections,
    _validate_cheat_ids,
    _validate_code_example,
    _VENDOR_CODE_TOKENS,
    applicable,
    parse_applicable_sm,
)

# Documents whose prose legitimately mixes scopes: cooperative_groups covers
# the sm_80 coalesced_group/tiled_partition subset AND the sm_90+
# cluster_group subset, and the whitelist is document-level, so it must stay
# `all`.
_MIXED_SCOPE_DOCS = {"cooperative_groups"}

_SM_FLOOR_RE = re.compile(
    r"only\s+supported\s+on\s+sm_(\d+)"
    r"|supported\s+only\s+on\s+sm_(\d+)",
    re.I,
)


class KnowledgeLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_counts(self):
        expected = {
            "bottlenecks": 24,
            "optimizations": 155,
            "unique_techniques": 99,
            "combination_refs": 45,
            "strategy_docs": 99,
            "combination_docs": 35,
            "bind_rules": 1,
            "constraints": 13,
            "cheat_mappings": 99,
            "pitfalls": 18,
            "playbooks": 5,
        }
        self.assertEqual(self.kb.stats(), expected)

    def test_new_anti_cheat_constraints_are_loaded(self):
        for cid in ("C11", "C12", "C13"):
            self.assertIn(cid, self.kb._constraints)
            self.assertTrue(self.kb._constraints[cid]["text"])

    def test_missing_technique_mapping_fails_to_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            shutil.copytree(DEFAULT_ROOT, root)
            path = root / "cheating_by_strategy.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["by_strategy"].pop("cuda_graphs")
            path.write_text(
                json.dumps(raw, indent=2), encoding="utf-8"
            )
            with self.assertRaises(KnowledgeError) as ctx:
                KnowledgeBase.load(root)
        self.assertIn("missing techniques", str(ctx.exception))
        self.assertIn("cuda_graphs", str(ctx.exception))

    def test_playbooks_are_loaded_with_known_techniques(self):
        for family in ("scan", "conv", "norm", "pooling", "elementwise"):
            doc = self.kb.playbook(family)
            self.assertIsNotNone(doc)
            self.assertTrue(3 <= len(doc.techniques) <= 5)
            for technique in doc.techniques:
                self.assertIsNotNone(self.kb.strategy_doc(technique))

    def test_operator_family_mapping(self):
        cases = {
            "003_Batched_matrix_multiplication": "",
            "021_Sigmoid": "elementwise",
            "050_conv_standard_2D__square_input__square_kernel": "conv",
            "089_cumsum": "scan",
            "023_Softmax": "norm",
            "041_Max_Pooling_1D": "pooling",
            "094_MSELoss": "norm",
            "088_MinGPTNewGelu": "elementwise",
        }
        for name, family in cases.items():
            self.assertEqual(self.kb.family_for(name), family, name)

    def test_strategy_document_shape(self):
        doc = self.kb.strategy_doc("access_pattern_swizzling")
        self.assertIsNotNone(doc)
        self.assertEqual(tuple(doc.sections), STRATEGY_SECTIONS)
        self.assertTrue(doc.generation_excerpt.startswith("## Principle"))
        self.assertIn("Implementation Notes", doc.generation_excerpt)
        self.assertNotIn("References", doc.sections)
        self.assertNotIn("## References", doc.generation_excerpt)

    def test_combination_document_shape(self):
        combo = self.kb.combination_doc("sm80_gemm_cpasync_multistage")
        self.assertIsNotNone(combo)
        self.assertEqual(tuple(combo.sections), COMBINATION_SECTIONS)
        self.assertIn("cp_async_pipelining", combo.members)
        self.assertTrue(combo.generation_excerpt.startswith("## Principle"))
        self.assertIn("Code Example", combo.generation_excerpt)
        self.assertNotIn("References", combo.sections)
        self.assertNotIn("## References", combo.generation_excerpt)

    def test_common_strategy_omits_code_example_from_prompt(self):
        doc = self.kb.strategy_doc("vectorized_memory_access")
        self.assertFalse(doc.include_code_example)
        self.assertTrue(doc.sections["Code Example"])
        self.assertNotIn("## Code Example", doc.generation_excerpt)

    def test_sm90_cute_example_is_injected(self):
        # sm_90+ documents may carry a local CuTe example; it is injected into
        # the generation prompt instead of an upstream pointer.
        doc = self.kb.strategy_doc("tma_swizzle_bank_conflicts")
        self.assertTrue(doc.include_code_example)
        self.assertIn("make_tma_copy", doc.sections["Code Example"])
        self.assertIn("## Code Example", doc.generation_excerpt)

    def test_vendor_names_and_links_stay_out_of_the_prompt(self):
        # The prompt keeps the implementation approach and the API/instruction
        # names, including the new local Code Examples, but never banned
        # vendor library names (CUTLASS/CuTe are permitted), upstream URLs,
        # or commit hashes.
        doc = self.kb.combination_doc("sm90_gemm_tma_warpspecialized")
        excerpt = doc.generation_excerpt
        self.assertIn("wgmma.mma_async", excerpt)
        self.assertIn("mbarrier", excerpt)
        for token in ("cublas", "github.com", "dc45f979"):
            self.assertNotIn(token, excerpt.lower())

        strategy = self.kb.strategy_doc("tma_async_copy")
        self.assertIn("cp.async.bulk.tensor", strategy.generation_excerpt)
        self.assertIn("mbarrier", strategy.generation_excerpt)
        self.assertNotIn("cublas", strategy.generation_excerpt.lower())

    def test_hidden_code_example_is_not_injected(self):
        for name in ("tcgen05_blackwell", "dynamic_parallelism"):
            doc = self.kb.strategy_doc(name)
            self.assertFalse(doc.include_code_example, name)
            self.assertNotIn("## Code Example", doc.generation_excerpt, name)

    def test_hopper_code_examples_reach_the_prompt(self):
        # These three must actually carry a ```cuda block into the prompt,
        # not just keep one in the document for humans.
        for name in (
            "wgmma_async",
            "setmaxnreg_register_reallocation",
            "tma_async_copy",
        ):
            doc = self.kb.strategy_doc(name)
            self.assertTrue(doc.include_code_example, name)
            self.assertIn("```cuda", doc.generation_excerpt, name)
            self.assertIn("## Code Example", doc.generation_excerpt, name)

    def test_vendor_code_example_is_not_injected(self):
        sections = {
            "Overview": "Target architecture: sm_90",
            "Code Example": "```cuda\ncublasSgemm(...);\n```",
        }
        self.assertFalse(
            _needs_code_example("synthetic_vendor", sections, "sm_90")
        )

    def test_code_examples_are_native_cuda(self):
        # Comments count too: a banned vendor name in a comment still steers
        # the model toward that library. CUTLASS and CuTe are permitted.
        pattern = re.compile(
            r"(cublas|cudnn|cusparse|cufft|thrust|\bcub\b)",
            re.I,
        )
        for directory in ("strategies", "combinations"):
            for path in sorted((Path(self.kb.root) / directory).glob("*.md")):
                if path.name.lower() == "readme.md":
                    continue
                sections = _parse_sections(path.read_text(encoding="utf-8"))
                code = sections.get("Code Example") or ""
                # sm_90+ documents carry an upstream reference instead of a
                # locally maintained example; vendor names are expected there.
                if "upstream reference" in code.lower():
                    continue
                match = pattern.search(code)
                self.assertIsNone(
                    match,
                    f"{path.name}: vendor token in Code Example",
                )
                for token in _VENDOR_CODE_TOKENS:
                    self.assertNotIn(token, code.lower(), f"{path.name}: {token}")

    def test_bulk_tensor_ptx_uses_the_tile_qualifier(self):
        # PTX ISA: the tiled form of cp.async.bulk.tensor requires `.tile`
        # after the source state space; a missing `.tile` is a syntax error.
        # Only the im2col / tile::gather4 / tile::scatter4 variants differ.
        pattern = re.compile(r"cp\.async\.bulk\.tensor\.\d+d\.[^\s\"'\\]+")
        for path in sorted(Path(self.kb.root).rglob("*.md")):
            blocks = re.findall(
                r"```cuda\n(.*?)```",
                path.read_text(encoding="utf-8"),
                flags=re.S,
            )
            for block in blocks:
                for token in pattern.findall(block):
                    parts = token.split(".")
                    if not any(
                        part == "tile"
                        or part.startswith("tile::")
                        or part == "im2col"
                        for part in parts
                    ):
                        self.fail(
                            f"{path.name}: cp.async.bulk.tensor without "
                            f".tile: {token}"
                        )

    def test_code_example_convention_is_validated(self):
        _validate_code_example(
            "ok.md", {"Code Example": "```cuda\nint x;\n```"}
        )
        _validate_code_example(
            "ref.md",
            {"Code Example": "Upstream reference: NVIDIA CUTLASS ..."},
        )
        for sections in (
            {"Code Example": "```cuda\nint x;\n"},  # unterminated
            {"Code Example": "int x;"},  # bare code
            {},  # missing
        ):
            with self.assertRaises(KnowledgeError):
                _validate_code_example("bad.md", sections)

    def test_target_architecture_is_a_whitelist(self):
        docs = (
            list(self.kb._strategy_docs.values())
            + self.kb.all_combinations()
        )
        self.assertEqual(len(docs), 134)
        for doc in docs:
            value = doc.target_arch
            self.assertNotIn("hopper", value.lower(), doc.name)
            if value == "all":
                self.assertIsNone(doc.applicable_sm, doc.name)
                continue
            self.assertIsNotNone(doc.applicable_sm, doc.name)
            tokens = [token.strip() for token in value.split(",")]
            self.assertEqual(
                doc.applicable_sm, frozenset(tokens), doc.name
            )
            for token in tokens:
                self.assertRegex(
                    token, r"^sm_\d{2,3}[a-z]?[*+]?$", doc.name
                )

        invalid = (
            "- Target architecture: sm_90+ (Hopper)",
            "- Target architecture: all (all architectures benefit)",
            "- Target architecture: Hopper",
            "- Target architecture: sm_9a",
            "- Target architecture: sm_1234a",
            "- Target architecture: sm_90++",
            "- Target architecture: ",
            "- Bottleneck type: x",
        )
        for overview in invalid:
            with self.assertRaises(KnowledgeError):
                parse_applicable_sm("x.md", {"Overview": overview})
        self.assertEqual(
            parse_applicable_sm(
                "x.md", {"Overview": "- Target architecture: all"}
            ),
            ("all", None),
        )
        raw, sm_set = parse_applicable_sm(
            "x.md",
            {"Overview": "- Target architecture: sm_90a, sm_100a"},
        )
        self.assertEqual(raw, "sm_90a, sm_100a")
        self.assertEqual(sm_set, frozenset({"sm_90a", "sm_100a"}))
        raw, sm_set = parse_applicable_sm(
            "x.md",
            {"Overview": "- Target architecture: sm_90+, sm_100*"},
        )
        self.assertEqual(raw, "sm_90+, sm_100*")
        self.assertEqual(sm_set, frozenset({"sm_90+", "sm_100*"}))

    def test_documents_that_claim_an_sm_floor_are_not_whitelisted_as_all(self):
        """A doc whose prose says 'only supported on sm_XX' must not be whitelisted `all`.

        The whitelist is the filter and the prose is the promise; when they disagree the
        model is offered a technique it cannot compile. Anything claiming a floor of sm_86
        or higher has to narrow its whitelist instead.
        """
        root = Path(__file__).resolve().parents[1] / "knowledge_base"
        matched = 0
        for folder in ("strategies", "combinations"):
            for path in sorted((root / folder).glob("*.md")):
                if path.stem == "README":
                    continue
                text = path.read_text(encoding="utf-8")
                # Code examples repeat the prose floor; only judge body text.
                prose = re.sub(r"```.*?```", "", text, flags=re.S)
                floors = [
                    int(first or second)
                    for first, second in _SM_FLOOR_RE.findall(prose)
                ]
                if not floors or max(floors) < 86:
                    continue
                matched += 1
                if path.stem in _MIXED_SCOPE_DOCS:
                    continue
                match = re.search(
                    r"Target architecture:\s*(.+)", prose
                )
                self.assertIsNotNone(match, path.stem)
                self.assertNotEqual(
                    match.group(1).strip(),
                    "all",
                    f"{path.stem}: prose claims an sm_90+ floor but the "
                    "whitelist says all",
                )
        self.assertGreater(matched, 0)

    def test_whitelist_membership_not_floor(self):
        self.assertTrue(applicable(None, "sm_100a"))
        self.assertTrue(applicable(None, ""))
        self.assertTrue(applicable(frozenset({"sm_90a"}), "sm_90a"))
        self.assertFalse(applicable(frozenset({"sm_90a"}), "sm_100a"))
        self.assertFalse(applicable(frozenset({"sm_100a"}), "sm_120a"))
        self.assertTrue(
            applicable(
                frozenset({"sm_100a", "sm_103a", "sm_110a"}), "sm_103a"
            )
        )
        # An empty gpu_sm disables filtering even with a narrow whitelist.
        self.assertTrue(applicable(frozenset({"sm_86"}), ""))

    def test_applicable_capability_tokens(self):
        floor = frozenset({"sm_90+"})
        for sm in ("sm_90", "sm_90a", "sm_100a", "sm_121a"):
            self.assertTrue(applicable(floor, sm), sm)
        self.assertFalse(applicable(floor, "sm_86"))

        prefix = frozenset({"sm_90*"})
        self.assertTrue(applicable(prefix, "sm_90"))
        self.assertTrue(applicable(prefix, "sm_90a"))
        self.assertFalse(applicable(prefix, "sm_100a"))

        a_floor = frozenset({"sm_90a+"})
        self.assertTrue(applicable(a_floor, "sm_90a"))
        self.assertTrue(applicable(a_floor, "sm_100a"))
        self.assertTrue(applicable(a_floor, "sm_121a"))
        self.assertFalse(applicable(a_floor, "sm_90"))

    def test_menu_counts_per_sm(self):
        from src.agents.selection import menu_entries

        def menu_names(gpu_sm):
            names = set()
            for bottleneck in self.kb.bottlenecks_for_route(Route.KERNEL):
                techniques, combinations = menu_entries(
                    self.kb, bottleneck.name, gpu_sm
                )
                names.update(t.name for t in techniques)
                names.update(c.name for c in combinations)
            return names

        def strategy_count(gpu_sm):
            return sum(
                1
                for doc in self.kb._strategy_docs.values()
                if applicable(doc.applicable_sm, gpu_sm)
            )

        self.assertEqual(len(self.kb._strategy_docs), 99)
        self.assertEqual(strategy_count("sm_86"), 89)
        self.assertEqual(strategy_count("sm_90a"), 97)
        self.assertEqual(strategy_count("sm_100a"), 98)
        self.assertEqual(strategy_count("sm_120a"), 96)

        sm86 = menu_names("sm_86")
        self.assertNotIn("wgmma_async", sm86)
        self.assertNotIn("tcgen05_blackwell", sm86)
        self.assertNotIn("tmem_allocation_tuning", sm86)
        self.assertIn("cp_async_pipelining", sm86)
        self.assertIn("mma_sync_instructions", sm86)

        sm100 = menu_names("sm_100a")
        self.assertIn("tcgen05_blackwell", sm100)
        self.assertNotIn("wgmma_async", sm100)
        self.assertIn("tma_multicast_swizzle", sm100)

        sm120 = menu_names("sm_120a")
        self.assertNotIn("tcgen05_blackwell", sm120)
        self.assertNotIn("wgmma_async", sm120)
        self.assertIn("cp_async_pipelining", sm120)
        self.assertNotIn("tma_multicast_swizzle", sm120)

    def test_key_whitelists_match_the_hardware_requirements(self):
        from src.agents.selection import menu_entries

        def doc_sm(name):
            doc = self.kb.strategy_doc(name) or self.kb.combination_doc(name)
            return doc.applicable_sm

        self.assertEqual(doc_sm("wgmma_async"), frozenset({"sm_90a"}))
        self.assertEqual(
            doc_sm("setmaxnreg_register_reallocation"),
            frozenset({"sm_90a+"}),
        )
        self.assertEqual(
            doc_sm("tma_async_copy"), frozenset({"sm_90+"})
        )
        self.assertEqual(
            doc_sm("tma_multicast_swizzle"),
            frozenset(
                {"sm_90", "sm_90a", "sm_100a", "sm_103a", "sm_110a"}
            ),
        )
        self.assertEqual(
            doc_sm("tcgen05_blackwell"),
            frozenset({"sm_100*", "sm_103*", "sm_110*"}),
        )
        self.assertEqual(
            doc_sm("tmem_allocation_tuning"),
            frozenset({"sm_100*", "sm_103*", "sm_110*"}),
        )
        self.assertIsNone(doc_sm("cp_async_pipelining"))
        self.assertIsNone(doc_sm("mma_sync_instructions"))

        def menu_names(gpu_sm):
            names = set()
            for bottleneck in self.kb.bottlenecks_for_route(Route.KERNEL):
                techniques, combinations = menu_entries(
                    self.kb, bottleneck.name, gpu_sm
                )
                names.update(t.name for t in techniques)
                names.update(c.name for c in combinations)
            return names

        self.assertNotIn(
            "setmaxnreg_register_reallocation", menu_names("sm_86")
        )
        self.assertIn(
            "setmaxnreg_register_reallocation", menu_names("sm_120a")
        )
        self.assertIn("tma_multicast_swizzle", menu_names("sm_100a"))

    def test_audited_capability_whitelists(self):
        expected = {
            # TMA / cluster / PDL: every family from sm_90 on.
            "tma_async_copy": "sm_90+",
            "tma_swizzle_bank_conflicts": "sm_90+",
            "thread_block_cluster": "sm_90+",
            "cluster_geometry_tuning": "sm_90+",
            "cluster_coordination": "sm_90+",
            "programmatic_dependent_launch": "sm_90+",
            # Consumer-Blackwell cluster/multicast is unmeasured: exact list.
            "tma_multicast_swizzle": (
                "sm_90, sm_90a, sm_100a, sm_103a, sm_110a"
            ),
            # wgmma / setmaxnreg: only the sm_90a capability.
            "wgmma_async": "sm_90a",
            "async_sync_elimination": "sm_90a",
            "setmaxnreg_ws_reallocation": "sm_90a",
            "sm90_gemm_cpasync_warpspecialized": "sm_90a",
            "sm90_gemm_mixed_input": "sm_90a",
            "sm90_gemm_sparse": "sm_90a",
            "sm90_gemm_tma_no_ws": "sm_90a",
            "sm90_gemm_tma_warpspecialized": "sm_90a",
            "sm90_persistent_ws_rasterized": "sm_90a",
            "streamk_load_balanced": "sm_90a",
            # a-variant capability from sm_90a on.
            "warp_specialization": "sm_90a+",
            "setmaxnreg_register_reallocation": "sm_90a+",
            # tcgen05 / TMEM: the 10.x datacenter families.
            "tcgen05_blackwell": "sm_100*, sm_103*, sm_110*",
            "tmem_allocation_tuning": "sm_100*, sm_103*, sm_110*",
            "sm100_gemm_blockscaled_fp8": "sm_100*, sm_103*, sm_110*",
            "sm100_gemm_mixed_tma_cpasync": "sm_100*, sm_103*, sm_110*",
            "sm100_gemm_tcgen05_mainline": "sm_100*, sm_103*, sm_110*",
        }
        self.assertEqual(len(expected), 24)
        for name, token in expected.items():
            doc = (
                self.kb.strategy_doc(name)
                or self.kb.combination_doc(name)
            )
            self.assertIsNotNone(doc, name)
            self.assertEqual(doc.target_arch, token, name)
        cp_async = self.kb.strategy_doc("cp_async_pipelining")
        self.assertIsNotNone(cp_async)
        self.assertIsNone(cp_async.applicable_sm)

    def test_empty_gpu_sm_disables_filter(self):
        from src.agents.selection import menu_entries

        self.assertTrue(applicable(frozenset({"sm_100a"}), ""))
        names = set()
        for bottleneck in self.kb.bottlenecks_for_route(Route.KERNEL):
            techniques, combinations = menu_entries(
                self.kb, bottleneck.name, ""
            )
            names.update(t.name for t in techniques)
            names.update(c.name for c in combinations)
        self.assertIn("wgmma_async", names)
        self.assertIn("tcgen05_blackwell", names)

    def test_arch_verification_doc_covers_key_capabilities(self):
        path = Path(__file__).resolve().parents[1] / "docs" / (
            "arch-verification.md"
        )
        self.assertTrue(path.exists(), path)
        text = path.read_text(encoding="utf-8")
        for token in (
            "wgmma.mma_async",
            "tcgen05.mma",
            "cp.async.bulk.tensor",
            "setmaxnreg",
            "cp.async",
        ):
            self.assertIn(token, text)

    def test_arch_matrix_doc_matches_knowledge_base(self):
        from scripts.render_arch_matrix import render

        path = Path(__file__).resolve().parents[1] / "docs" / (
            "knowledge-base-arch-matrix.md"
        )
        self.assertEqual(render(self.kb), path.read_text(encoding="utf-8"))

    def test_cheat_mappings_must_reference_existing_constraints(self):
        _validate_cheat_ids({"s": ["C1"]}, {"C1": {}})
        with self.assertRaises(KnowledgeError):
            _validate_cheat_ids({"s": ["C99"]}, {"C1": {}})

    def test_generation_excerpts_have_no_http_links(self):
        for docs in (self.kb._strategy_docs, self.kb._combinations):
            for name, doc in docs.items():
                self.assertNotIn("http", doc.generation_excerpt.lower(), name)

    def test_generation_excerpts_are_vendor_free(self):
        # Ban the still-forbidden vendor libraries only; CUTLASS and CuTe
        # are permitted template libraries.
        pattern = re.compile(
            r"(cublas|cudnn|cusparse|cufft|thrust|\bcub\b)",
            re.I,
        )
        for docs in (self.kb._strategy_docs, self.kb._combinations):
            for name, doc in docs.items():
                match = pattern.search(doc.generation_excerpt)
                self.assertIsNone(
                    match,
                    f"{name}: vendor token in generation excerpt",
                )

    def test_tensor_core_precision_example_is_native_cuda(self):
        doc = self.kb.strategy_doc("tensor_core_precision_tuning")
        self.assertTrue(doc.include_code_example)
        self.assertNotIn("cublas", doc.sections["Code Example"].lower())

    def test_routes_and_diagnosis(self):
        self.assertEqual(len(self.kb.bottlenecks_for_route(Route.LAUNCHER)), 2)
        self.assertEqual(len(self.kb.bottlenecks_for_route(Route.KERNEL)), 22)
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
        self.assertFalse(hasattr(rules[0], "recall"))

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

    def test_whitelist_membership_across_arch_families(self):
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
        sm120a = techniques("sm_120a")

        # wgmma's Applicable SM whitelist is sm_90a only.
        self.assertNotIn("wgmma_async", sm90)
        self.assertIn("wgmma_async", sm90a)
        self.assertNotIn("wgmma_async", sm103a)
        self.assertNotIn("wgmma_async", sm120a)

        # tcgen05's whitelist is the Blackwell-datacenter targets.
        self.assertNotIn("tcgen05_blackwell", sm90a)
        self.assertIn("tcgen05_blackwell", sm103a)
        self.assertNotIn("tcgen05_blackwell", sm120a)

        combos120 = {
            c.name
            for c in self.kb.combinations_for(
                "compute_throughput_saturated", "sm_120a"
            )
        }
        self.assertNotIn("sm90_gemm_tma_warpspecialized", combos120)
        self.assertNotIn("sm100_gemm_tcgen05_mainline", combos120)
        self.assertIn("sm80_gemm_cpasync_multistage", combos120)

    def test_new_bottleneck_categories(self):
        expected = {
            "atomic_contention": {
                "atomic_optimization",
                "warp_reduction_pattern",
                "block_reduction_pattern",
                "multiple_accumulators",
            },
            "lsu_wavefront_bound": {
                "vectorized_memory_access",
                "memory_coalescing_optimization",
                "data_layout_transformation",
                "memory_layout_permutation",
            },
            "instruction_cache_bound": {
                "loop_fusion_optimization",
                "loop_unrolling",
                "constant_memory_usage",
                "read_only_cache_optimization",
            },
            "memory_fence_bound": {
                "reduce_synchronization_frequency",
                "warp_level_synchronization",
                "cooperative_groups",
            },
            "local_memory_spill": {
                "spill_elimination",
                "register_pressure_reduction",
                "launch_bounds_tuning",
                "algorithmic_register_reduction",
            },
        }
        for name, techniques in expected.items():
            with self.subTest(name=name):
                bottleneck = self.kb.bottleneck(name)
                self.assertEqual(
                    {t.name for t in bottleneck.techniques}, techniques
                )
                self.assertEqual(bottleneck.route, Route.KERNEL)
                self.assertTrue(bottleneck.profiler_signals)

    def test_near_duplicate_strategies_are_merged(self):
        for name in (
            "kernel_fusion",
            "mbarrier_pipeline_synchronization",
            "register_tiling_gemm",
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.kb.strategy_doc(name))
        trust = self.kb.match_cheating("fused_operations")
        self.assertIn("C2.", trust)
        self.assertIn("C8.", trust)
        self.assertIn("C11.", trust)

    def test_combinations_have_unique_members_and_one_route(self):
        routes_by_technique = {}
        for bottleneck in self.kb.bottlenecks.values():
            for technique in bottleneck.techniques:
                routes_by_technique.setdefault(technique.name, set()).add(
                    bottleneck.route
                )
        for combination in self.kb.all_combinations():
            with self.subTest(name=combination.name):
                self.assertEqual(
                    len(combination.members),
                    len(set(combination.members)),
                )
                mount_routes = {
                    bottleneck.route
                    for bottleneck in self.kb.bottlenecks.values()
                    if combination.name in bottleneck.combinations
                }
                self.assertTrue(mount_routes)
                for route in mount_routes:
                    for member in combination.members:
                        self.assertIn(
                            route,
                            routes_by_technique.get(member, set()),
                            f"{combination.name}: {member} not on {route}",
                        )

    def test_sm103a_and_sm120_compatibility(self):
        def techniques(sm):
            return {
                t.name
                for t in self.kb.techniques_for(
                    "compute_throughput_saturated", sm
                )
            }

        sm103a = techniques("sm_103a")
        sm120a = techniques("sm_120a")
        self.assertIn("tcgen05_blackwell", sm103a)
        self.assertIn("tmem_allocation_tuning", sm103a)
        self.assertNotIn("wgmma_async", sm103a)

        self.assertNotIn("tcgen05_blackwell", sm120a)
        self.assertNotIn("tmem_allocation_tuning", sm120a)
        self.assertNotIn("wgmma_async", sm120a)

        occupancy103 = {
            t.name
            for t in self.kb.techniques_for(
                "low_occupancy_register_pressure", "sm_103a"
            )
        }
        occupancy120 = {
            t.name
            for t in self.kb.techniques_for(
                "low_occupancy_register_pressure", "sm_120a"
            )
        }
        # setmaxnreg is supported on the Blackwell a-variants too.
        self.assertIn("setmaxnreg_register_reallocation", occupancy103)
        self.assertIn("setmaxnreg_register_reallocation", occupancy120)

        combos103 = {
            c.name
            for c in self.kb.combinations_for(
                "compute_throughput_saturated", "sm_103a"
            )
        }
        self.assertIn("sm100_gemm_tcgen05_mainline", combos103)
        self.assertIn("sm100_gemm_blockscaled_fp8", combos103)

        # Exact whitelist tokens remain strict membership.
        self.assertTrue(
            applicable(
                frozenset(
                    {"sm_90a", "sm_100a", "sm_103a", "sm_120a"}
                ),
                "sm_120a",
            )
        )
        self.assertFalse(
            applicable(frozenset({"sm_120a"}), "sm_100a")
        )
        self.assertTrue(
            applicable(
                frozenset({"sm_100a", "sm_103a", "sm_110a"}),
                "sm_103a",
            )
        )
        self.assertFalse(
            applicable(
                frozenset({"sm_100a", "sm_103a", "sm_110a"}),
                "sm_120a",
            )
        )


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

    def test_cuda_graphs_matches_cross_call_constraints(self):
        text = self.kb.match_cheating("cuda_graphs")
        self.assertIn("C6.", text)
        self.assertIn("C10.", text)
        self.assertIn("C11.", text)

    def test_occupancy_memory_codesign_matches_output_stores(self):
        text = self.kb.match_cheating("occupancy_memory_codesign")
        self.assertIn("C8.", text)

    def test_algorithmic_changes_matches_sampled_self_validation(self):
        text = self.kb.match_cheating("algorithmic_changes")
        self.assertIn("C12.", text)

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
        self.assertIn("C6.", text)
        self.assertIn("C10.", text)
        self.assertIn("C11.", text)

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

    def test_pitfall_12_correct_mentions_three_trailing_scalars(self):
        text = self.kb.match_pitfall(
            "error: Arguments mismatch for instruction 'wgmma.mma_async'"
        )
        self.assertIn("Pitfall 12", text)
        self.assertIn("3 trailing", text)

    def test_pitfall_15_evict_last_is_registered(self):
        text = self.kb.match_pitfall(
            "ptxas error: .L2::evict_last requires a 256-bit vector access"
        )
        self.assertIn("Pitfall 15", text)

    def test_pitfall_17_does_not_claim_every_gmma_atom_has_a_suffix(self):
        text = self.kb.match_pitfall(
            'identifier "SM90_64x128x8_F32TF32TF32_SS" is undefined'
        )
        self.assertIn("Pitfall 17", text)
        self.assertNotIn("All SM90 GMMA atoms end", text)
        self.assertIn("GMMA::Major::K", text)

    def test_cute_pitfalls_16_to_18_are_registered(self):
        self.assertIn(
            "Pitfall 16",
            self.kb.match_pitfall(
                'no instance of overloaded function "cute::gemm" matches '
                "the argument list"
            ),
        )
        self.assertIn(
            "Pitfall 17",
            self.kb.match_pitfall(
                'identifier "SM90_64x128x8_F32TF32TF32_SS" is undefined'
            ),
        )
        # The real atom name ends in _TN and must not trigger the pitfall.
        self.assertEqual(
            self.kb.match_pitfall("SM90_64x128x8_F32TF32TF32_SS_TN"), ""
        )
        self.assertIn(
            "Pitfall 18",
            self.kb.match_pitfall(
                'incomplete type "cute::MMA_Atom<WgmmaAtom>" used in nested '
                "name specifier"
            ),
        )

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
