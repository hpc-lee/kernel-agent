import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_api, cute_index


class RuntimeCardTests(unittest.TestCase):
    """Card rendering against a fake CUTLASS install under tmpdir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.include = self.root / "cutlass-include"
        for directory in (
            "cute/arch",
            "cute/atom",
            "cute/algorithm",
            "cutlass",
        ):
            (self.include / directory).mkdir(parents=True)
        (self.include / "cutlass" / "version.h").write_text(
            "#define CUTLASS_MAJOR 4\n#define CUTLASS_MINOR 9\n",
            encoding="utf-8",
        )
        self.write_headers()
        self.cache = self.root / "cache"
        self.env = patch.dict(
            os.environ, {"CUTLASS_INCLUDE": str(self.include)}
        )
        self.env.start()
        self.cache_patch = patch.object(
            cute_index, "CACHE_DIR", self.cache
        )
        self.cache_patch.start()
        self.system_patch = patch.object(
            cute_index, "SYSTEM_INCLUDE", self.root / "missing-system"
        )
        self.system_patch.start()
        cute_index._index.cache_clear()
        cute_index._discover.cache_clear()

    def tearDown(self):
        cute_index._index.cache_clear()
        cute_index._discover.cache_clear()
        self.system_patch.stop()
        self.cache_patch.stop()
        self.env.stop()
        self.tmp.cleanup()

    def write_headers(self):
        (self.include / "cute/arch/mma_sm80.hpp").write_text(
            "struct SM80_16x8x8_F32TF32TF32F32_TN\n{\n};\n"
            "template <class T = float>\n"
            "struct SM80_DEFAULT_ATOM\n{\n};\n"
            "struct SM80_SAFE_ATOM\n{\n};\n",
            encoding="utf-8",
        )
        (self.include / "cute/arch/mma_sm90.hpp").write_text(
            "template <GMMA::ScaleIn scaleA = GMMA::ScaleIn::One, "
            "GMMA::ScaleIn scaleB = GMMA::ScaleIn::One>\n"
            "struct SM90_64x128x8_F32TF32TF32_SS_TN\n{\n};\n"
            "template <GMMA::Major tnspA, GMMA::Major tnspB, "
            "GMMA::ScaleIn scaleA = GMMA::ScaleIn::One, "
            "GMMA::ScaleIn scaleB = GMMA::ScaleIn::One>\n"
            "struct SM90_64x128x16_F32F16F16_SS\n{\n};\n"
            "template <GMMA::Major tnspA, GMMA::Major tnspB, "
            "GMMA::ScaleIn scaleA = GMMA::ScaleIn::One, "
            "GMMA::ScaleIn scaleB = GMMA::ScaleIn::One>\n"
            "struct SM90_64x128x16_F32BF16BF16_SS\n{\n};\n",
            encoding="utf-8",
        )
        (self.include / "cute/arch/mma_sm100_umma.hpp").write_text(
            "struct SM100_MMA_TF32_SS\n{\n};\n",
            encoding="utf-8",
        )
        (self.include / "cute/arch/mma_sm120.hpp").write_text(
            "struct SM120_16x8x32_TN\n{\n};\n",
            encoding="utf-8",
        )
        (self.include / "cute/arch/copy_sm80.hpp").write_text(
            "template <class TS, class TD = TS>\n"
            "struct SM80_CP_ASYNC_CACHEALWAYS\n{\n};\n"
            "template <class TS, class TD = TS>\n"
            "struct SM80_CP_ASYNC_CACHEGLOBAL\n{\n};\n",
            encoding="utf-8",
        )
        (self.include / "cute/atom/mma_atom.hpp").write_text(
            "make_tiled_mma(MMA_Atom<MMA_Op> const& mma_atom,\n"
            "               MMAThrLayout const& thr_layout)\n"
            "{\n}\n"
            "\n"
            "  partition_A(ATensor&& atensor) const;\n"
            "  get_slice(ThrIdx const& tid) const;\n"
            "  make_fragment_A(ATensor&& atensor) const;\n"
            "  make_fragment_B(BTensor&& btensor) const;\n"
            "  make_fragment_C(CTensor&& ctensor) const;\n"
            "  partition_fragment_A(ATensor&& atensor) const;\n"
            "  partition_fragment_B(BTensor&& btensor) const;\n"
            "partition_fragment_C(TiledMMA<Args...> const& mma, "
            "Shape_MN const& shapeMN);\n",
            encoding="utf-8",
        )
        (self.include / "cute/swizzle_layout.hpp").write_text(
            "auto foo() {\n"
            "  return cute::make_tuple(swizzle_layout,\n"
            "                          swizzle(offset));\n"
            "}\n",
            encoding="utf-8",
        )
        (self.include / "cute/algorithm/gemm.hpp").write_text(
            "gemm(int a, int b);\n"
            "gemm(int a, int b, int c);\n"
            "gemm(int a, int b, int c, int d);\n",
            encoding="utf-8",
        )
        (self.include / "cute/tensor.hpp").write_text(
            "make_tensor(Tensor<Layout<Shape<_1,_2,_3,_4,_5,_6>, "
            "Stride<_1,_2,_3,_4,_5,_6>> const& tensor, "
            "Tensor<Layout<Shape<_7,_8,_9,_10,_11,_12>, "
            "Stride<_7,_8,_9,_10,_11,_12>> const& other)\n"
            "{\n}\n",
            encoding="utf-8",
        )

    def test_extracts_name_signature_header_arch_and_family(self):
        entries = {
            entry["name"]: entry
            for entry in cute_index.build_index(cute_api.ALLOWLIST)
        }
        sm80 = entries["SM80_16x8x8_F32TF32TF32F32_TN"]
        self.assertEqual(sm80["arch"], "sm80")
        self.assertEqual(sm80["family"], "mma_atom")
        self.assertEqual(sm80["header"], "cute/arch/mma_sm80.hpp")
        self.assertEqual(
            entries["SM80_CP_ASYNC_CACHEALWAYS"]["family"], "copy_atom"
        )
        self.assertEqual(entries["make_tiled_mma"]["family"], "core")
        self.assertEqual(
            entries["make_tiled_mma"]["signature"],
            "make_tiled_mma(MMA_Atom<MMA_Op> const& mma_atom,",
        )
        self.assertEqual(entries["gemm"]["family"], "algorithm")
        self.assertEqual(entries["partition_A"]["family"], "core")

    def test_a_local_variable_call_is_not_a_declaration(self):
        self.assertEqual(cute_index.build_index(("swizzle",)), [])

    def test_unusable_fragment_forms_are_not_in_the_card(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        for name in (
            "make_fragment_A",
            "make_fragment_B",
            "make_fragment_C",
            "partition_fragment_A",
            "partition_fragment_B",
        ):
            self.assertNotIn(name, card)
        self.assertIn("partition_fragment_C", card)

    def test_doc_coverage_validation_rejects_an_unknown_mapping_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "strategies").mkdir()
            (root / "strategies" / "wgmma_async.md").write_text(
                "# wgmma_async\n", encoding="utf-8"
            )
            with patch.dict(
                cute_api.TECHNIQUE_FAMILIES,
                {"ghost_technique": ("core",)},
                clear=True,
            ):
                with self.assertRaises(RuntimeError) as caught:
                    cute_api.validate_doc_coverage(root)
        self.assertIn("ghost_technique", str(caught.exception))

    def test_member_helpers_render_as_member_calls(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertNotIn("- partition_A:", card)
        self.assertIn("thr_mma.partition_A(tensorA)", card)
        self.assertIn("[member of ThrMMA]", card)
        self.assertIn("thr_copy.get_slice(tid)", card)
        self.assertIn("[member of TiledCopy]", card)

    def test_every_mapping_document_technique_renders_a_card(self):
        names = (
            "cp_async_pipelining",
            "tma_swizzle_bank_conflicts",
            "wgmma_async",
            "warp_specialization",
            "tma_async_copy",
            "thread_block_cluster",
            "mma_sync_instructions",
            "cluster_geometry_tuning",
            "async_pipeline_sync_reduction",
            "tcgen05_blackwell",
            "sm90_gemm_tma_warpspecialized",
            "sm90_gemm_cpasync_warpspecialized",
            "sm100_gemm_tcgen05_mainline",
            "tma_multicast_swizzle",
            "cluster_coordination",
        )
        for name in names:
            self.assertIn(name, cute_api.TECHNIQUE_FAMILIES)
            self.assertTrue(cute_api.card_for("sm_86", [name]), name)

    def test_knowledge_base_mapping_documents_are_covered(self):
        root = Path(__file__).resolve().parents[1] / "knowledge_base"
        cute_api.validate_doc_coverage(root)

    def test_doc_coverage_validation_names_a_missing_technique(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "strategies").mkdir()
            (root / "strategies" / "mystery_technique.md").write_text(
                "# mystery\n\n## Implementation Notes\n\n"
                "### CuTe mapping\n- Atom: ...\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as caught:
                cute_api.validate_doc_coverage(root)
            self.assertIn("mystery_technique", str(caught.exception))

    def test_cutoff_drops_layout_algebra_before_skeletons(self):
        (self.include / "cute/layout.hpp").write_text(
            "\n".join(
                f"layout_algebra{i}(int value);" for i in range(60)
            ) + "\n",
            encoding="utf-8",
        )
        names = cute_api.ALLOWLIST + tuple(
            f"layout_algebra{i}" for i in range(60)
        )
        with patch.object(cute_api, "ALLOWLIST", names):
            card = cute_api.card_for(
                "sm_86", ["shared_memory_tiled_swizzle"]
            )
        self.assertLessEqual(len(card.splitlines()), 45)
        self.assertIn("make_tiled_mma", card)
        self.assertIn("thr_mma.partition_A", card)
        self.assertIn("gemm", card)
        self.assertNotIn("layout_algebra59", card)

    def test_arch_filter_hides_incompatible_atoms(self):
        card86 = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertIn("SM80_16x8x8_F32TF32TF32F32_TN", card86)
        self.assertNotIn("SM90_", card86)
        self.assertNotIn("SM100_", card86)
        self.assertNotIn("SM120_", card86)

        card90 = cute_api.card_for("sm_90a", ["wgmma_async"])
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN", card90)
        self.assertNotIn("SM80_16x8x8", card90)

        card100 = cute_api.card_for("sm_100a", ["wgmma_async"])
        self.assertIn("SM100_MMA_TF32_SS", card100)
        self.assertNotIn("SM120_", card100)

        card120 = cute_api.card_for("sm_120", ["wgmma_async"])
        self.assertIn("SM120_16x8x32_TN", card120)
        self.assertNotIn("SM100_", card120)

    def test_family_filter_selects_copy_atoms_for_cp_async(self):
        card = cute_api.card_for("sm_86", ["cp_async_pipelining"])
        self.assertIn("SM80_CP_ASYNC_CACHEALWAYS", card)
        self.assertNotIn("SM80_16x8x8", card)
        self.assertIn("make_tiled_mma", card)
        self.assertIn("gemm", card)

    def test_card_starts_with_the_target_header(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertTrue(
            card.startswith(
                "Target SM: sm_86. Only declarations valid for this target "
                "are listed."
            )
        )
        self.assertIn("not the whole library", card)
        self.assertIn(
            "These are the exact declarations available in the installed "
            "CUTLASS/CuTe",
            card,
        )

    def test_sm90_without_the_a_suffix_gets_atoms_and_a_note(self):
        card = cute_api.card_for("sm_90", ["wgmma_async"])
        self.assertNotIn("No CuTe atom is available", card)
        self.assertIn(
            "sm_90 without the 'a' suffix cannot use the wgmma atoms; "
            "they require sm_90a.",
            card,
        )
        self.assertIn(
            "TMA and thread-block cluster are available from sm_90 on.",
            card,
        )
        self.assertNotIn("wgmma/TMA atoms", card)
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN", card)

    def test_sm90_ss_atoms_render_explicit_major_arguments(self):
        card = cute_api.card_for("sm_90a", ["wgmma_async"])
        f16 = next(
            line
            for line in card.splitlines()
            if "SM90_64x128x16_F32F16F16_SS" in line
            and line.startswith("- ")
        )
        self.assertIn(
            "SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>",
            f16,
        )
        bf16 = next(
            line
            for line in card.splitlines()
            if "SM90_64x128x16_F32BF16BF16_SS" in line
            and line.startswith("- ")
        )
        self.assertIn(
            "SM90_64x128x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>",
            bf16,
        )

    def test_atoms_render_between_partitions_and_algorithms(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        partition = card.index("thr_mma.partition_A")
        atom = card.index("- SM80_16x8x8_F32TF32TF32F32_TN")
        algorithm = card.index("- gemm:")
        self.assertLess(partition, atom)
        self.assertLess(atom, algorithm)

    def test_cutoff_keeps_atoms_before_layout_algebra(self):
        (self.include / "cute/layout2.hpp").write_text(
            "\n".join(
                f"layout_pad{i}(int value);" for i in range(60)
            ) + "\n",
            encoding="utf-8",
        )
        names = cute_api.ALLOWLIST + tuple(
            f"layout_pad{i}" for i in range(60)
        )
        with patch.object(cute_api, "ALLOWLIST", names):
            card = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertLessEqual(len(card.splitlines()), 45)
        self.assertIn("SM80_16x8x8_F32TF32TF32F32_TN", card)
        self.assertNotIn("layout_pad59", card)

    def test_atom_lines_carry_a_note_and_header(self):
        card = cute_api.card_for("sm_86", ["cp_async_pipelining"])
        line = next(
            line
            for line in card.splitlines()
            if line.startswith(
                "- SM80_CP_ASYNC_CACHEALWAYS<uint128_t>:"
            )
        )
        self.assertIn("cp.async gmem->smem", line)
        self.assertIn("[cute/arch/copy_sm80.hpp]", line)

    def test_template_atoms_render_constructible_forms(self):
        names = (
            "SM80_DEFAULT_ATOM",
            "SM80_CP_ASYNC_CACHEALWAYS",
            "SM80_SAFE_ATOM",
        )
        with patch.object(cute_api, "ALLOWLIST", names):
            card = cute_api.card_for("sm_86", ["warp_specialization"])
        self.assertIn("- SM80_DEFAULT_ATOM<>:", card)
        self.assertIn("- SM80_CP_ASYNC_CACHEALWAYS<uint128_t>:", card)
        self.assertIn("- SM80_SAFE_ATOM:", card)
        self.assertNotIn("SM80_SAFE_ATOM<", card)

    def test_function_overloads_render_longest_first(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        four = card.index("gemm(int a, int b, int c, int d)")
        three = card.index("gemm(int a, int b, int c)")
        two = card.index("gemm(int a, int b)")
        self.assertLess(four, three)
        self.assertLess(three, two)

    def test_multiline_signatures_are_marked_as_continued(self):
        (self.include / "cute/algorithm/foo.hpp").write_text(
            "foo(int a,\n    int b);\n", encoding="utf-8"
        )
        with patch.object(
            cute_api, "ALLOWLIST", cute_api.ALLOWLIST + ("foo",)
        ):
            card = cute_api.card_for(
                "sm_86", ["shared_memory_tiled_swizzle"]
            )
        line = next(
            line for line in card.splitlines() if line.startswith("- foo:")
        )
        self.assertEqual(line, "- foo: foo(int a ...")
        for line in card.splitlines():
            if line.startswith("- "):
                self.assertFalse(
                    line.rstrip().endswith((",", "(")), line
                )

    def test_long_signatures_are_clipped_at_a_template_boundary(self):
        card = cute_api.card_for(
            "sm_86", ["shared_memory_tiled_swizzle"]
        )
        line = next(
            line
            for line in card.splitlines()
            if line.startswith("- make_tensor:")
        )
        self.assertTrue(line.endswith(" ..."))
        body = line[:-4].rstrip()
        self.assertFalse(body.endswith("<"))
        self.assertTrue(body.endswith(")") or body.endswith(">"))

    def test_card_is_capped_at_45_lines(self):
        names = tuple(f"clear{i}" for i in range(60))
        (self.include / "cute/algorithm/many.hpp").write_text(
            "\n".join(f"clear{i}(int value);" for i in range(60)) + "\n",
            encoding="utf-8",
        )
        with patch.object(cute_api, "ALLOWLIST", names):
            card = cute_api.card_for(
                "sm_86", ["shared_memory_tiled_swizzle"]
            )
        self.assertEqual(len(card.splitlines()), 45)

    def test_empty_include_dir_returns_empty(self):
        empty = self.root / "empty-include"
        (empty / "cute").mkdir(parents=True)
        with patch.dict(
            os.environ, {"CUTLASS_INCLUDE": str(empty)}
        ):
            self.assertEqual(
                cute_api.card_for("sm_86", ["wgmma_async"]), ""
            )

    def test_missing_include_raises_cute_index_error(self):
        missing = self.root / "no-such-include"
        with patch.dict(
            os.environ, {"CUTLASS_INCLUDE": str(missing)}
        ), patch.object(
            cute_index, "SYSTEM_INCLUDE", self.root / "missing-system"
        ):
            cute_index._discover.cache_clear()
            with self.assertRaises(cute_index.CuteIndexError) as caught:
                cute_api.card_for("sm_86", ["wgmma_async"])
        message = str(caught.exception)
        self.assertIn("CUTLASS_INCLUDE", message)
        self.assertIn(
            "export CUTLASS_INCLUDE=<cutlass source root>/include", message
        )

    def test_unrelated_technique_never_builds_the_index(self):
        with patch.object(cute_index, "build_index") as build:
            self.assertEqual(
                cute_api.card_for("sm_86", ["algorithmic_changes"]), ""
            )
        build.assert_not_called()

    def test_index_is_cached_in_process_and_on_disk(self):
        calls = []
        original = cute_index._scan_headers

        def counting(include, allowlist):
            calls.append(include)
            return original(include, allowlist)

        with patch.object(
            cute_index, "_scan_headers", side_effect=counting
        ):
            first = cute_api.card_for("sm_86", ["wgmma_async"])
            second = cute_api.card_for("sm_86", ["wgmma_async"])
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)
            cute_index._index.cache_clear()
            cute_api.card_for("sm_86", ["wgmma_async"])
            # The disk cache served the second process-level attempt.
            self.assertEqual(len(calls), 1)

    def test_no_atom_hint_when_the_host_has_none_for_the_target(self):
        old = self.root / "old-include"
        (old / "cute/arch").mkdir(parents=True)
        (old / "cute/atom").mkdir(parents=True)
        (old / "cute/arch/mma_sm80.hpp").write_text(
            "struct SM80_16x8x8_F32TF32TF32F32_TN\n{\n};\n",
            encoding="utf-8",
        )
        (old / "cute/atom/mma_atom.hpp").write_text(
            "make_tiled_mma(Atom atom)\n{\n}\n",
            encoding="utf-8",
        )
        (old / "cutlass").mkdir()
        (old / "cutlass/version.h").write_text(
            "#define CUTLASS_MAJOR 3\n#define CUTLASS_MINOR 5\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"CUTLASS_INCLUDE": str(old)}):
            card = cute_api.card_for("sm_100a", ["wgmma_async"])
        self.assertNotIn("SM100_", card)
        self.assertIn(
            "No CuTe atom family named exactly sm_100 was found; "
            "the installed CUTLASS only declares the sm80 family.",
            card,
        )
        self.assertIn("make_tiled_mma", card)


class RuntimeFamilyDerivationTests(unittest.TestCase):
    """The family comes from the index, never from a checked-in SM table."""

    ATOMS = {
        "sm80": "SM80_TEST_ATOM",
        "sm90": "SM90_TEST_ATOM",
        "sm100": "SM100_TEST_ATOM",
        "sm120": "SM120_TEST_ATOM",
        "sm130": "SM130_TEST_ATOM",
    }

    def build(self, *archs):
        return [
            {
                "name": self.ATOMS[arch],
                "arch": arch,
                "family": "mma_atom",
                "signature": f"struct {self.ATOMS[arch]}",
                "is_template": False,
            }
            for arch in archs
        ]

    @staticmethod
    def atom_lines(card):
        return [
            line for line in card.splitlines()
            if line.startswith("- SM")
        ]

    def test_arch_number(self):
        self.assertEqual(cute_api._arch_number("sm_86"), 86)
        self.assertEqual(cute_api._arch_number("sm_90a"), 90)
        self.assertEqual(cute_api._arch_number("sm_103a"), 103)
        self.assertIsNone(cute_api._arch_number("ampere"))
        self.assertIsNone(cute_api._arch_number(""))

    def test_compatible_arches_follows_the_installed_families(self):
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build("sm80", "sm90"),
        ):
            self.assertEqual(
                cute_api.compatible_arches("sm_86"),
                frozenset({"generic", "sm80"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_90a"),
                frozenset({"generic", "sm90"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_103a"),
                frozenset({"generic"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_77"),
                frozenset({"generic"}),
            )
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build("sm80", "sm90", "sm100", "sm120"),
        ):
            self.assertEqual(
                cute_api.compatible_arches("sm_103a"),
                frozenset({"generic", "sm100"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_110a"),
                frozenset({"generic"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_121a"),
                frozenset({"generic", "sm120"}),
            )
            self.assertEqual(
                cute_api.compatible_arches("sm_130a"),
                frozenset({"generic"}),
            )

    def test_old_host_has_no_same_generation_family(self):
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build("sm80", "sm90"),
        ):
            card90 = cute_api.card_for("sm_90a", ["wgmma_async"])
            card103 = cute_api.card_for("sm_103a", ["wgmma_async"])
        self.assertIn("SM90_TEST_ATOM", card90)
        self.assertNotIn("No CuTe atom family named", card90)
        self.assertEqual(self.atom_lines(card103), [])
        self.assertNotIn("SM90_TEST_ATOM", card103)
        self.assertIn(
            "No CuTe atom family named exactly sm_103 was found; "
            "the installed CUTLASS only declares the sm80, sm90 families.",
            card103,
        )

    def test_same_generation_family_is_used(self):
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build(
                "sm80", "sm90", "sm100", "sm120"
            ),
        ):
            card103 = cute_api.card_for("sm_103a", ["wgmma_async"])
            card110 = cute_api.card_for("sm_110a", ["wgmma_async"])
            card121 = cute_api.card_for("sm_121a", ["wgmma_async"])
            card130 = cute_api.card_for("sm_130a", ["wgmma_async"])
        self.assertEqual(len(self.atom_lines(card103)), 1)
        self.assertIn("SM100_TEST_ATOM", card103)
        self.assertNotIn("No CuTe atom family named", card103)
        self.assertEqual(self.atom_lines(card110), [])
        self.assertIn("SM120_TEST_ATOM", card121)
        self.assertNotIn("No CuTe atom family named", card121)
        self.assertEqual(self.atom_lines(card130), [])
        self.assertNotIn("SM120_TEST_ATOM", card130)
        self.assertIn(
            "No CuTe atom family named exactly sm_130 was found; "
            "the installed CUTLASS only declares the "
            "sm80, sm90, sm100, sm120 families.",
            card130,
        )

    def test_a_future_installed_family_is_used_directly(self):
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build(
                "sm80", "sm90", "sm100", "sm120", "sm130"
            ),
        ):
            card = cute_api.card_for("sm_130a", ["wgmma_async"])
        self.assertIn("SM130_TEST_ATOM", card)
        self.assertNotIn("No CuTe atom family named", card)

    def test_atom_entries_use_the_same_generation_family(self):
        with patch.object(
            cute_index,
            "build_index",
            return_value=self.build(
                "sm80", "sm90", "sm100", "sm120"
            ),
        ):
            names103 = {
                entry["name"] for entry in cute_api.atom_entries("sm_103a")
            }
            names110 = {
                entry["name"] for entry in cute_api.atom_entries("sm_110a")
            }
        self.assertEqual(names103, {"SM100_TEST_ATOM"})
        self.assertEqual(names110, set())


class DeclarationTests(unittest.TestCase):
    ENTRIES = [
        {
            "name": "gemm",
            "arch": "generic",
            "family": "algorithm",
            "signature": "gemm(int a, int b);",
            "header": "cute/algorithm/gemm.hpp",
            "line": 12,
            "is_template": False,
        },
        {
            "name": "make_tensor",
            "arch": "generic",
            "family": "core",
            "signature": "make_tensor(Iterator const& ptr);",
            "header": "cute/tensor.hpp",
            "line": 34,
            "is_template": False,
        },
    ]

    def test_exact_symbol_is_rendered_with_header_and_line(self):
        with patch.object(
            cute_index, "build_index", return_value=self.ENTRIES
        ):
            text = cute_api.declarations_for(["gemm"], "sm_86")
        self.assertIn("- gemm: gemm(int a, int b);", text)
        self.assertIn("[cute/algorithm/gemm.hpp:12]", text)

    def test_unknown_symbol_gets_a_close_match(self):
        with patch.object(
            cute_index, "build_index", return_value=self.ENTRIES
        ):
            text = cute_api.declarations_for(["gem"], "sm_86")
        self.assertIn("closest gemm", text)
        self.assertIn("[cute/algorithm/gemm.hpp:12]", text)

    def test_unknown_symbol_without_a_close_match(self):
        with patch.object(
            cute_index, "build_index", return_value=self.ENTRIES
        ):
            text = cute_api.declarations_for(["zzzzzz"], "sm_86")
        self.assertIn("not found in the installed CUTLASS", text)

    def test_output_is_capped_at_the_requested_lines(self):
        symbols = [f"unknown_{i}" for i in range(60)]
        with patch.object(
            cute_index, "build_index", return_value=self.ENTRIES
        ):
            text = cute_api.declarations_for(
                symbols, "sm_86", limit=40
            )
        self.assertLessEqual(len(text.splitlines()), 40)

    def test_empty_symbols_render_nothing(self):
        self.assertEqual(cute_api.declarations_for([], "sm_86"), "")
