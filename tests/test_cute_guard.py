import unittest
from unittest.mock import patch

from src.agents import cute_api, cute_guard

_ENTRIES = [
    {
        "name": "SM80_SAFE_ATOM",
        "family": "mma_atom",
        "arch": "sm80",
        "is_template": False,
        "template_params": "",
        "header": "cute/arch/mma_sm80.hpp",
    },
    {
        "name": "SM80_CP_ASYNC_CACHEALWAYS",
        "family": "copy_atom",
        "arch": "sm80",
        "is_template": True,
        "template_params": "template <class TS, class TD = TS>",
        "header": "cute/arch/copy_sm80.hpp",
    },
    {
        "name": "SM90_64x128x8_F32TF32TF32_SS_TN",
        "family": "mma_atom",
        "arch": "sm90",
        "is_template": True,
        "template_params": (
            "template <GMMA::ScaleIn scaleA = GMMA::ScaleIn::One, "
            "GMMA::ScaleIn scaleB = GMMA::ScaleIn::One>"
        ),
        "header": "cute/arch/mma_sm90_gmma.hpp",
    },
    {
        "name": "SM90_TMA_LOAD",
        "family": "copy_atom",
        "arch": "sm90",
        "is_template": False,
        "template_params": "",
        "header": "cute/arch/copy_sm90_tma.hpp",
    },
    {
        "name": "SM100_MMA_TF32_SS",
        "family": "mma_atom",
        "arch": "sm100",
        "is_template": True,
        "template_params": (
            "template <class a_type, class b_type, class c_type, int M, "
            "int N, UMMA::Major a_major, UMMA::Major b_major>"
        ),
        "header": "cute/arch/mma_sm100_umma.hpp",
    },
]

_COMPATIBLE = {
    "sm_80": {"generic", "sm80"},
    "sm_86": {"generic", "sm80"},
    "sm_90": {"generic", "sm90"},
    "sm_90a": {"generic", "sm90"},
    "sm_100a": {"generic", "sm100"},
}


def _atom_entries(sm=None):
    if sm is None:
        return list(_ENTRIES)
    allowed = _COMPATIBLE.get(sm, {"generic"})
    return [entry for entry in _ENTRIES if entry["arch"] in allowed]


class CuteGuardTests(unittest.TestCase):
    def setUp(self):
        self.patch = patch.object(
            cute_api, "atom_entries", side_effect=_atom_entries
        )
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_cute_call_without_a_skeleton_is_flagged(self):
        issue = cute_guard.check("cute::gemm(a, b, c);\n", "sm_86")
        self.assertEqual(
            issue,
            "CuTe call without a TiledMMA/Tensor skeleton: build "
            "make_tiled_mma and make_tensor first.",
        )

    def test_cute_call_with_a_skeleton_passes(self):
        code = (
            "auto tiled_mma = make_tiled_mma(Atom{});\n"
            "auto gA = make_tensor(ptr, layout);\n"
            "cute::gemm(tiled_mma, gA, gB, gC);\n"
        )
        self.assertIsNone(cute_guard.check(code, "sm_86"))

    def test_hopper_atom_on_ampere_points_at_the_current_equivalent(self):
        issue = cute_guard.check(
            "using A = SM90_64x128x8_F32TF32TF32_SS_TN;\n", "sm_86"
        )
        self.assertIn(
            "exists in the installed CUTLASS but belongs to sm_90a", issue
        )
        self.assertIn("on sm_86 use SM80_SAFE_ATOM", issue)
        self.assertNotIn("Unknown CuTe atom", issue)

    def test_hopper_atom_passes_on_sm90_targets(self):
        code = "using A = SM90_64x128x8_F32TF32TF32_SS_TN<>;\n"
        self.assertIsNone(cute_guard.check(code, "sm_90a"))
        self.assertIsNone(cute_guard.check(code, "sm_90"))

    def test_blackwell_atom_on_hopper_points_at_the_equivalent(self):
        issue = cute_guard.check("using A = SM100_MMA_TF32_SS;\n", "sm_90a")
        self.assertIn("belongs to sm_100a", issue)
        self.assertIn(
            "on sm_90a use SM90_64x128x8_F32TF32TF32_SS_TN<>", issue
        )

    def test_sm80_atom_on_sm86_is_not_flagged(self):
        self.assertIsNone(
            cute_guard.check("using A = SM80_SAFE_ATOM;\n", "sm_86")
        )

    def test_comments_are_ignored(self):
        code = (
            "// Never call cute::gemm without a TiledMMA.\n"
            "__global__ void k() {}\n"
        )
        self.assertIsNone(cute_guard.check(code, "sm_86"))

    def test_bare_calls_count_under_using_namespace_cute(self):
        code = (
            "using namespace cute;\n"
            "__global__ void k(){ gemm(mma, tCrA, tCrB, tCrC); }\n"
        )
        issue = cute_guard.check(code, "sm_86")
        self.assertIn(
            "CuTe call without a TiledMMA/Tensor skeleton", issue
        )

    def test_bare_template_atom_asks_for_arguments(self):
        issue = cute_guard.check(
            "using A = SM80_CP_ASYNC_CACHEALWAYS{};\n", "sm_80"
        )
        self.assertIn("is a class template", issue)
        self.assertIn("SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{}", issue)

    def test_correct_template_atom_passes(self):
        self.assertIsNone(
            cute_guard.check(
                "using A = SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{};\n",
                "sm_80",
            )
        )

    def test_atom_from_another_arch_names_the_equivalent(self):
        issue = cute_guard.check(
            "using A = SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{};\n",
            "sm_90a",
        )
        self.assertIn("belongs to sm_80", issue)
        self.assertIn("on sm_90a use SM90_TMA_LOAD", issue)

    def test_unknown_atom_suggests_the_nearest_valid_name(self):
        issue = cute_guard.check(
            "using A = SM90_64x128x8_F32TF32TF32_ST;\n", "sm_90a"
        )
        self.assertIn(
            "Unknown CuTe atom SM90_64x128x8_F32TF32TF32_ST", issue
        )
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN", issue)
