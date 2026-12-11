import unittest
from unittest.mock import patch

from src.agents import cute_api, cute_guard


class CuteGuardTests(unittest.TestCase):
    def setUp(self):
        def first_atom(sm):
            return "SM80_SAFE_ATOM" if sm == "sm_86" else ""

        self.patch = patch.object(
            cute_api, "first_atom", side_effect=first_atom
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

    def test_hopper_atom_on_ampere_is_flagged(self):
        issue = cute_guard.check(
            "using A = SM90_64x128x8_F32TF32TF32_SS_TN;\n", "sm_86"
        )
        self.assertIn("This atom targets sm_90a", issue)
        self.assertIn("the current target is sm_86", issue)
        self.assertIn("Use SM80_SAFE_ATOM.", issue)

    def test_hopper_atom_passes_on_sm90_targets(self):
        code = "using A = SM90_64x128x8_F32TF32TF32_SS_TN;\n"
        self.assertIsNone(cute_guard.check(code, "sm_90a"))
        self.assertIsNone(cute_guard.check(code, "sm_90"))

    def test_blackwell_atom_on_hopper_is_flagged(self):
        issue = cute_guard.check("using A = SM100_MMA_TF32_SS;\n", "sm_90a")
        self.assertIn("This atom targets sm_100a", issue)
        self.assertIn("the current target is sm_90a", issue)
        # The stub first_atom knows no sm90 atom to suggest.
        self.assertNotIn("Use ", issue)

    def test_sm80_atom_on_sm86_is_not_flagged(self):
        self.assertIsNone(
            cute_guard.check("using A = SM80_SAFE_ATOM;\n", "sm_86")
        )
