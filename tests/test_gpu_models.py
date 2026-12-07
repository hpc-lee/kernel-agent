import unittest

from src.agents.gpu_models import (
    GPU_CAPABILITIES,
    detect_model_form_factor,
    expected_compute_cap,
)


class DetectGpuTests(unittest.TestCase):
    def test_dual_form_models(self):
        cases = [
            ("NVIDIA A100-SXM4-80GB", ("a100", "sxm")),
            ("NVIDIA A100 80GB PCIe", ("a100", "pcie")),
            ("NVIDIA A800-SXM4-80GB", ("a800", "sxm")),
            ("NVIDIA A800 80GB PCIe", ("a800", "pcie")),
            ("NVIDIA H100 80GB HBM3", ("h100", "sxm")),
            ("NVIDIA H100 PCIe", ("h100", "pcie")),
            ("NVIDIA H100 NVL", ("h100", "pcie")),
            ("NVIDIA H200", ("h200", "sxm")),
            ("NVIDIA H200 NVL", ("h200", "pcie")),
            ("NVIDIA H800", ("h800", "sxm")),
            ("NVIDIA H800 PCIe", ("h800", "pcie")),
            ("NVIDIA H20", ("h20", "sxm")),
        ]
        for name, want in cases:
            self.assertEqual(detect_model_form_factor(name), want, name)

    def test_single_form_models(self):
        cases = [
            ("NVIDIA A40", ("a40", "pcie")),
            ("NVIDIA A30", ("a30", "pcie")),
            ("NVIDIA A10", ("a10", "pcie")),
            ("NVIDIA A16", ("a16", "pcie")),
            ("NVIDIA A2", ("a2", "pcie")),
            ("NVIDIA L4", ("l4", "pcie")),
            ("NVIDIA L40S", ("l40s", "pcie")),
            ("NVIDIA L40", ("l40", "pcie")),
            ("NVIDIA RTX A6000", ("rtx_a6000", "pcie")),
            ("NVIDIA RTX 6000 Ada Generation", ("rtx_6000_ada", "pcie")),
            (
                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                ("rtx_pro_6000", "pcie"),
            ),
            ("NVIDIA B200", ("b200", "sxm")),
            ("NVIDIA B300", ("b300", "sxm")),
            ("NVIDIA GH200", ("gh200", "sxm")),
            ("NVIDIA GB200", ("gb200", "sxm")),
            ("NVIDIA GB300", ("gb300", "sxm")),
            ("NVIDIA GB10", ("gb10", "sxm")),
            ("NVIDIA DGX Spark", ("gb10", "sxm")),
            ("NVIDIA Jetson Thor T5000", ("jetson_thor", "sxm")),
            ("NVIDIA Jetson Thor T4000", ("jetson_thor", "sxm")),
        ]
        for name, want in cases:
            self.assertEqual(detect_model_form_factor(name), want, name)

    def test_unknown(self):
        self.assertEqual(
            detect_model_form_factor("NVIDIA GeForce RTX 4090"), (None, None)
        )
        self.assertEqual(detect_model_form_factor(""), (None, None))

    def test_whole_word_tokens_do_not_match_longer_model_numbers(self):
        # "a30" must not capture RTX A3000; "gb200" must not fall through
        # to b200 (covered above by the exact match).
        self.assertEqual(
            detect_model_form_factor("NVIDIA RTX A3000"), (None, None)
        )


class ComputeCapTests(unittest.TestCase):
    def test_target_to_capability(self):
        self.assertEqual(expected_compute_cap("sm_80"), "8.0")
        self.assertEqual(expected_compute_cap("sm_86"), "8.6")
        self.assertEqual(expected_compute_cap("sm_89"), "8.9")
        self.assertEqual(expected_compute_cap("sm_90a"), "9.0")
        self.assertEqual(expected_compute_cap("sm_100a"), "10.0")
        self.assertEqual(expected_compute_cap("sm_103a"), "10.3")
        self.assertEqual(expected_compute_cap("sm_110a"), "11.0")
        self.assertEqual(expected_compute_cap("sm_120a"), "12.0")
        self.assertEqual(expected_compute_cap("sm_121a"), "12.1")
        self.assertIsNone(expected_compute_cap("90a"))

    def test_targets(self):
        self.assertEqual(GPU_CAPABILITIES["h100"]["target"], "sm_90a")
        self.assertEqual(GPU_CAPABILITIES["h200"]["target"], "sm_90a")
        self.assertEqual(GPU_CAPABILITIES["b200"]["target"], "sm_100a")
        self.assertEqual(GPU_CAPABILITIES["b300"]["target"], "sm_103a")
        self.assertEqual(GPU_CAPABILITIES["a40"]["target"], "sm_86")


# Verified against the NVIDIA compute-capability table and nvcc's
# --gpu-architecture values on 2026-12-07 (see the module docstring).
_EXPECTED_TABLE = {
    "a100": ("8.0", "sm_80"),
    "a800": ("8.0", "sm_80"),
    "a30": ("8.0", "sm_80"),
    "a10": ("8.6", "sm_86"),
    "a16": ("8.6", "sm_86"),
    "a2": ("8.6", "sm_86"),
    "a40": ("8.6", "sm_86"),
    "rtx_a6000": ("8.6", "sm_86"),
    "h100": ("9.0", "sm_90a"),
    "h200": ("9.0", "sm_90a"),
    "gh200": ("9.0", "sm_90a"),
    "h800": ("9.0", "sm_90a"),
    "h20": ("9.0", "sm_90a"),
    "l4": ("8.9", "sm_89"),
    "l40": ("8.9", "sm_89"),
    "l40s": ("8.9", "sm_89"),
    "rtx_6000_ada": ("8.9", "sm_89"),
    "b100": ("10.0", "sm_100a"),
    "b200": ("10.0", "sm_100a"),
    "gb200": ("10.0", "sm_100a"),
    "b300": ("10.3", "sm_103a"),
    "gb300": ("10.3", "sm_103a"),
    "jetson_thor": ("11.0", "sm_110a"),
    "rtx_pro_6000": ("12.0", "sm_120a"),
    "gb10": ("12.1", "sm_121a"),
}


class CapabilityTableTests(unittest.TestCase):
    def test_every_model_has_the_verified_capability_and_target(self):
        self.assertEqual(set(GPU_CAPABILITIES), set(_EXPECTED_TABLE))
        for model, (cap, target) in _EXPECTED_TABLE.items():
            with self.subTest(model=model):
                self.assertEqual(GPU_CAPABILITIES[model]["compute_cap"], cap)
                self.assertEqual(GPU_CAPABILITIES[model]["target"], target)

    def test_architectures_with_an_a_variant_always_use_it(self):
        caps_with_a_variant = {"9.0", "10.0", "10.3", "11.0", "12.0", "12.1"}
        for model, spec in GPU_CAPABILITIES.items():
            with self.subTest(model=model):
                if spec["compute_cap"] in caps_with_a_variant:
                    self.assertTrue(
                        spec["target"].endswith("a"), spec["target"]
                    )
                else:
                    # Ampere/Ada (8.0/8.6/8.9): no a-variant exists.
                    self.assertFalse(
                        spec["target"].endswith("a"), spec["target"]
                    )


if __name__ == "__main__":
    unittest.main()
