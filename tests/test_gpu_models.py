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
        ]
        for name, want in cases:
            self.assertEqual(detect_model_form_factor(name), want, name)

    def test_unknown(self):
        self.assertEqual(
            detect_model_form_factor("NVIDIA GeForce RTX 4090"), (None, None)
        )
        self.assertEqual(detect_model_form_factor(""), (None, None))


class ComputeCapTests(unittest.TestCase):
    def test_target_to_capability(self):
        self.assertEqual(expected_compute_cap("sm_80"), "8.0")
        self.assertEqual(expected_compute_cap("sm_86"), "8.6")
        self.assertEqual(expected_compute_cap("sm_89"), "8.9")
        self.assertEqual(expected_compute_cap("sm_90a"), "9.0")
        self.assertEqual(expected_compute_cap("sm_100a"), "10.0")
        self.assertEqual(expected_compute_cap("sm_103a"), "10.3")
        self.assertEqual(expected_compute_cap("sm_120"), "12.0")
        self.assertIsNone(expected_compute_cap("90a"))

    def test_targets(self):
        self.assertEqual(GPU_CAPABILITIES["h100"]["target"], "sm_90a")
        self.assertEqual(GPU_CAPABILITIES["h200"]["target"], "sm_90a")
        self.assertEqual(GPU_CAPABILITIES["b200"]["target"], "sm_100a")
        self.assertEqual(GPU_CAPABILITIES["b300"]["target"], "sm_103a")
        self.assertEqual(GPU_CAPABILITIES["a40"]["target"], "sm_86")


if __name__ == "__main__":
    unittest.main()
