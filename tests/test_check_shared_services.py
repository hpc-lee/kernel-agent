import contextlib
import io
import sys
import unittest
from unittest.mock import patch

from scripts import check_shared_services as preflight
from src.agents.gpu_models import (
    GPU_CAPABILITIES,
    GpuTargetError,
    resolve_gpu_target,
)


class ResolveGpuTargetTests(unittest.TestCase):
    def test_h800_compute_9_0_resolves_to_sm_90a(self):
        target = resolve_gpu_target("NVIDIA H800", "9.0")
        self.assertEqual(target.model, "h800")
        self.assertEqual(target.form_factor, "sxm")
        self.assertEqual(target.sm, "sm_90a")
        self.assertIsNone(target.warning)

    def test_a100_hardware_with_h100_model_is_a_capability_mismatch(self):
        with self.assertRaisesRegex(GpuTargetError, "for h100"):
            resolve_gpu_target(
                "NVIDIA A100-SXM4-80GB", "8.0", explicit_model="h100"
            )

    def test_unknown_model_requires_explicit_gpu_model(self):
        with self.assertRaisesRegex(GpuTargetError, "set GPU_MODEL"):
            resolve_gpu_target("NVIDIA GeForce RTX 4090", "8.9")

    def test_unknown_explicit_model_is_rejected(self):
        with self.assertRaisesRegex(GpuTargetError, "unknown GPU_MODEL"):
            resolve_gpu_target("NVIDIA A100", "8.0", explicit_model="rtx_4090")

    def test_b300_without_declared_capability_uses_the_sm_inference(self):
        self.assertIsNone(GPU_CAPABILITIES["b300"]["compute_cap"])
        target = resolve_gpu_target("NVIDIA B300", "10.3")
        self.assertEqual(target.model, "b300")
        self.assertEqual(target.sm, "sm_103a")

    def test_uninferable_sm_skips_the_capability_check(self):
        fake = {
            "compute_cap": None,
            "target": "sm_x",
            "form_factors": ("sxm",),
        }
        with patch.dict(GPU_CAPABILITIES, {"fake": fake}):
            target = resolve_gpu_target(
                "NVIDIA Mystery", "9.9", explicit_model="fake"
            )
        self.assertEqual(target.sm, "sm_x")

    def test_explicit_model_overrides_with_a_warning(self):
        target = resolve_gpu_target(
            "NVIDIA A100-SXM4-80GB", "8.0", explicit_model="a800"
        )
        self.assertEqual(target.model, "a800")
        self.assertEqual(target.sm, "sm_80")
        self.assertIn("using explicit GPU_MODEL=a800", target.warning)

    def test_unsupported_form_factor_is_rejected(self):
        with self.assertRaisesRegex(GpuTargetError, "form factor"):
            resolve_gpu_target("NVIDIA H20 PCIe", "9.0")


class PreflightMainTests(unittest.TestCase):
    def _run(self, product, cap, archs=(), info_error=None, model_arg=""):
        def fake_get_json(url, timeout):
            if url == "http://compile/health":
                return {"service": "compile-server"}
            if url == "http://gpu/health":
                return {"service": "gpu-server"}
            if url == "http://compile/info":
                if info_error:
                    raise RuntimeError(info_error)
                return {"nvcc_version": "Cuda release 12.4", "archs": list(archs)}
            if url == "http://gpu/gpu/info":
                return {"product_name": product, "compute_cap": cap}
            raise AssertionError(url)

        argv = [
            "check_shared_services.py",
            "--compile-url",
            "http://compile",
            "--gpu-url",
            "http://gpu",
            "--gpu-model",
            model_arg,
        ]
        out, err = io.StringIO(), io.StringIO()
        with patch.object(preflight, "_get_json", side_effect=fake_get_json):
            with patch.object(sys, "argv", argv):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = preflight.main()
        return rc, out.getvalue(), err.getvalue()

    def test_h800_runs_even_when_nvcc_never_lists_compute_90a(self):
        rc, out, err = self._run(
            "NVIDIA H800", "9.0", archs=["compute_80", "compute_86"]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            out.splitlines(),
            ["GPU_MODEL=h800", "GPU_FORM_FACTOR=sxm", "GPU_SM=sm_90a"],
        )
        self.assertIn(
            "Resolved target: GPU_MODEL=h800 GPU_FORM_FACTOR=sxm GPU_SM=sm_90a",
            err,
        )

    def test_a100_with_explicit_h100_model_fails_the_capability_check(self):
        rc, out, err = self._run(
            "NVIDIA A100-SXM4-80GB", "8.0", model_arg="h100"
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("compute capability mismatch for h100", err)
        self.assertEqual(out, "")

    def test_missing_compile_info_does_not_block_the_preflight(self):
        rc, out, err = self._run(
            "NVIDIA H800", "9.0", info_error="service down"
        )
        self.assertEqual(rc, 0)
        self.assertIn("GPU_SM=sm_90a", out)
        self.assertIn("compile /info unavailable", err)


if __name__ == "__main__":
    unittest.main()
