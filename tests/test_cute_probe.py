import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_index, cute_probe


class CuteProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.include = self.root / "include"
        self.include.mkdir()
        self.cache = self.root / "cache"
        self.cache_patch = patch.object(
            cute_probe, "CACHE_DIR", self.cache
        )
        self.cache_patch.start()

    def tearDown(self):
        self.cache_patch.stop()
        self.tmp.cleanup()

    def fake_nvcc(self, body):
        path = self.bin / "nvcc"
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)
        return patch.dict(
            os.environ,
            {"PATH": f"{self.bin}:{os.environ.get('PATH', '')}"},
        )

    def test_sm90_probe_uses_the_compilable_form(self):
        with patch.object(cute_probe, "_family", return_value=90):
            source = cute_probe._probe_source("sm_90a")
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN<>", source)
        self.assertIn("tfloat32_t* a", source)
        self.assertIn("Layout_K_SW128_Atom<tfloat32_t>", source)
        self.assertIn("thr_mma.partition_A(sA)", source)
        self.assertIn("partition_fragment_C(tiled_mma, make_shape", source)
        self.assertNotIn("gemm(", source)
        self.assertNotIn("partition_fragment_A", source)

    def test_sm80_probe_uses_a_non_template_atom(self):
        with patch.object(cute_probe, "_family", return_value=80):
            source = cute_probe._probe_source("sm_86")
        self.assertIn(
            "using Atom = SM80_16x8x8_F32TF32TF32F32_TN;", source
        )
        self.assertNotIn("SM80_16x8x8_F32TF32TF32F32_TN<>", source)
        self.assertIn("tfloat32_t* a", source)
        self.assertIn("Layout_K_SW128_Atom<tfloat32_t>", source)

    def test_tcgen05_probe_is_a_header_availability_check(self):
        with patch.object(cute_probe, "_family", return_value=100):
            source = cute_probe._probe_source("sm_100a")
        self.assertIn("Header-availability probe", source)
        self.assertIn("make_tiled_mma", source)
        self.assertNotIn("gemm(", source)

    def test_sm103a_uses_the_sm100_family_template(self):
        with patch.object(cute_probe, "_family", return_value=100):
            source = cute_probe._probe_source("sm_103a")
        self.assertIn("SM100_MMA_TF32_SS", source)
        self.assertIn("Header-availability probe", source)

    def test_unknown_family_uses_the_minimal_probe(self):
        with patch.object(cute_probe, "_family", return_value=130):
            source = cute_probe._probe_source("sm_130a")
        self.assertEqual(source, cute_probe._PROBE_MIN)
        self.assertIn("<cute/tensor.hpp>", source)
        self.assertNotIn("SM100_", source)

    def test_no_same_generation_family_uses_the_minimal_probe(self):
        entries = [
            {
                "name": "SM80_TEST_ATOM",
                "arch": "sm80",
                "family": "mma_atom",
                "signature": "struct SM80_TEST_ATOM",
                "is_template": False,
            },
            {
                "name": "SM90_TEST_ATOM",
                "arch": "sm90",
                "family": "mma_atom",
                "signature": "struct SM90_TEST_ATOM",
                "is_template": False,
            },
        ]
        message = (
            "no mainloop probe template for sm_103a on this machine; "
            "the card was not compile-checked"
        )
        with patch.object(
            cute_index, "build_index", return_value=entries
        ), patch.object(cute_probe, "logger") as logger, \
                self.fake_nvcc("exit 0"):
            self.assertIsNone(cute_probe._family("sm_103a"))
            self.assertEqual(
                cute_probe._probe_source("sm_103a"),
                cute_probe._PROBE_MIN,
            )
            result = cute_probe.probe(str(self.include), "sm_103a")
        self.assertEqual(result, message)
        self.assertTrue(cute_probe.is_unverified(result))
        self.assertTrue(logger.warning.called)

    def test_gate_source_has_no_gemm_or_fragment_partition(self):
        with patch.object(cute_probe, "_family", return_value=90):
            source = cute_probe._probe_source("sm_90a")
        self.assertNotIn("gemm(", source)
        self.assertNotIn("partition_fragment_A", source)
        self.assertIn("partition_fragment_C", source)
        self.assertIn("__global__", source)

    def test_verified_shape_is_none_without_a_cache(self):
        with self.fake_nvcc("exit 0"):
            self.assertIsNone(
                cute_probe.verified_shape(str(self.include), "sm_90a")
            )

    def test_verified_shape_is_none_after_a_gate_failure(self):
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc("exit 1"):
            self.assertIsNotNone(
                cute_probe.probe(str(self.include), "sm_90a")
            )
            self.assertIsNone(
                cute_probe.verified_shape(str(self.include), "sm_90a")
            )

    def test_verified_shape_records_the_smem_mainloop(self):
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc("exit 0"):
            self.assertIsNone(
                cute_probe.probe(str(self.include), "sm_90a")
            )
            self.assertEqual(
                cute_probe.verified_shape(str(self.include), "sm_90a"),
                "smem",
            )

    def test_verified_shape_records_the_fragment_mainloop(self):
        body = (
            'if [ "$1" = "--version" ]; then echo fake; exit 0; fi\n'
            'case "$*" in\n'
            '  *_smem.cu*) exit 1 ;;\n'
            '  *) exit 0 ;;\n'
            "esac"
        )
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc(body):
            self.assertIsNone(
                cute_probe.probe(str(self.include), "sm_90a")
            )
            self.assertEqual(
                cute_probe.verified_shape(str(self.include), "sm_90a"),
                "fragment",
            )

    def test_probe_cache_holds_gate_smem_and_fragment(self):
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc("exit 0"):
            cute_probe.probe(str(self.include), "sm_90a")
        cached = list(self.cache.glob("probe_*.json"))
        self.assertEqual(len(cached), 1)
        data = json.loads(cached[0].read_text(encoding="utf-8"))
        self.assertIn("error", data)
        self.assertIn("smem", data)
        self.assertIn("fragment", data)

    def test_probe_failure_returns_the_first_error_line(self):
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc(
                    "echo '/abs/path/probe.cu(12): error: "
                    "host/device mismatch' >&2\n"
                    "exit 1"
                ):
            error = cute_probe.probe(str(self.include), "sm_90a")
        self.assertIsNotNone(error)
        self.assertIn("error: host/device mismatch", error)
        self.assertTrue(error.startswith("probe.cu(12): error:"))

    def test_probe_success_returns_none(self):
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc("exit 0"):
            self.assertIsNone(
                cute_probe.probe(str(self.include), "sm_90a")
            )

    def test_unknown_family_returns_an_unverified_notice(self):
        message = (
            "no mainloop probe template for the sm130 family on this "
            "machine; the card was not compile-checked"
        )
        with patch.object(cute_probe, "_family", return_value=130), \
                patch.object(cute_probe, "logger") as logger, \
                self.fake_nvcc("exit 0"):
            result = cute_probe.probe(str(self.include), "sm_130a")
        self.assertEqual(result, message)
        self.assertTrue(cute_probe.is_unverified(result))
        self.assertTrue(logger.warning.called)

    def test_probe_result_is_cached(self):
        counter = self.root / "count"
        with patch.object(cute_probe, "_family", return_value=90), \
                self.fake_nvcc(
                    'if [ "$1" = "--version" ]; then '
                    'echo "fake nvcc"; exit 0; fi\n'
                    f"echo x >> {counter}\n"
                    "echo 'probe.cu(1): error: cached' >&2\n"
                    "exit 1"
                ):
            first = cute_probe.probe(str(self.include), "sm_90a")
            second = cute_probe.probe(str(self.include), "sm_90a")
        self.assertEqual(first, second)
        self.assertEqual(
            counter.read_text(encoding="utf-8").count("x"), 1
        )
