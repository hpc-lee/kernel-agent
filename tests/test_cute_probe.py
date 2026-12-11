import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_probe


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
        source = cute_probe._probe_source("sm_90a")
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN<>", source)
        self.assertIn("tfloat32_t* a", source)
        self.assertIn("Layout_K_SW128_Atom<tfloat32_t>", source)
        self.assertIn("thr_mma.partition_A(sA)", source)
        self.assertIn("thr_mma.partition_fragment_C(sC)", source)
        self.assertIn("gemm(tiled_mma, tCrA, tCrB, tCrC)", source)

    def test_sm80_probe_uses_a_non_template_atom(self):
        source = cute_probe._probe_source("sm_86")
        self.assertIn(
            "using Atom = SM80_16x8x8_F32TF32TF32F32_TN;", source
        )
        self.assertNotIn("SM80_16x8x8_F32TF32TF32F32_TN<>", source)
        self.assertIn("tfloat32_t* a", source)
        self.assertIn("Layout_K_SW128_Atom<tfloat32_t>", source)

    def test_tcgen05_probe_is_a_header_availability_check(self):
        source = cute_probe._probe_source("sm_100a")
        self.assertIn("Header-availability probe", source)
        self.assertIn("make_tiled_mma", source)
        self.assertNotIn("gemm(", source)

    def test_probe_failure_returns_the_first_error_line(self):
        with self.fake_nvcc(
            "echo '/abs/path/probe.cu(12): error: host/device mismatch' >&2\n"
            "exit 1"
        ):
            error = cute_probe.probe(str(self.include), "sm_90a")
        self.assertIsNotNone(error)
        self.assertIn("error: host/device mismatch", error)
        self.assertTrue(error.startswith("probe.cu(12): error:"))

    def test_probe_success_returns_none(self):
        with self.fake_nvcc("exit 0"):
            self.assertIsNone(
                cute_probe.probe(str(self.include), "sm_90a")
            )

    def test_probe_result_is_cached(self):
        counter = self.root / "count"
        with self.fake_nvcc(
            'if [ "$1" = "--version" ]; then echo "fake nvcc"; exit 0; fi\n'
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
