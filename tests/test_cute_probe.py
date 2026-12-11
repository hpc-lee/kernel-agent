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
