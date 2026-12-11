import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_fragment, cute_index


class CuteFragmentApiTests(unittest.TestCase):
    def test_fragment_api_contains_the_four_cfg_fields(self):
        api = cute_fragment.fragment_api()
        for token in ("TM", "TN", "TK", "Stages", "ka::launch"):
            self.assertIn(token, api)
        self.assertIn("GemmParams", api)

    def test_gemm_technique_scope(self):
        self.assertTrue(cute_fragment.gemm_technique("wgmma_async"))
        self.assertTrue(cute_fragment.gemm_technique("tma_async_copy"))
        self.assertFalse(
            cute_fragment.gemm_technique(
                "shared_memory_tiled_swizzle"
            )
        )
        self.assertFalse(cute_fragment.gemm_technique("unknown"))


class CuteFragmentUsableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.include = self.root / "include"
        (self.include / "cute").mkdir(parents=True)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.counter = self.root / "count"
        self.env = patch.dict(
            os.environ, {"CUTLASS_INCLUDE": str(self.include)}
        )
        self.env.start()
        self.cache_patch = patch.object(
            cute_fragment, "CACHE_DIR", self.root / "cache"
        )
        self.cache_patch.start()
        cute_index._discover.cache_clear()

    def tearDown(self):
        cute_index._discover.cache_clear()
        self.cache_patch.stop()
        self.env.stop()
        self.tmp.cleanup()

    def fake_nvcc(self):
        path = self.bin / "nvcc"
        path.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then echo fake; exit 0; fi\n'
            f"echo x >> {self.counter}\n"
            "exit 0\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return patch.dict(
            os.environ,
            {"PATH": f"{self.bin}:{os.environ.get('PATH', '')}"},
        )

    def test_usable_caches_both_fragment_compiles(self):
        with self.fake_nvcc():
            first = cute_fragment.usable("sm_86")
            second = cute_fragment.usable("sm_86")
        self.assertEqual(
            first,
            {
                "ka_gemm_stage1": "ok",
                "ka_gemm_pipeline": "ok",
            },
        )
        self.assertEqual(first, second)
        self.assertEqual(
            self.counter.read_text(encoding="utf-8").count("x"), 2
        )

    def test_usable_records_the_first_error(self):
        path = self.bin / "nvcc"
        path.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then echo fake; exit 0; fi\n'
            "echo 'probe.cu(1): error: boom' >&2\n"
            "exit 1\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        with patch.dict(
            os.environ,
            {"PATH": f"{self.bin}:{os.environ.get('PATH', '')}"},
        ):
            statuses = cute_fragment.usable("sm_86")
        self.assertIn("error: boom", statuses["ka_gemm_stage1"])
        self.assertIn("error: boom", statuses["ka_gemm_pipeline"])


class CuteFragmentCppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            raise unittest.SkipTest("nvcc not installed")
        try:
            cls.include = cute_index.discover_include()
        except cute_index.CuteIndexError:
            raise unittest.SkipTest("CUTLASS headers not installed") from None
        cls.nvcc = nvcc
        cls.repo = Path(__file__).resolve().parents[1]

    def test_invalid_cfg_returns_false_and_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "invalid"
            result = subprocess.run(
                [
                    self.nvcc,
                    "-std=c++17",
                    "-arch=sm_86",
                    "-I",
                    str(self.repo / "include"),
                    "-I",
                    str(self.include),
                    str(self.repo / "tests/fixtures/ka_gemm_invalid.cu"),
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(
                result.returncode, 0, result.stderr[-2000:]
            )
            run = subprocess.run(
                [str(binary)], capture_output=True, text=True, timeout=60
            )
            self.assertEqual(run.returncode, 0, run.stdout)


if __name__ == "__main__":
    unittest.main()
