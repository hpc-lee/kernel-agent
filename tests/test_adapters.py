import unittest
from pathlib import Path

from src.agents.adapters import (
    Compiler,
    GpuRunner,
    GpuRunResult,
    _error_message,
    load_gpu_info,
)


class FakeCompiler:
    async def lint(self, driver: Path, kernel: Path) -> None:
        return None

    async def compile(self, driver: Path, kernel: Path) -> Path:
        return Path("/tmp/fake.bin")


class FakeGpuRunner:
    async def run(self, binary: Path, *, timeout: int, env=None):
        return "", ""


class AdapterTests(unittest.TestCase):
    def test_error_message_json(self):
        self.assertEqual(_error_message('{"message": "boom"}'), "boom")
        self.assertEqual(_error_message("plain text"), "plain text")

    def test_missing_gpu_info(self):
        self.assertEqual(load_gpu_info("__no_such_gpu__"), "")

    def test_fake_compiler_matches_protocol(self):
        self.assertIsInstance(FakeCompiler(), Compiler)

    def test_fake_gpu_matches_protocol(self):
        self.assertIsInstance(FakeGpuRunner(), GpuRunner)

    def test_gpu_run_result_keeps_tuple_unpacking_and_device(self):
        result = GpuRunResult("out", "err", "2")
        stdout, stderr = result
        self.assertEqual((stdout, stderr), ("out", "err"))
        self.assertEqual(result.device, "2")

    def test_gpu_run_result_device_defaults_to_none(self):
        self.assertIsNone(GpuRunResult("out", "err").device)


if __name__ == "__main__":
    unittest.main()
