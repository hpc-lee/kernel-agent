import unittest
from pathlib import Path

from src.agents.adapters import (
    Compiler,
    GpuRunner,
    _error_message,
    _service_failure_reason,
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

    def test_service_failure_classification_table(self):
        cases = (
            (
                400,
                "ptxas /tmp/x.ptx, line 1; error : Arguments mismatch "
                "for instruction 'cvt'",
                None,
            ),
            (400, "kernel.cu(12): error: undefined identifier", None),
            (400, "undefined reference to `foo'", None),
            (400, "lint timeout", "service-timeout"),
            (408, "", "service-timeout"),
            (429, "", "service-throttled"),
            (500, "boom", "service-5xx"),
            (422, "", "service-validation"),
            (400, "unexpected error: internal", "service-internal"),
            (400, "something odd", "service-request"),
        )
        for status, message, expected in cases:
            with self.subTest(status=status, message=message[:40]):
                self.assertEqual(
                    _service_failure_reason(status, message), expected
                )


if __name__ == "__main__":
    unittest.main()
