import json
import tempfile
import unittest
from pathlib import Path

from src.agents import artifacts


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_commit_version(self):
        target = artifacts.commit_version(
            self.folder,
            step=0,
            version=0,
            code="seed",
            e2e_ms=1.5,
            message="seed",
        )
        self.assertEqual(target.read_text(encoding="utf-8"), "seed")
        entry = json.loads(
            (self.folder / "versions.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["version"], 0)
        self.assertEqual(entry["e2e_ms"], 1.5)
        self.assertTrue(entry["time"])

    def test_log_step_fields(self):
        artifacts.log_step(
            self.folder,
            step=2,
            bottleneck="b",
            technique="t",
            success=False,
            e2e_ms=None,
            message="failed",
            retry=3,
            retry_max=10,
        )
        entry = json.loads(
            (self.folder / "optimization_log.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["step"], 2)
        self.assertEqual(entry["retry"], 3)
        self.assertEqual(entry["retry_max"], 10)
        self.assertEqual(entry["bottleneck"], "b")
        self.assertFalse(entry["success"])

    def test_measured_rows_drop_hashes_and_flatten_shapes(self):
        shapes = {
            "N=2048": {
                "key": "N=2048",
                "e2e_ms": 0.7965924,
                "params": {"N": 2048},
                "bytes": 8192,
                "ncu_argv": ["-k", "kernel"],
            },
            "N=4096": {
                "key": "N=4096",
                "e2e_ms": 1.25,
                "params": {"N": 4096},
                "bytes": 16384,
                "ncu_argv": ["-k", "kernel"],
            },
        }
        artifacts.log_step(
            self.folder,
            step=1,
            bottleneck="b",
            technique="t",
            success=True,
            e2e_ms=1.2,
            message="committed",
            gate=1.05,
            shapes=shapes,
        )
        artifacts.log_version(
            self.folder,
            step=1,
            version=1,
            bottleneck="b",
            technique="t",
            e2e_ms=1.2,
            message="committed",
            gate=1.05,
            shapes=shapes,
        )
        flat = {"N=2048": 0.796592, "N=4096": 1.25}
        for name in ("optimization_log.jsonl", "versions.jsonl"):
            entry = json.loads(
                (self.folder / name).read_text(encoding="utf-8")
            )
            self.assertNotIn("driver_sha", entry)
            self.assertNotIn("ncu_driver_sha", entry)
            self.assertNotIn("noise_p95", entry)
            self.assertEqual(entry["shapes"], flat)
            # Readers must treat the removed keys as optional, so old and
            # new rows can be parsed by the same code.
            self.assertIsNone(entry.get("driver_sha"))
            self.assertIsNone(entry.get("ncu_driver_sha"))

    def test_log_check(self):
        artifacts.log_check(
            self.folder,
            step=2,
            attempt=3,
            stage="lint",
            success=False,
            elapsed_s=0.5,
            error_type="lint",
        )
        entry = json.loads(
            (self.folder / "check_stats.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["step"], 2)
        self.assertEqual(entry["attempt"], 3)
        self.assertEqual(entry["stage"], "lint")
        self.assertFalse(entry["success"])
        self.assertEqual(entry["elapsed_s"], 0.5)
        self.assertEqual(entry["error_type"], "lint")

    def test_log_error(self):
        artifacts.log_error(
            self.folder,
            step=0,
            attempt=1,
            stage="lint",
            error_kind="lint",
            error_type="LINT / SYNTAX ERROR",
            raw_error="raw error\n",
            report="clean error\n",
            code="__global__ void k() {}\n",
        )
        entry = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["step"], 0)
        self.assertEqual(entry["attempt"], 1)
        self.assertEqual(entry["stage"], "lint")
        self.assertEqual(entry["error_kind"], "lint")
        self.assertEqual(entry["error_type"], "LINT / SYNTAX ERROR")
        self.assertEqual(
            (self.folder / entry["raw_path"]).read_text(encoding="utf-8"),
            "raw error\n",
        )
        self.assertEqual(
            (self.folder / entry["report_path"]).read_text(encoding="utf-8"),
            "clean error\n",
        )
        self.assertEqual(
            (self.folder / entry["code_path"]).read_text(encoding="utf-8"),
            "__global__ void k() {}\n",
        )

    def test_save_proposal(self):
        artifacts.save_proposal(
            self.folder, "strategies", {"name": "idea"}, "model-x"
        )
        entry = json.loads(
            (self.folder / "proposals" / "strategies.jsonl").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(entry["kind"], "strategies")
        self.assertEqual(entry["name"], "idea")
        self.assertEqual(entry["model"], "model-x")


if __name__ == "__main__":
    unittest.main()
