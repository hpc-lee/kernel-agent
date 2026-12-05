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

    def test_selection_history(self):
        artifacts.record_selection(self.folder, "entry one")
        artifacts.record_selection(self.folder, "entry two")
        self.assertEqual(
            artifacts.load_selection_history(self.folder),
            ["entry one", "entry two"],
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
