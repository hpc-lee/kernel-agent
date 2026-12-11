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
        self.assertIsNone(entry["kernel_ms"])
        self.assertIsNone(entry["non_kernel_ms"])
        self.assertNotIn("gate", entry)
        self.assertNotIn("verified", entry)
        self.assertTrue(entry["time"])

    def test_log_step_fields(self):
        artifacts.log_step(
            self.folder,
            step=2,
            bottleneck="b",
            technique="t",
            success=False,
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
        # Process rows carry no timings; those live in versions.jsonl only.
        for key in ("e2e_ms", "kernel_ms", "non_kernel_ms"):
            self.assertNotIn(key, entry)

    def test_rows_carry_only_result_fields(self):
        artifacts.log_step(
            self.folder,
            step=1,
            bottleneck="b",
            technique="t",
            success=True,
            message="committed",
        )
        artifacts.log_version(
            self.folder,
            step=1,
            version=1,
            bottleneck="b",
            technique="t",
            e2e_ms=1.2,
            message="committed",
            kernel_ms=0.9,
            non_kernel_ms=0.3,
        )
        removed = (
            "driver_sha",
            "ncu_driver_sha",
            "noise_p95",
            "shapes",
            "gate",
            "verified",
            "base_kernel_ms",
        )
        for name in ("optimization_log.jsonl", "versions.jsonl"):
            entry = json.loads(
                (self.folder / name).read_text(encoding="utf-8")
            )
            for key in removed:
                self.assertNotIn(key, entry)
                # The key is optional; readers must tolerate its absence.
                self.assertIsNone(entry.get(key))
        log_entry = json.loads(
            (self.folder / "optimization_log.jsonl").read_text(encoding="utf-8")
        )
        version_entry = json.loads(
            (self.folder / "versions.jsonl").read_text(encoding="utf-8")
        )
        for key in ("e2e_ms", "kernel_ms", "non_kernel_ms"):
            self.assertNotIn(key, log_entry)
            self.assertIsNone(log_entry.get(key))
        self.assertEqual(version_entry["e2e_ms"], 1.2)
        self.assertEqual(version_entry["kernel_ms"], 0.9)
        self.assertEqual(version_entry["non_kernel_ms"], 0.3)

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

    def test_log_error_persists_full_text(self):
        full = "FULL ERROR TEXT\n" * 100
        artifacts.log_error(
            self.folder,
            step=1,
            attempt=2,
            stage="repair_llm",
            error_kind="network",
            error_type="SERVICE UNAVAILABLE",
            raw_error="short raw\n",
            report="short report\n",
            full_error=full,
        )
        entry = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["full_chars"], len(full))
        self.assertTrue(entry["full_path"].endswith("_full.txt"))
        self.assertEqual(
            (self.folder / entry["full_path"]).read_text(encoding="utf-8"),
            full,
        )

    def test_save_attempt_code_sanitizes_the_technique(self):
        path = artifacts.save_attempt_code(
            self.folder, 3, "my/tech-name", "kernel code\n"
        )
        self.assertEqual(path, "attempts/step3_my_tech_name.cu")
        self.assertEqual(
            (self.folder / path).read_text(encoding="utf-8"),
            "kernel code\n",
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
