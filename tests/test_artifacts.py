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
        self.assertIsNone(entry["profiled_step"])
        self.assertIsNone(entry["base_kernel_ms"])
        self.assertIsNone(entry["base_non_kernel_ms"])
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
        # A failed step has no measurement and no failure-kind string.
        self.assertIsNone(entry["failure_kind"])
        self.assertIsNone(entry["e2e_ms"])
        self.assertIsNone(entry["speedup"])
        # Kernel/non-kernel timings remain version-only data.
        for key in ("kernel_ms", "non_kernel_ms"):
            self.assertNotIn(key, entry)

    def test_rows_carry_only_result_fields(self):
        artifacts.log_step(
            self.folder,
            step=1,
            bottleneck="b",
            technique="t",
            success=True,
            message="committed",
            e2e_ms=0.8,
            speedup=1.2,
        )
        artifacts.log_version(
            self.folder,
            step=1,
            version=1,
            bottleneck="b",
            technique="t",
            e2e_ms=1.2,
            message="committed",
            base_kernel_ms=0.9,
            base_non_kernel_ms=0.3,
        )
        removed = (
            "driver_sha",
            "ncu_driver_sha",
            "noise_p95",
            "shapes",
            "gate",
            "verified",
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
        self.assertEqual(log_entry["e2e_ms"], 0.8)
        self.assertEqual(log_entry["speedup"], 1.2)
        for key in ("kernel_ms", "non_kernel_ms"):
            self.assertNotIn(key, log_entry)
        self.assertEqual(version_entry["e2e_ms"], 1.2)
        # The commit row carries the incumbent (base) profile only; the
        # version's own profile is backfilled by the next step.
        self.assertIsNone(version_entry["kernel_ms"])
        self.assertIsNone(version_entry["non_kernel_ms"])
        self.assertIsNone(version_entry["profiled_step"])
        self.assertEqual(version_entry["base_kernel_ms"], 0.9)
        self.assertEqual(version_entry["base_non_kernel_ms"], 0.3)

    def test_update_version_profile_fills_the_matching_row(self):
        for version, e2e in ((0, 1.2), (1, 0.8)):
            artifacts.log_version(
                self.folder,
                step=version,
                version=version,
                bottleneck="b",
                technique="t",
                e2e_ms=e2e,
                message="m",
                base_kernel_ms=0.9,
                base_non_kernel_ms=0.3,
            )
        path = self.folder / "versions.jsonl"
        artifacts.update_version_profile(self.folder, 1, 0.7, 0.1, 2)
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIsNone(rows[0]["kernel_ms"])
        self.assertIsNone(rows[0]["profiled_step"])
        self.assertEqual(rows[1]["kernel_ms"], 0.7)
        self.assertEqual(rows[1]["non_kernel_ms"], 0.1)
        self.assertEqual(rows[1]["profiled_step"], 2)
        # Repeating the same backfill leaves the file byte-identical.
        first = path.read_bytes()
        artifacts.update_version_profile(self.folder, 1, 0.7, 0.1, 2)
        self.assertEqual(path.read_bytes(), first)

    def test_update_version_profile_accepts_old_rows(self):
        path = self.folder / "versions.jsonl"
        old = {
            "time": "2026-01-01 00:00:00",
            "step": 0,
            "version": 0,
            "bottleneck": None,
            "technique": None,
            "success": True,
            "e2e_ms": 1.0,
            "kernel_ms": None,
            "non_kernel_ms": None,
            "message": "seed",
        }
        path.write_text(json.dumps(old) + "\n", encoding="utf-8")
        artifacts.update_version_profile(self.folder, 0, 0.9, 0.1, 1)
        row = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(row["kernel_ms"], 0.9)
        self.assertEqual(row["non_kernel_ms"], 0.1)
        self.assertEqual(row["profiled_step"], 1)
        self.assertIsNone(row.get("base_kernel_ms"))
        # An unknown version is a no-op, not an error.
        before = path.read_bytes()
        artifacts.update_version_profile(self.folder, 99, 1.0, 0.0, 2)
        self.assertEqual(path.read_bytes(), before)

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
