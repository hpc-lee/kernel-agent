import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.agents import artifacts
from src.agents.llm import OpenAIChatModel

ROOT = Path(__file__).resolve().parents[1]
BEIJING = timezone(timedelta(hours=8))
NAIVE_FORMAT = "%Y-%m-%d %H:%M:%S"


class ArtifactTimeTests(unittest.TestCase):
    def test_now_str_is_beijing_time(self):
        value = artifacts.now()
        self.assertEqual(value.utcoffset(), timedelta(hours=8))
        expected = datetime.now(BEIJING)
        self.assertLess(abs((value - expected).total_seconds()), 2)
        self.assertRegex(artifacts.now_str(), r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")

    def test_timestamps_survive_utc_host(self):
        env = dict(os.environ, TZ="UTC")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import src.config.config; "
                "from src.agents.artifacts import now_str; "
                "print(now_str())",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        printed = datetime.strptime(result.stdout.strip(), NAIVE_FORMAT)
        beijing_now = datetime.now(BEIJING).replace(tzinfo=None)
        self.assertLess(
            abs((printed - beijing_now).total_seconds()), 2, result.stdout
        )

    def test_proposal_time_has_explicit_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            artifacts.save_proposal(
                folder, "strategies", {"name": "x"}, "m"
            )
            row = json.loads(
                (folder / "proposals" / "strategies.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[-1]
            )
            self.assertTrue(row["time"].endswith("+08:00"), row["time"])
            self.assertEqual(
                datetime.fromisoformat(row["time"]).utcoffset(),
                timedelta(hours=8),
            )

    def test_existing_log_row_formats_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            artifacts.log_step(
                folder,
                step=1,
                bottleneck="b",
                technique="t",
                success=True,
                outcome=artifacts.STEP_COMMITTED,
                message="m",
            )
            artifacts.log_check(
                folder,
                step=1,
                attempt=1,
                stage="lint",
                success=True,
                elapsed_s=0.1,
            )
            artifacts.log_version(
                folder,
                step=1,
                version=0,
                bottleneck="b",
                technique="t",
                e2e_ms=1.0,
                message="m",
            )
            artifacts.log_error(
                folder,
                step=1,
                attempt=None,
                stage="lint",
                error_kind="compile",
                error_type="e",
                raw_error="raw",
                report="report",
            )
            for name in (
                "optimization_log.jsonl",
                "check_stats.jsonl",
                "versions.jsonl",
                "error_events.jsonl",
            ):
                row = json.loads(
                    (folder / name).read_text(encoding="utf-8").splitlines()[-1]
                )
                datetime.strptime(row["time"], NAIVE_FORMAT)
            raw = next((folder / "errors").glob("*_raw.txt"))
            stamp = raw.name.split("_step", 1)[0]
            datetime.strptime(stamp, "%Y%m%d_%H%M%S_%f")

    def test_all_jsonl_times_are_beijing_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            artifacts.log_step(
                folder,
                step=1,
                bottleneck="b",
                technique="t",
                success=True,
                outcome=artifacts.STEP_COMMITTED,
                message="m",
            )
            artifacts.log_check(
                folder,
                step=1,
                attempt=1,
                stage="lint",
                success=True,
                elapsed_s=0.1,
            )
            artifacts.log_version(
                folder,
                step=1,
                version=0,
                bottleneck="b",
                technique="t",
                e2e_ms=1.0,
                message="m",
            )
            artifacts.log_error(
                folder,
                step=1,
                attempt=None,
                stage="lint",
                error_kind="compile",
                error_type="e",
                raw_error="raw",
                report="report",
            )
            artifacts.save_proposal(
                folder, "strategies", {"name": "x"}, "m"
            )
            chat = OpenAIChatModel(model="m", trace_dir=folder)
            chat._record_call(
                "step1_test",
                1,
                None,
                "prompt",
                response="ok",
                elapsed_s=0.1,
            )

            paths = sorted(folder.rglob("*.jsonl"))
            names = {path.name for path in paths}
            self.assertTrue(
                {
                    "optimization_log.jsonl",
                    "check_stats.jsonl",
                    "versions.jsonl",
                    "error_events.jsonl",
                    "llm_calls.jsonl",
                    "strategies.jsonl",
                }
                <= names
            )
            now = datetime.now(BEIJING)
            for path in paths:
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertIn("time", row, path)
                    parsed = datetime.fromisoformat(row["time"])
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=BEIJING)
                    self.assertLess(
                        abs((parsed - now).total_seconds()),
                        120,
                        f"{path}: {row['time']}",
                    )


if __name__ == "__main__":
    unittest.main()
