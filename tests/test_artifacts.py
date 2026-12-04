import json
import tempfile
import unittest
from pathlib import Path

from src.agents import artifacts
from src.agents.prompts import Prompt, PromptSection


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

    def test_selection_history(self):
        artifacts.record_selection(self.folder, "entry one")
        artifacts.record_selection(self.folder, "entry two")
        self.assertEqual(
            artifacts.load_selection_history(self.folder),
            ["entry one", "entry two"],
        )

    def test_prompt_trace(self):
        prompt = Prompt(
            name="generation",
            sections=(PromptSection("ROLE", "abc"),),
            text="ROLE:\nabc",
            char_count=8,
        )
        artifacts.append_prompt_trace(self.folder, prompt)
        entry = json.loads(
            (self.folder / "prompts.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["name"], "generation")
        self.assertEqual(entry["char_count"], 8)
        self.assertEqual(entry["sections"], [{"name": "ROLE", "chars": 3}])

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
