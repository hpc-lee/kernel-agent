import tempfile
import unittest
from pathlib import Path

from scripts.run_optimization import prepare_experiment_dir


class ExperimentPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name) / "experiment"

    def tearDown(self):
        self.tmp.cleanup()

    def _make_experiment(self):
        op = self.out_dir / "001_op"
        op.mkdir(parents=True)
        (op / "state.json").write_text("{}\n", encoding="utf-8")
        (op / "versions.jsonl").write_text("{}\n", encoding="utf-8")
        (self.out_dir / "run.log").write_text("log\n", encoding="utf-8")

    def test_resume_keeps_the_whole_experiment(self):
        self._make_experiment()
        self.assertTrue(
            prepare_experiment_dir(
                self.out_dir, resume=True, any_state=True
            )
        )
        self.assertTrue((self.out_dir / "001_op" / "state.json").exists())
        self.assertTrue((self.out_dir / "run.log").exists())

    def test_fresh_start_deletes_the_whole_experiment(self):
        self._make_experiment()
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=True, any_state=False
            )
        )
        self.assertFalse(self.out_dir.exists())

    def test_resume_false_deletes_the_whole_experiment(self):
        self._make_experiment()
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=False, any_state=True
            )
        )
        self.assertFalse(self.out_dir.exists())

    def test_missing_experiment_directory_is_fine(self):
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=False, any_state=False
            )
        )
        self.assertFalse(self.out_dir.exists())


if __name__ == "__main__":
    unittest.main()
