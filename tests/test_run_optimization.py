import tempfile
import unittest
from pathlib import Path

from scripts.run_optimization import experiment_conflict


class ExperimentOverwriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name) / "experiment"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_experiment_directory_is_not_a_conflict(self):
        self.assertFalse(experiment_conflict(self.out_dir, overwrite=False))

    def test_empty_experiment_directory_is_not_a_conflict(self):
        self.out_dir.mkdir()
        self.assertFalse(experiment_conflict(self.out_dir, overwrite=False))

    def test_nonempty_experiment_directory_conflicts_without_overwrite(self):
        (self.out_dir / "001_op").mkdir(parents=True)
        (self.out_dir / "001_op" / "versions.jsonl").write_text(
            "{}\n", encoding="utf-8"
        )
        self.assertTrue(experiment_conflict(self.out_dir, overwrite=False))

    def test_overwrite_allows_replacing_the_experiment(self):
        (self.out_dir / "001_op").mkdir(parents=True)
        self.assertFalse(experiment_conflict(self.out_dir, overwrite=True))


if __name__ == "__main__":
    unittest.main()
