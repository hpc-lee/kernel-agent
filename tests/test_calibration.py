import json
import tempfile
import unittest
from pathlib import Path

from src.agents import calibration


class CalibrationTests(unittest.TestCase):
    def test_paired_ratio_uses_the_two_medians(self):
        # first-half median 1.00, second-half median 1.09
        ratio = calibration.paired_ratio(
            [1.00, 1.02, 0.98, 1.10, 1.08, 1.09]
        )
        self.assertAlmostEqual(ratio, 1.09, places=6)

    def test_paired_ratio_is_symmetric(self):
        slower_second = calibration.paired_ratio(
            [0.9, 0.9, 0.9, 1.0, 1.0, 1.0]
        )
        slower_first = calibration.paired_ratio(
            [1.0, 1.0, 1.0, 0.9, 0.9, 0.9]
        )
        self.assertAlmostEqual(slower_second, slower_first, places=6)
        self.assertAlmostEqual(slower_second, 1.0 / 0.9, places=6)

    def test_suggested_gate_has_a_floor_and_a_margin(self):
        self.assertEqual(calibration.suggested_gate(1.01), 1.05)
        self.assertEqual(calibration.suggested_gate(1.061), 1.07)
        self.assertEqual(
            calibration.suggested_gate(1.01, floor=1.03), 1.03
        )

    def test_load_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a40_pcie_calibration.json").write_text(
                json.dumps({"suggested_gate": 1.06, "noise_p95": 1.04}),
                encoding="utf-8",
            )
            data = calibration.load_calibration("a40", "pcie", root)
        self.assertIsNotNone(data)
        self.assertEqual(data["suggested_gate"], 1.06)
        self.assertIn("source", data)

    def test_missing_or_invalid_calibration_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(calibration.load_calibration("a40", "", root))
            path = calibration.calibration_path("a40", "", root)
            path.write_text("not json", encoding="utf-8")
            self.assertIsNone(calibration.load_calibration("a40", "", root))
            path.write_text(
                json.dumps({"suggested_gate": 0.99, "noise_p95": 1.0}),
                encoding="utf-8",
            )
            self.assertIsNone(calibration.load_calibration("a40", "", root))


if __name__ == "__main__":
    unittest.main()
