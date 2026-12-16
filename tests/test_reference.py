import json
import tempfile
import unittest
from pathlib import Path

from src.agents.reference import load_reference_time, reference_text


class ReferenceTests(unittest.TestCase):
    def test_load_reference_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.json"
            path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "operator": "001_Test",
                                "median_ms": 2.5,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                load_reference_time(str(path), "001_Test"), 2.5
            )
            self.assertIsNone(
                load_reference_time(str(path), "002_Missing")
            )
            self.assertIsNone(load_reference_time("", "001_Test"))
            self.assertIsNone(
                load_reference_time(str(Path(tmp) / "none.json"), "001_Test")
            )

    def test_reference_text_is_information_not_a_gate(self):
        slower = reference_text(2.5, 5.0)
        self.assertIn("PyTorch eager (TF32)", slower)
        self.assertIn("2.00x", slower)
        self.assertIn("It is not a commit condition", slower)
        self.assertIn("speed-of-light metric", slower)

    def test_reference_text_marks_a_weak_reference(self):
        faster = reference_text(2.5, 1.0)
        self.assertIn("faster than PyTorch eager (TF32)", faster)
        self.assertIn("weak", faster)
        self.assertIn("headroom", faster)

    def test_reference_text_empty_without_values(self):
        self.assertEqual(reference_text(None, 3.0), "")
        self.assertEqual(reference_text(2.5, None), "")
        self.assertEqual(reference_text(2.5, 0.0), "")


if __name__ == "__main__":
    unittest.main()
