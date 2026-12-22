import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.agents.knowledge import (
    DEFAULT_ROOT,
    PRIORITY_CLASSES,
    KnowledgeBase,
    normalize_priority_class,
)

P1_BOTTLENECKS = {
    "compute_throughput_saturated",
    "memory_bandwidth_saturated",
    "high_level_inefficiency",
}
P3_BOTTLENECKS = {
    "instruction_mix_suboptimal",
    "instruction_cache_bound",
    "dependency_latency_bound",
}


class BottleneckPriorityClassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_all_24_entries_have_valid_priority_class(self):
        self.assertEqual(len(self.kb.bottlenecks), 24)
        classes = {}
        for name, bottleneck in self.kb.bottlenecks.items():
            self.assertIn(bottleneck.priority_class, PRIORITY_CLASSES)
            classes[name] = bottleneck.priority_class
        self.assertEqual(
            {n for n, c in classes.items() if c == "P1"},
            P1_BOTTLENECKS,
        )
        self.assertEqual(
            {n for n, c in classes.items() if c == "P3"},
            P3_BOTTLENECKS,
        )
        self.assertEqual(
            {n for n, c in classes.items() if c == "P2"},
            set(classes) - P1_BOTTLENECKS - P3_BOTTLENECKS,
        )
        self.assertEqual(sum(c == "P2" for c in classes.values()), 18)

    def test_raw_json_entries_carry_priority_class(self):
        raw = json.loads(
            (DEFAULT_ROOT / "optimization_database.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(raw), 24)
        for name, entry in raw.items():
            self.assertIn(entry.get("priority_class"), PRIORITY_CLASSES, name)

    def test_normalize_missing_and_invalid_default_to_p2(self):
        self.assertEqual(normalize_priority_class("P1"), "P1")
        self.assertEqual(normalize_priority_class("p3"), "P3")
        self.assertEqual(normalize_priority_class(" P2 "), "P2")
        for value in (None, "", "P4", "high", 1, [], "P1 "):
            if value == "P1 ":
                self.assertEqual(normalize_priority_class(value), "P1")
            else:
                self.assertEqual(normalize_priority_class(value), "P2")

    def test_loader_missing_and_invalid_fall_back_to_p2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            shutil.copytree(DEFAULT_ROOT, root)
            path = root / "optimization_database.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["high_level_inefficiency"].pop("priority_class")
            raw["memory_bandwidth_saturated"]["priority_class"] = "P9"
            path.write_text(
                json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            kb = KnowledgeBase.load(root)
        self.assertEqual(
            kb.bottleneck("high_level_inefficiency").priority_class, "P2"
        )
        self.assertEqual(
            kb.bottleneck("memory_bandwidth_saturated").priority_class, "P2"
        )
        self.assertEqual(
            kb.bottleneck("instruction_cache_bound").priority_class, "P3"
        )


if __name__ == "__main__":
    unittest.main()
