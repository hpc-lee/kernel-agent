import unittest
from types import SimpleNamespace

from src.agents import attribution as attr

NCU = """NCU PROFILE — KERNEL: k
Kernel: k
  Duration (SpeedOfLight): 1.0 ms
  Compute (SM) throughput: 40.0 %
  Memory throughput (SOL): 75.0 %
  DRAM throughput: 50.0 %
  Tensor core utilization: 10.0 %
  Warp instructions executed: 1000
"""


class AttributionTests(unittest.TestCase):
    def test_expected_metrics_covers_all_bottlenecks(self):
        import json
        from pathlib import Path

        path = Path(attr.DEFAULT_SIGNALS)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["bottlenecks"]), 24)
        self.assertEqual(
            attr.expected_metrics("memory_bandwidth_saturated"),
            {"DRAM throughput": "up"},
        )
        self.assertEqual(attr.expected_metrics("unknown_bottleneck"), {})

    def test_parse_metrics_first_profile(self):
        metrics = attr.parse_metrics(
            NCU + "NCU PROFILE — KERNEL: other\n  DRAM throughput: 99.0 %\n"
        )
        self.assertEqual(metrics["Memory throughput (SOL)"], 75.0)
        self.assertEqual(metrics["DRAM throughput"], 50.0)

    def test_moved_metrics_respects_direction_and_threshold(self):
        base = {"DRAM throughput": 50.0, "Warp instructions executed": 1000}
        cand = {"DRAM throughput": 52.0, "Warp instructions executed": 800}
        deltas = attr.metric_deltas(base, cand)
        moved = attr.moved_metrics(
            deltas,
            {
                "DRAM throughput": "up",
                "Warp instructions executed": "down",
            },
        )
        self.assertEqual(
            moved,
            {"DRAM throughput": True, "Warp instructions executed": True},
        )

    def test_classify_statuses(self):
        committed = attr.classify(
            speedup_vs_incumbent=1.10, gate=1.05, loaded=None, moved={}
        )
        self.assertEqual(committed.status, "committed")
        weak = attr.classify(
            speedup_vs_incumbent=0.95, gate=1.05, loaded=False, moved={}
        )
        self.assertEqual(weak.status, "implementation_weak")
        near = attr.classify(
            speedup_vs_incumbent=1.01, gate=1.05, loaded=True, moved={}
        )
        self.assertEqual(near.status, "near_miss")
        moved_slower = attr.classify(
            speedup_vs_incumbent=0.98,
            gate=1.05,
            loaded=True,
            moved={"DRAM throughput": True},
        )
        self.assertEqual(moved_slower.status, "metric_moved_but_slower")
        misapplied = attr.classify(
            speedup_vs_incumbent=0.95,
            gate=1.05,
            loaded=True,
            moved={"DRAM throughput": False},
        )
        self.assertEqual(misapplied.status, "strategy_misapplied")
        unchecked = attr.classify(
            speedup_vs_incumbent=0.95,
            gate=1.05,
            loaded=None,
            moved={"DRAM throughput": False},
        )
        self.assertEqual(unchecked.status, "mechanism_unchecked")
        unclassified = attr.classify(
            speedup_vs_incumbent=0.95, gate=1.05, loaded=True, moved={}
        )
        self.assertEqual(unclassified.status, "unclassified")

    def test_stop_reason_requires_every_consensus_part(self):
        summary = NCU.replace("75.0 %", "92.5 %")
        self.assertEqual(
            attr.stop_reason(
                ncu_summary=summary,
                kernel_share=0.9,
                current_e2e=10.0,
                reference_ms=10.5,
                stale_rounds=2,
            ),
            "",
        )
        self.assertEqual(
            attr.stop_reason(
                ncu_summary=summary,
                kernel_share=0.3,
                current_e2e=10.0,
                reference_ms=10.5,
                stale_rounds=3,
            ),
            "",
        )
        self.assertEqual(
            attr.stop_reason(
                ncu_summary=summary,
                kernel_share=0.9,
                current_e2e=11.0,
                reference_ms=10.5,
                stale_rounds=3,
            ),
            "",
        )
        reason = attr.stop_reason(
            ncu_summary=summary,
            kernel_share=0.9,
            current_e2e=10.0,
            reference_ms=10.5,
            stale_rounds=3,
        )
        self.assertIn("92.5%", reason)
        self.assertIn("3 consecutive stale rounds", reason)
        self.assertIn("PyTorch eager (TF32)", reason)

    def test_headroom_and_rendering(self):
        self.assertEqual(attr.binding_saturation(NCU), 75.0)
        info = attr.headroom(NCU, kernel_share=0.8)
        self.assertFalse(info["saturated"])
        self.assertIn("headroom remains", attr.headroom_reason(NCU, 10.0, 9.0, 0.8))
        self.assertIn(
            "below the 50% floor",
            attr.headroom_reason(NCU, 10.0, 9.0, 0.2),
        )
        table = attr.render_metric_table(
            {"DRAM throughput": (50.0, 60.0, 10.0)},
            {"DRAM throughput": True},
            kernel_changed=True,
        )
        self.assertIn("kernel name changed", table)
        report = SimpleNamespace(
            witness={"any": ["mma"], "count": [{"opcode": "LDL", "direction": "down", "ratio": 0.0}]},
            features={"mma": True},
            loaded=True,
        )
        rendered = attr.render_mechanism_check(report)
        self.assertIn("mma: found", rendered)
        self.assertIn("mechanism loaded", rendered)


if __name__ == "__main__":
    unittest.main()
