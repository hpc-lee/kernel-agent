import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.agents import selection
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.selection import (
    Diagnosis,
    Measurement,
    match_name,
    parse_alternatives,
)


class FakeChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.calls = []

    async def complete(self, prompt, *, step, purpose="", **kwargs):
        self.prompts.append(prompt)
        self.calls.append(purpose)
        return self.replies.pop(0)


class SyncSelectionTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fuzzy_name_matching_layers(self):
        candidates = [
            "tensor_core_precision_tuning",
            "vectorized_memory_access",
        ]
        self.assertEqual(
            match_name(candidates, "Tensor Core Precision Tuning"),
            "tensor_core_precision_tuning",
        )
        self.assertEqual(
            match_name(candidates, "tensor_core_precision_tunin"),
            "tensor_core_precision_tuning",
        )
        # short names are never fuzzy-matched
        self.assertIsNone(match_name(["abcdefgh"], "abc"))
        self.assertEqual(
            selection._edit_distance("kitten", "sitting"), 3
        )
        self.assertEqual(
            selection._edit_distance("a" * 10, "b" * 10, cutoff=4), 4
        )

    def test_parse_alternatives_keeps_distinct_menu_names(self):
        names = [
            "memory_bandwidth_saturated",
            "memory_latency_bound",
            "compute_throughput_saturated",
        ]
        text = (
            "ALTERNATIVE_BOTTLENECK_1: memory_latency_bound\n"
            "ALTERNATIVE_CONFIDENCE_1: medium\n"
            "ALTERNATIVE_REASON_1: stalls\n"
            "ALTERNATIVE_BOTTLENECK_2: memory_bandwidth_saturated\n"
            "ALTERNATIVE_CONFIDENCE_2: low\n"
            "REASON: x\n"
        )
        alternatives = parse_alternatives(
            text, names, "memory_bandwidth_saturated"
        )
        self.assertEqual(len(alternatives), 1)
        self.assertEqual(alternatives[0].bottleneck, "memory_latency_bound")
        self.assertEqual(alternatives[0].confidence, "medium")
        self.assertIn("stalls", alternatives[0].reason)

    def test_menu_entries_filter_by_operator_type(self):
        techs, combs = selection.menu_entries(
            self.kb,
            "memory_bandwidth_saturated",
            "sm_86",
            operator_type="gemm",
        )
        self.assertNotIn(
            "contiguous_tensor_reduction", [c.name for c in combs]
        )
        _, combs = selection.menu_entries(
            self.kb,
            "memory_bandwidth_saturated",
            "sm_86",
            operator_type="reduction",
        )
        self.assertIn(
            "contiguous_tensor_reduction", [c.name for c in combs]
        )

    def test_edit_distance_early_out_and_match_name(self):
        self.assertEqual(selection._edit_distance("kitten", "sitting"), 3)
        self.assertEqual(
            selection._edit_distance("a" * 10, "b" * 10, cutoff=4), 4
        )
        names = ["vectorized_memory_access", "tensor_core_precision_tuning"]
        self.assertEqual(
            match_name(names, "tensor_core_precision_tunin"),
            "tensor_core_precision_tuning",
        )

    async def test_review_mechanism_reads_diff_and_parses_verdict(self):
        diff_path = self.folder / "d.diff"
        diff_path.write_text("@@ -1 +1 @@\n-x\n+y\n", encoding="utf-8")
        chat = FakeChat(
            ["IMPLEMENTED\ncp.async is in the diff\n"]
        )
        result = await selection.review_mechanism(
            chat=chat,
            kb=self.kb,
            folder=self.folder,
            step=1,
            technique="cp_async_pipelining",
            diff_summary={
                "path": diff_path.name,
                "added": 1,
                "removed": 1,
                "identical": False,
                "only_comments": False,
                "added_apis": ["cp.async"],
            },
            logger=SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
        )
        self.assertEqual(result["verdict"], "IMPLEMENTED")
        self.assertEqual(result["reason"], "cp.async is in the diff")
        self.assertEqual(result["added_apis"], ["cp.async"])
        self.assertEqual(chat.calls, ["mechanism_review"])
        self.assertIn("DIFF (base -> candidate)", chat.prompts[0])

        only_comments = await selection.review_mechanism(
            chat=FakeChat([]),
            kb=self.kb,
            folder=self.folder,
            step=1,
            technique="cp_async_pipelining",
            diff_summary={"only_comments": True},
            logger=SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
        )
        self.assertEqual(only_comments["verdict"], "NOT_IMPLEMENTED")

    def test_combination_members_resolves_kb_and_none(self):
        doc = self.kb.all_combinations()[0]
        members = selection._combination_members(self.kb)
        self.assertEqual(members(doc.name), tuple(doc.members or ()))
        self.assertEqual(members("unknown_combination"), ())
        self.assertEqual(selection._combination_members(None)(doc.name), ())

    async def test_observe_candidate_writes_attempt_without_profile(self):
        code = "typedef float T; __global__ void k(){}"
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(side_effect=RuntimeError("profile down")),
        ), patch(
            "src.agents.selection.mechanism.detect",
            return_value=SimpleNamespace(
                sass_ok=False,
                features={"cp_async": False},
                expected=("vec4",),
                delivered=None,
                to_dict=lambda: {
                    "sass_ok": False,
                    "features": {"cp_async": False},
                    "expected": ["vec4"],
                    "delivered": None,
                },
            ),
        ):
            record = await selection.observe_candidate(
                folder=self.folder,
                step=1,
                strategy="vectorized_memory_access",
                kind="single",
                code=code,
                base_code="base",
                base_id="V0",
                base_path="V0/init.cu",
                base_e2e=1.0,
                incumbent_e2e=1.0,
                e2e_ms=0.98,
                binary_path=Path("/tmp/fake.bin"),
                driver_path=Path("/tmp/driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=None,
                logger=SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
                bottleneck="memory_bandwidth_saturated",
                gate=1.05,
            )
        self.assertFalse(record["profile_ok"])
        self.assertEqual(record["status"], "near_miss")
        self.assertIn("mechanism_present", record)
        self.assertFalse(record["mechanism_present"])
        self.assertIsInstance(record["base_features"], dict)
        self.assertIn("source_review", record)
        rows = (self.folder / "attempts.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 1)


    async def test_observe_candidate_source_review_without_witness(self):
        code = "typedef float T; __global__ void k(){}"
        review = AsyncMock(
            return_value={
                "verdict": "IMPLEMENTED",
                "reason": "vectorized loads are present",
            }
        )
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(side_effect=RuntimeError("profile down")),
        ), patch(
            "src.agents.selection.mechanism.detect",
            return_value=SimpleNamespace(
                sass_ok=False,
                features={"vec4": False},
                expected=(),
                delivered=None,
                to_dict=lambda: {
                    "sass_ok": False,
                    "features": {"vec4": False},
                    "expected": [],
                    "delivered": None,
                },
            ),
        ), patch(
            "src.agents.selection.review_mechanism", new=review
        ):
            record = await selection.observe_candidate(
                folder=self.folder,
                step=1,
                strategy="algorithmic_changes",
                kind="single",
                code=code,
                base_code="base",
                base_id="V0",
                base_path="V0/init.cu",
                base_e2e=1.0,
                incumbent_e2e=1.0,
                e2e_ms=0.98,
                binary_path=Path("/tmp/fake.bin"),
                driver_path=Path("/tmp/driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=None,
                logger=SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
                bottleneck="memory_bandwidth_saturated",
                gate=1.05,
                chat=object(),
            )
        self.assertEqual(review.await_count, 1)
        self.assertEqual(record["source_review"].get("verdict"), "IMPLEMENTED")
        self.assertEqual(
            record["source_review"].get("reason"),
            "vectorized loads are present",
        )

    def test_first_fresh_prefers_untried_entries(self):
        entries = ["used", "fresh", "other"]
        self.assertEqual(
            selection._first_fresh(entries, {"used"}), "fresh"
        )
        self.assertEqual(
            selection._first_fresh(["used", "other"], {"used"}), "other"
        )
        self.assertEqual(selection._first_fresh(["used"], set()), "used")


    async def test_stale_bottleneck_is_filtered_from_diagnosis_menu(self):
        measurement = Measurement(
            e2e_ms=1.0,
            kernel_ms=0.9,
            non_kernel_ms=0.1,
            share=0.1,
            durations={"k": 0.9},
            top_kernel="k",
            route=Route.KERNEL,
            ncu_summary="NCU",
            probe_ok=True,
            evidence="- e",
        )
        chat = FakeChat(
            [
                "SELECTED_BOTTLENECK: high_level_inefficiency\n"
                "REASON: x"
            ]
        )
        result = await selection.diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement,
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=SimpleNamespace(
                warning=lambda *a: None, info=lambda *a: None
            ),
            stale_bottlenecks=["high_level_inefficiency"],
        )
        self.assertNotEqual(result.bottleneck, "high_level_inefficiency")
        self.assertIn("moved off", result.reason)
        self.assertEqual(result.fallback, "")


if __name__ == "__main__":
    unittest.main()
