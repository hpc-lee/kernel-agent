import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.selection import (
    Diagnosis,
    Measurement,
    NO_LAUNCHER_BOTTLENECK,
    TechniqueChoice,
    Validation,
)


class DummyLogger:
    def bind(self, **kwargs):
        return self

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def measurement(route=Route.KERNEL):
    return Measurement(
        e2e_ms=1.0,
        kernel_ms=0.9,
        non_kernel_ms=0.1,
        share=0.1,
        durations={"k": 0.9},
        top_kernel="k",
        route=route,
        ncu_summary="NCU",
        probe_ok=True,
        evidence="- evidence",
    )


def diagnosis():
    return Diagnosis(
        bottleneck="high_level_inefficiency",
        route=Route.KERNEL,
        reason="because",
        operator_type="gemm",
        evidence="- evidence",
        ncu_summary="NCU",
    )


def choice():
    return TechniqueChoice(
        name="algorithmic_changes",
        kind="single",
        reason="cheaper",
        generation_excerpt="generation",
    )


def validation(code, e2e, attempt=1):
    return Validation(
        code=code,
        binary_path=Path("/tmp/fake.bin"),
        e2e_ms=e2e,
        shape_bench={"s": e2e},
        attempt=attempt,
    )


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        (self.folder / "driver.cpp").write_text(
            "void launch_gpu_implementation(float*, int);\n"
        )
        (self.folder / "init.cu").write_text("__global__ void k(){}\n")
        self.agent = KernelAgent(
            agent_name="test",
            base_folder=self.folder,
            logger=DummyLogger(),
            model="m",
            gpu_model="__none__",
            gpu_sm="sm_86",
            test_code_path=self.folder / "driver.cpp",
            init_code_path=self.folder / "init.cu",
            knowledge=self.kb,
            chat=AsyncMock(),
            profiler=AsyncMock(),
            evaluator=AsyncMock(),
        )
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )

    def tearDown(self):
        self.tmp.cleanup()

    async def _initialize(self, code="__global__ void k(){}\n", e2e=1.0):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation(code, e2e)),
        ):
            await self.agent.initialize()

    async def test_initialize_commits_v0(self):
        await self._initialize(code="repaired", e2e=1.5)
        self.assertTrue((self.folder / "V0" / "init.cu").exists())
        self.assertEqual(
            (self.folder / "V0" / "init.cu").read_text(encoding="utf-8"),
            "repaired",
        )
        self.assertEqual(
            (self.folder / "init.cu").read_text(encoding="utf-8"),
            "repaired",
        )
        self.assertEqual(self.agent.version_count, 1)
        self.assertEqual(self.agent.initial_e2e, 1.5)

    async def test_vacuous_verification_is_flagged_not_hidden(self):
        """A driver that accepts an empty kernel must be reported loudly."""
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=True
        )
        await self._initialize()
        self.assertTrue(self.agent.vacuous)
        marker = self.folder / "UNVERIFIED.txt"
        self.assertTrue(marker.exists())
        self.assertIn("UNVERIFIED", marker.read_text(encoding="utf-8"))
        log = (self.folder / "optimization_log.jsonl").read_text(encoding="utf-8")
        self.assertIn("VACUOUS VERIFICATION", log)

    async def test_sound_verification_leaves_no_marker(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )
        await self._initialize()
        self.assertFalse(self.agent.vacuous)
        self.assertFalse((self.folder / "UNVERIFIED.txt").exists())

    async def test_probe_failure_does_not_block_the_run(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            side_effect=RuntimeError("compile service down")
        )
        await self._initialize()
        self.assertFalse(self.agent.vacuous)
        self.assertEqual(self.agent.version_count, 1)

    async def test_run_commits_improvements(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                side_effect=[
                    validation("candidate1", 0.5),
                    validation("candidate2", 0.4),
                ]
            ),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 3)
        self.assertTrue((self.folder / "V1" / "init.cu").exists())
        self.assertTrue((self.folder / "V2" / "init.cu").exists())

    async def test_early_stop_after_five_committed_steps(self):
        await self._initialize()
        self.agent.num_iterations = 5
        measure = AsyncMock(return_value=measurement())
        stop = AsyncMock(return_value=True)
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 5
        ), patch(
            "src.agents.selection.measure_and_route", new=measure
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                side_effect=[
                    validation("c1", 0.5),
                    validation("c2", 0.4),
                    validation("c3", 0.3),
                    validation("c4", 0.2),
                    validation("c5", 0.1),
                ]
            ),
        ), patch(
            "src.agents.selection.should_stop_early", new=stop
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 6)
        stop.assert_awaited_once()
        self.assertEqual(measure.await_count, 6)

    async def test_launcher_no_bottleneck_reprofiles_kernel(self):
        await self._initialize()
        self.agent.num_iterations = 1
        sentinel = Diagnosis(
            bottleneck=NO_LAUNCHER_BOTTLENECK,
            route=Route.LAUNCHER,
            reason="no launcher bottleneck",
            operator_type=None,
            evidence="- evidence",
            ncu_summary="",
        )
        measure = AsyncMock(
            side_effect=[measurement(Route.LAUNCHER), measurement()]
        )
        diagnose_mock = AsyncMock(side_effect=[sentinel, diagnosis()])
        with patch(
            "src.agents.selection.measure_and_route", new=measure
        ), patch(
            "src.agents.selection.diagnose", new=diagnose_mock
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertEqual(measure.await_count, 2)
        self.assertTrue(measure.await_args_list[1].kwargs["force_kernel"])
        self.assertEqual(diagnose_mock.await_count, 2)
        self.assertEqual(self.agent.version_count, 2)

    async def test_run_no_commit_below_threshold(self):
        await self._initialize()
        self.agent.num_iterations = 1
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.99)),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        self.assertFalse((self.folder / "V1").exists())

    async def test_repair_failure_continues_to_next_step(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                side_effect=[RuntimeError("repair exhausted"), validation("c", 0.5)]
            ),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 2)
        self.assertTrue((self.folder / "V1" / "init.cu").exists())

    def _loop_patches(self, choose, validations, measure=None, stop=None):
        return (
            patch(
                "src.agents.selection.measure_and_route",
                new=measure or AsyncMock(return_value=measurement()),
            ),
            patch(
                "src.agents.selection.diagnose",
                new=AsyncMock(return_value=diagnosis()),
            ),
            patch("src.agents.selection.choose_technique", new=choose),
            patch(
                "src.agents.selection.generate",
                new=AsyncMock(return_value="candidate"),
            ),
            patch(
                "src.agents.selection.repair_until_valid",
                new=AsyncMock(side_effect=validations),
            ),
            patch(
                "src.agents.selection.should_stop_early",
                new=stop or AsyncMock(return_value=False),
            ),
        )

    async def test_tried_entries_are_excluded_until_a_commit(self):
        """The same code version must never re-run an already tried entry."""
        await self._initialize()
        self.agent.num_iterations = 3
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        validations = [
            validation("c1", 0.99),  # no commit
            validation("c2", 0.50),  # commit -> new version
            validation("c3", 0.499),  # no commit (1.002x < 1.05x)
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        excluded = [set(call.kwargs["exclude"]) for call in choose.await_args_list]
        self.assertEqual(excluded[0], set())
        self.assertEqual(excluded[1], {"algorithmic_changes"})
        # the commit at step 2 started a new version: the slate is clean
        self.assertEqual(excluded[2], set())
        self.assertEqual(self.agent.version_count, 2)
        self.assertEqual(self.agent.tried_on_version, {"fused_operations"})
        entries = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] > 0
        ]
        self.assertTrue(entries)
        for entry in entries:
            self.assertEqual(entry["retry"], 0)
            self.assertEqual(entry["retry_max"], 10)
            self.assertNotIn("retry", entry["message"].lower())
            self.assertIn("vs seed", entry["message"])
        versions = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertIn("vs seed", versions[-1]["message"])

    async def test_valid_candidate_clears_failure_streak_without_commit(self):
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.technique_fails["algorithmic_changes"] = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.99)])
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertNotIn("algorithmic_changes", self.agent.technique_fails)

    async def test_commit_clears_failure_and_lesson_state(self):
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.technique_fails["stale"] = 2
        self.agent.lessons.append("stale lesson")
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.50)])
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.technique_fails, {})
        self.assertEqual(self.agent.lessons, [])

    async def test_measurement_is_reused_while_code_is_unchanged(self):
        await self._initialize()
        self.agent.num_iterations = 3
        measure = AsyncMock(return_value=measurement())
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        validations = [validation(f"c{i}", 0.99) for i in range(3)]
        patches = self._loop_patches(choose, validations, measure=measure)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        self.assertEqual(measure.await_count, 1)

    async def test_stops_when_every_category_is_closed(self):
        """A saturated kernel ends the run instead of idling to the last step."""
        await self._initialize()
        self.agent.num_iterations = 30
        kernel = self.kb.bottlenecks_for_route(Route.KERNEL)
        self.agent.diagnosed_on_version = {
            b.name: 3 for b in kernel
        }
        choose = AsyncMock()
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        choose.assert_not_awaited()
        self.assertEqual(self.agent.step_count, 1)

    async def test_category_closes_after_three_diagnoses_without_commit(self):
        await self._initialize()
        self.agent.num_iterations = 4
        diagnose_mock = AsyncMock(return_value=diagnosis())
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(name, "single", "", "g")
                for name in (
                    "algorithmic_changes",
                    "stream_compaction",
                    "fused_operations",
                    "redundant_access_elimination",
                )
            ]
        )
        validations = [validation(f"c{i}", 0.99) for i in range(4)]
        patches = self._loop_patches(choose, validations)
        with patches[0], patch(
            "src.agents.selection.diagnose", new=diagnose_mock
        ), patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        excluded = [
            dict(call.kwargs["exclude"]) for call in diagnose_mock.await_args_list
        ]
        self.assertNotIn("high_level_inefficiency", excluded[2])
        self.assertIn("high_level_inefficiency", excluded[3])

    async def test_drought_asks_the_early_stop_question(self):
        """No commit for EARLY_STOP_DROUGHT steps must still reach early stop."""
        await self._initialize()
        self.agent.num_iterations = 10
        measure = AsyncMock(return_value=measurement())
        stop = AsyncMock(return_value=True)
        names = [t.name for t in self.kb.techniques_for("high_level_inefficiency")]
        choose = AsyncMock(
            side_effect=[TechniqueChoice(n, "single", "", "g") for n in names]
        )
        validations = [validation(f"c{i}", 0.99) for i in range(10)]
        with patch("src.agents.agent.config.EARLY_STOP_MIN_STEPS", 2), patch(
            "src.agents.agent.config.EARLY_STOP_DROUGHT", 2
        ):
            patches = self._loop_patches(
                choose, validations, measure=measure, stop=stop
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                await self.agent.run()
        stop.assert_awaited_once()
        self.assertEqual(self.agent.step_count, 2)
        # the unchanged code's measurement is reused, not re-profiled
        self.assertEqual(measure.await_count, 1)
        self.assertEqual(stop.await_args.kwargs["steps_since_commit"], 2)

    async def test_declined_early_stop_is_not_re_asked_every_step(self):
        """Unchanged code gets the same answer; re-ask only as the drought doubles.

        Run l1-30step-1206-v4 asked 050 at steps 9, 10 and 11 with prompts that
        differed only in the step counters.
        """
        await self._initialize()
        self.agent.num_iterations = 9
        stop = AsyncMock(return_value=False)
        kernel = self.kb.bottlenecks_for_route(Route.KERNEL)
        names = []
        for b in kernel:
            for t in self.kb.techniques_for(b.name):
                if t.name not in names:
                    names.append(t.name)
        choose = AsyncMock(
            side_effect=[TechniqueChoice(n, "single", "", "g") for n in names[:9]]
        )
        diagnoses = [
            Diagnosis(
                bottleneck=kernel[i % len(kernel)].name,
                route=Route.KERNEL,
                reason="r",
                operator_type="gemm",
                evidence="- e",
                ncu_summary="NCU",
            )
            for i in range(9)
        ]
        validations = [validation(f"c{i}", 0.99) for i in range(9)]
        with patch("src.agents.agent.config.EARLY_STOP_MIN_STEPS", 1), patch(
            "src.agents.agent.config.EARLY_STOP_DROUGHT", 2
        ):
            patches = self._loop_patches(choose, validations, stop=stop)
            with patches[0], patch(
                "src.agents.selection.diagnose",
                new=AsyncMock(side_effect=diagnoses),
            ), patches[2], patches[3], patches[4], patches[5]:
                await self.agent.run()
        asked_at = [
            call.kwargs["steps_since_commit"] for call in stop.await_args_list
        ]
        # droughts of 2, 4, 8 - not 2, 3, 4, 5, 6, 7, 8, 9
        self.assertEqual(asked_at, [2, 4, 8])

    async def test_commit_resets_the_early_stop_schedule(self):
        await self._initialize()
        self.agent.num_iterations = 4
        stop = AsyncMock(return_value=False)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(n, "single", "", "g")
                for n in (
                    "algorithmic_changes",
                    "stream_compaction",
                    "fused_operations",
                    "redundant_access_elimination",
                )
            ]
        )
        # e2e is compared against the incumbent (1.0, then 0.50): keep the
        # non-commits clearly under the 1.05x gate.
        validations = [
            validation("c1", 0.995),
            validation("c2", 0.995),  # drought 2 -> asked
            validation("c3", 0.50),   # commit -> asked, schedule reset
            validation("c4", 0.499),  # drought 1 -> not asked
        ]
        with patch("src.agents.agent.config.EARLY_STOP_MIN_STEPS", 1), patch(
            "src.agents.agent.config.EARLY_STOP_DROUGHT", 2
        ):
            patches = self._loop_patches(choose, validations, stop=stop)
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                await self.agent.run()
        asked_at = [
            call.kwargs["steps_since_commit"] for call in stop.await_args_list
        ]
        self.assertEqual(asked_at, [2, 0])
        self.assertEqual(self.agent.version_count, 2)
        # the commit cleared the doubled threshold back to the configured one
        self.assertIsNone(self.agent.next_drought_ask)

    async def test_no_technique_stops(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=None),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        # the empty category is closed for this version; the loop went on
        self.assertEqual(
            self.agent.diagnosed_on_version["high_level_inefficiency"], 3
        )
        self.assertEqual(self.agent.step_count, 2)


if __name__ == "__main__":
    unittest.main()
