import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import (
    COMMIT_SPEEDUP_THRESHOLD,
    KernelAgent,
    _StepLLMClock,
)
from src.agents.errors import FeedbackError, NetworkError
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.llm import NoResponseError
from src.agents.selection import (
    Diagnosis,
    EarlyStopDecision,
    Measurement,
    NO_LAUNCHER_BOTTLENECK,
    TechniqueChoice,
    Validation,
)
from src.config import config


class DummyLogger:
    def __init__(self):
        self.messages = []

    def bind(self, **kwargs):
        return self

    def _record(self, level, message):
        self.messages.append((level, str(message)))

    def info(self, message, *args, **kwargs):
        self._record("info", message)

    def warning(self, message, *args, **kwargs):
        self._record("warning", message)

    def error(self, message, *args, **kwargs):
        self._record("error", message)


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


def validation(code, e2e, attempt=1, binary=None):
    return Validation(
        code=code,
        binary_path=binary or Path("/tmp/fake.bin"),
        e2e_ms=e2e,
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
        (self.folder / "ncu_driver.cpp").write_text(
            "// ncu driver\nvoid launch_gpu_implementation(float*, int);\n"
        )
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

    def test_step_llm_clock_starts_at_the_first_call(self):
        with patch(
            "src.agents.agent.time.monotonic",
            side_effect=[100.0, 999.0],
        ) as now:
            clock = _StepLLMClock(30.0)
            self.assertEqual(clock(), 130.0)
            self.assertEqual(clock(), 130.0)
        self.assertEqual(now.call_count, 1)

    def test_step_llm_clock_without_a_budget_never_expires(self):
        clock = _StepLLMClock(0)
        self.assertIsNone(clock())
        self.assertIsNone(clock())

    async def test_initialize_gives_the_repair_loop_a_double_budget(self):
        with patch.object(config, "STEP_LLM_BUDGET_S", 30.0), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 1.0)),
        ) as repair:
            before = time.monotonic()
            await self.agent.initialize()
            after = time.monotonic()
        deadline = repair.await_args.kwargs["deadline"]
        self.assertGreaterEqual(deadline, before + 60.0)
        self.assertLessEqual(deadline, after + 60.0)

    async def test_initialize_timeout_reports_the_budget_reason(self):
        timeout = NoResponseError("seed repair did not finish")
        timeout.kb_stop = "step-budget"
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=timeout),
        ):
            with self.assertRaisesRegex(RuntimeError, "LLM time budget"):
                await self.agent.initialize()

    async def test_step_budget_starts_after_gpu_work(self):
        await self._initialize()
        self.agent.num_iterations = 1
        observed = {}

        async def measure(*args, **kwargs):
            await asyncio.sleep(0.05)  # stand-in for GPU/NCU work
            return measurement()

        async def diagnose(*args, **kwargs):
            observed["deadline"] = kwargs["deadline"]
            return diagnosis()

        started = time.monotonic()
        with patch.object(config, "STEP_LLM_BUDGET_S", 60.0), patch(
            "src.agents.selection.measure_and_route", new=measure
        ), patch("src.agents.selection.diagnose", new=diagnose), patch(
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

        # An eager clock would start at `started` and expire 50 ms sooner.
        self.assertGreaterEqual(observed["deadline"], started + 60.0 + 0.04)

    def test_harness_is_frozen_without_recording_hashes(self):
        frozen_driver = self.folder / "harness" / "driver.cpp"
        frozen_ncu = self.folder / "harness" / "ncu_driver.cpp"
        self.assertEqual(self.agent.test_code_path, frozen_driver)
        self.assertEqual(self.agent.ncu_driver_path, frozen_ncu)
        self.assertEqual(
            frozen_driver.read_text(encoding="utf-8"),
            "void launch_gpu_implementation(float*, int);\n",
        )
        meta = json.loads(
            (self.folder / "harness.json").read_text(encoding="utf-8")
        )
        self.assertIn("driver_source", meta)
        self.assertNotIn("driver_sha256", meta)
        self.assertNotIn("ncu_driver_sha256", meta)

        # Editing the source changes neither the frozen copy nor what the
        # agent compiles; the change is reported exactly once.
        (self.folder / "driver.cpp").write_text("changed\n")
        self.assertEqual(self.agent.test_code_path, frozen_driver)
        self.assertIn("launch_gpu_implementation", self.agent.test_code)
        self.agent._warn_if_harness_changed()
        self.agent._warn_if_harness_changed()
        warnings = [
            message
            for level, message in self.agent.agent_logger.messages
            if level == "warning"
        ]
        self.assertEqual(len(warnings), 1)
        self.assertIn("driver.cpp changed", warnings[0])

    async def test_commit_confirmation_rejects_a_noisy_candidate(self):
        await self._initialize()
        incumbent = self.folder / "incumbent.bin"
        incumbent.write_bytes(b"i")
        candidate = self.folder / "candidate.bin"
        candidate.write_bytes(b"c")
        self.agent.current_binary = incumbent
        self.agent.evaluator.measure_binary = AsyncMock(
            side_effect=[1.00, 0.99, 1.00, 0.99, 1.00, 0.99]
        )
        self.agent.num_iterations = 1
        with patch("src.agents.agent.config.COMMIT_CONFIRM_RUNS", 3), patch(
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
                return_value=validation("candidate", 0.5, binary=candidate)
            ),
        ):
            await self.agent.run()

        self.assertEqual(self.agent.version_count, 1)
        self.assertFalse(candidate.exists())
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        measured = [
            row
            for row in rows
            if row.get("step") == 1 and "event" not in row
        ]
        self.assertEqual(len(measured), 1)
        # The process row carries no timings; versions.jsonl holds them.
        for key in (
            "e2e_ms",
            "kernel_ms",
            "non_kernel_ms",
            "gate",
            "verified",
            "base_kernel_ms",
        ):
            self.assertNotIn(key, measured[0])
        self.assertIn("below the 1.05x gate", measured[0]["message"])

    async def test_commit_confirmation_accepts_a_real_gain(self):
        await self._initialize()
        incumbent = self.folder / "incumbent.bin"
        incumbent.write_bytes(b"i")
        candidate = self.folder / "candidate.bin"
        candidate.write_bytes(b"c")
        self.agent.current_binary = incumbent
        self.agent.evaluator.measure_binary = AsyncMock(
            side_effect=[1.0, 0.8] * 3
        )
        self.agent.num_iterations = 1
        with patch("src.agents.agent.config.COMMIT_CONFIRM_RUNS", 3), patch(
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
                return_value=validation("candidate", 0.81, binary=candidate)
            ),
        ):
            await self.agent.run()

        self.assertEqual(self.agent.version_count, 2)
        self.assertEqual(self.agent.current_binary, candidate)
        self.assertEqual(
            [
                call.args[0]
                for call in self.agent.evaluator.measure_binary.await_args_list
            ],
            [incumbent, candidate] * 3,
        )
        version_row = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(version_row["version"], 1)
        self.assertAlmostEqual(version_row["e2e_ms"], 0.8)
        # The timing split is the step-start incumbent's, not the candidate's.
        self.assertAlmostEqual(version_row["kernel_ms"], 0.9)
        self.assertAlmostEqual(version_row["non_kernel_ms"], 0.1)
        for key in ("gate", "verified", "base_kernel_ms"):
            self.assertNotIn(key, version_row)
        self.assertIn("confirmed over 3 paired runs", version_row["message"])

    async def test_early_stop_decision_is_written_to_the_log(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        stop = AsyncMock(
            return_value=EarlyStopDecision(
                stop=False,
                confidence="high",
                resource="DRAM",
                reason="saturated",
            )
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.5)], stop=stop
        )
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 1
        ), patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        decisions = [row for row in rows if row.get("event") == "early_stop"]
        self.assertEqual(len(decisions), 1)
        self.assertFalse(decisions[0]["stop"])
        self.assertEqual(decisions[0]["confidence"], "high")
        self.assertEqual(decisions[0]["resource"], "DRAM")
        self.assertEqual(decisions[0]["reason"], "saturated")
        self.assertFalse(decisions[0]["deferred"])

    async def test_step_floor_blocks_early_stop_without_settled_profile(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        stop = AsyncMock(
            return_value=EarlyStopDecision(
                stop=False, confidence="high", resource="compute", reason="x"
            )
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.5)], stop=stop
        )
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 5
        ), patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        stop.assert_not_awaited()

    async def test_settled_profile_waives_the_early_stop_step_floor(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        stop = AsyncMock(
            return_value=EarlyStopDecision(
                stop=False, confidence="high", resource="compute", reason="x"
            )
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.5)], stop=stop
        )
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 5
        ), patch(
            "src.agents.agent.config.EARLY_STOP_SETTLED_MIN_STEPS", 1
        ), patch(
            "src.agents.agent.selection.saturation_settled",
            return_value=True,
        ), patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        stop.assert_awaited_once()
        # The waived call still receives the model's operator type.
        self.assertEqual(stop.await_args.kwargs["operator_type"], "gemm")
        self.assertIn("unexplored_routes", stop.await_args.kwargs)

    async def test_settled_profile_still_respects_the_settled_floor(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        stop = AsyncMock(
            return_value=EarlyStopDecision(
                stop=False, confidence="high", resource="compute", reason="x"
            )
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.5)], stop=stop
        )
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 5
        ), patch(
            "src.agents.agent.config.EARLY_STOP_SETTLED_MIN_STEPS", 2
        ), patch(
            "src.agents.agent.selection.saturation_settled",
            return_value=True,
        ), patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        stop.assert_not_awaited()

    async def test_medium_confidence_stop_is_deferred_once_per_version(self):
        await self._initialize()
        self.agent.num_iterations = 5
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        stop = AsyncMock(
            return_value=EarlyStopDecision(
                stop=True,
                model_stop=True,
                confidence="medium",
                resource="compute",
                reason="near ceiling",
            )
        )
        patches = self._loop_patches(
            choose,
            [
                validation("c1", 0.5),  # commit -> ask at step 1
                validation("c2", 0.9),  # no commit
                validation("c3", 0.9),  # no commit, ask again at step 3
            ],
            stop=stop,
        )
        with patch(
            "src.agents.agent.config.EARLY_STOP_MIN_STEPS", 1
        ), patch(
            "src.agents.agent.config.EARLY_STOP_DROUGHT", 1
        ), patch(
            "src.agents.agent.config.EARLY_STOP_MEDIUM_GRACE_STEPS", 2
        ), patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()

        # Step 1's medium stop is deferred by 2 steps; step 3's is accepted.
        self.assertEqual(self.agent.step_count, 3)
        self.assertEqual(stop.await_count, 2)
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        decisions = [row for row in rows if row.get("event") == "early_stop"]
        self.assertEqual(len(decisions), 2)
        self.assertTrue(decisions[0]["deferred"])
        self.assertFalse(decisions[0]["stop"])
        self.assertTrue(decisions[0]["model_stop"])
        self.assertFalse(decisions[1]["deferred"])
        self.assertTrue(decisions[1]["stop"])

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
        v0 = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertNotIn("verified", v0)

    async def test_vacuous_operator_warns_the_model_and_marks_the_commit(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=True
        )
        await self._initialize()
        self.agent.num_iterations = 1
        generate = AsyncMock(return_value="candidate")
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
            "src.agents.selection.generate", new=generate
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertIn(
            "VERIFICATION WARNING",
            generate.await_args.kwargs["verification_warning"],
        )
        version_row = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(version_row["version"], 1)
        self.assertNotIn("verified", version_row)
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        measured = [
            row
            for row in rows
            if row["step"] == 1 and "event" not in row
        ]
        self.assertEqual(len(measured), 1)
        self.assertIn("committed V1", measured[0]["message"])
        self.assertIn("UNVERIFIED", measured[0]["message"])
        for key in ("e2e_ms", "kernel_ms", "non_kernel_ms", "verified"):
            self.assertNotIn(key, measured[0])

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
        # Verification is no longer recorded on artifact rows.
        v0 = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertNotIn("verified", v0)
        self.assertFalse((self.folder / "UNVERIFIED.txt").exists())
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        step0 = [
            row
            for row in rows
            if row["step"] == 0 and "event" not in row
        ]
        self.assertTrue(step0)
        for key in ("e2e_ms", "kernel_ms", "non_kernel_ms", "verified"):
            self.assertNotIn(key, step0[-1])

    async def test_unknown_verification_does_not_block_commits(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            side_effect=RuntimeError("probe unavailable")
        )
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
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        version_row = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(version_row["version"], 1)
        self.assertNotIn("verified", version_row)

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

    async def test_generation_failure_is_not_logged_as_exhausted_repairs(self):
        """A missing code block is not ten failed repairs.

        Regression: every generate/repair failure wrote "repair attempts
        exhausted (10)", even when generation never produced a candidate or the
        loop stopped after three identical errors.
        """
        await self._initialize()
        self.agent.num_iterations = 1
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        generate = AsyncMock(side_effect=FeedbackError("no ```cuda block"))
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patches[5]:
            await self.agent.run()
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertEqual(row["step"], 1)
        self.assertIn("generation failed before any candidate was validated", row["message"])
        self.assertNotIn("exhausted", row["message"])
        self.assertNotIn("repair attempts", row["message"])
        self.assertEqual(self.agent.lessons[-1].count("generation failed"), 1)
        self.assertNotIn("never passed validation", self.agent.lessons[-1])
        # C5: a failed generation is not a technique attempt and must not
        # consume this version's slot for the strategy.
        self.assertEqual(self.agent.technique_attempts, {})
        self.assertEqual(self.agent.tried_on_version, set())

    async def test_network_error_is_not_a_technique_failure(self):
        await self._initialize()
        self.agent.num_iterations = 1
        network = NetworkError("lint service unreachable after 3 attempts")
        network.kb_stop = "network-error"
        network.kb_attempts = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=network),
        ), patches[5]:
            await self.agent.run()

        self.assertEqual(self.agent.technique_fails, {})
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertIn(
            "lint/compile service failed before judging",
            self.agent.lessons[-1],
        )
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("service failed before judging", row["message"])
        self.assertNotIn("LINT", row["message"])

    async def test_diagnosis_fallback_is_marked_on_the_step_row(self):
        await self._initialize()
        self.agent.num_iterations = 1
        fallback = diagnosis()
        fallback.fallback = "no LLM answer"
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=fallback),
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
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("fallback: no LLM answer", row["message"])

    async def test_empty_generation_continues_without_a_technique_failure(self):
        await self._initialize()
        self.agent.num_iterations = 2
        empty = NoResponseError("empty answer")
        empty.kb_stop = "empty-response"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        generate = AsyncMock(side_effect=[empty, "candidate"])
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.technique_fails, {})
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "generate_llm")
        self.assertEqual(self.agent.version_count, 2)

    async def test_step_budget_fault_ends_the_step_but_continues(self):
        await self._initialize()
        self.agent.num_iterations = 2
        budget = NoResponseError("step budget")
        budget.kb_stop = "step-budget"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        generate = AsyncMock(side_effect=[budget, "candidate"])
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.technique_fails, {})
        first_step = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ][-1]
        self.assertIn("LLM time budget", first_step["message"])
        self.assertEqual(self.agent.version_count, 2)

    async def test_direction_budget_fault_does_not_trip_the_limit(self):
        await self._initialize()
        self.agent.num_iterations = 2
        budget = NoResponseError("step budget")
        budget.kb_stop = "step-budget"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        diagnose = AsyncMock(side_effect=[budget, diagnosis()])
        with patches[0], patch(
            "src.agents.selection.diagnose", new=diagnose
        ), patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.direction_failures, 0)
        self.assertEqual(self.agent.version_count, 2)

    async def test_direction_llm_fault_is_not_a_compile_error(self):
        await self._initialize()
        self.agent.num_iterations = 1
        empty = NoResponseError("empty answer")
        empty.kb_stop = "empty-response"
        patches = self._loop_patches(AsyncMock(return_value=choice()), [])
        diagnose = AsyncMock(side_effect=[empty])
        with patches[0], patch(
            "src.agents.selection.diagnose", new=diagnose
        ), patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        event = json.loads(
            (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(event["stage"], "direction_llm")
        self.assertNotIn("COMPILATION", event["error_type"])
        self.assertIn("DIRECTION", event["error_type"])
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ]
        self.assertIn("no direction chosen", rows[-1]["message"])
        self.assertNotIn("repair", rows[-1]["message"])

    async def test_failed_step_logs_the_real_stop_reason_and_repair_count(self):
        """Through the real repair loop: three identical errors, two repairs."""
        from tests.test_selection import FakeChat, FakeEvaluator

        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = FakeEvaluator(fail_times=99, same_error=True)
        self.agent.chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ), patches[5]:
            await self.agent.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ]
        final = rows[-1]
        self.assertEqual(self.agent.evaluator.calls, 3)
        self.assertEqual(len(self.agent.chat.calls), 2)
        self.assertIn("after 3 attempts", final["message"])
        self.assertIn("same error", final["message"])
        self.assertNotIn("exhausted", final["message"])
        # retry counts repairs and never exceeds the budget
        self.assertEqual((final["retry"], final["retry_max"]), (2, 10))
        self.assertEqual([r["retry"] for r in rows[:-1]], [0, 1, 2])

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

    async def _lessons_after(self, e2e_values):
        """Run one non-committing step per value; return the diagnosis history."""
        await self._initialize()
        self.agent.num_iterations = len(e2e_values)
        names = [t.name for t in self.kb.techniques_for("high_level_inefficiency")]
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(n, "single", "", "g")
                for n in names[: len(e2e_values)]
            ]
        )
        validations = [validation(f"c{i}", v) for i, v in enumerate(e2e_values)]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        return self.agent._diagnosis_history()

    async def test_faster_but_below_gate_is_not_labelled_a_failure(self):
        """A correct, faster candidate under the gate is progress, not a dead end.

        Regression: every uncommitted candidate was listed under "Failed
        candidates ... (do not repeat)". With the gate at 1.05x that also
        covered real 2-5% gains and steered the model away from a direction
        that was working.
        """
        # incumbent e2e is 1.0: 0.97 -> 1.03x faster, below the 1.05x gate
        history = await self._lessons_after([0.97])
        self.assertEqual(self.agent.version_count, 1)
        self.assertNotIn("Failed candidates", history)
        self.assertNotIn("do not repeat", history)
        self.assertIn("1.03x", history)
        self.assertIn("faster", history)
        self.assertIn("1.05x", history)
        # one timing near 1.0x is not proof: the text must not claim more
        self.assertIn("timing noise", history)
        self.assertIn("not ruled out", history)
        self.assertNotIn("direction helps", history)

    async def test_slower_candidate_is_reported_as_slower(self):
        history = await self._lessons_after([1.25])  # 0.80x
        self.assertIn("0.80x", history)
        self.assertIn("slower", history)
        self.assertNotIn("faster but", history)

    async def test_lesson_gate_follows_the_configured_threshold(self):
        with patch("src.agents.agent.COMMIT_SPEEDUP_THRESHOLD", 1.10), patch(
            "src.agents.agent.config.COMMIT_SPEEDUP_THRESHOLD", 1.10
        ):
            history = await self._lessons_after([0.93])  # 1.075x, under 1.10
        self.assertEqual(self.agent.version_count, 1)
        self.assertIn("1.1x", history)
        self.assertNotIn("1.05x", history)

    async def test_validation_failure_lesson_is_kept_distinct(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")
        )
        patches = self._loop_patches(
            choose, [RuntimeError("FAIL N=2048 offset=0 maxdiff=3.1")]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        history = self.agent._diagnosis_history()
        self.assertIn("no valid candidate was produced", history)
        self.assertNotIn("faster", history)

    async def test_no_commit_row_shows_the_speedup_against_the_gate(self):
        """1.049x and 1.051x both round to 1.05x; the row must not be ambiguous."""
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")
        )
        # incumbent 1.0 -> 1/0.9535 = 1.0488x: under the gate, prints "1.05x" at 2 dp
        patches = self._loop_patches(choose, [validation("c", 0.9535)])
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("no commit", row["message"])
        self.assertIn("speedup 1.049x", row["message"])
        self.assertIn("< 1.05x gate", row["message"])

    async def _one_real_repair_step(self, evaluator, chat):
        """One step through the real repair loop; returns the agent's fail map."""
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = evaluator
        self.agent.chat = chat
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ), patches[5]:
            await self.agent.run()
        return dict(self.agent.technique_fails)

    async def test_repair_interrupted_by_the_llm_is_not_a_technique_failure(self):
        """An LLM fault during repair says nothing about the technique.

        Two gateway hiccups would otherwise blacklist a technique whose
        candidate was validated once and never properly repaired.
        """
        from tests.test_selection import FakeChat, FakeEvaluator

        # the repair reply has no code block (also what a truncated reply yields)
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99), FakeChat(["sorry, no code"])
        )
        self.assertEqual(fails, {})

    async def test_failed_repair_request_is_not_a_technique_failure(self):
        from tests.test_selection import FakeEvaluator

        chat = AsyncMock()
        chat.complete.side_effect = RuntimeError("Exceeded max retries")
        fails = await self._one_real_repair_step(FakeEvaluator(fail_times=99), chat)
        self.assertEqual(fails, {})

    async def test_genuine_repair_failures_still_count(self):
        """Budget used up and a repeated error are real technique failures."""
        from tests.test_selection import FakeChat, FakeEvaluator

        fence = ["```cuda\nfixed;\n```"] * 10
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99, same_error=True), FakeChat(list(fence))
        )
        self.assertEqual(fails, {"algorithmic_changes": 1})

    async def test_exhausted_budget_counts_as_a_technique_failure(self):
        from tests.test_selection import FakeChat, FakeEvaluator

        fence = ["```cuda\nfixed;\n```"] * 10
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99, same_error=False), FakeChat(list(fence))
        )
        self.assertEqual(fails, {"algorithmic_changes": 1})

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

    async def test_commit_clears_per_version_state_but_keeps_failure_streaks(self):
        """A commit starts a new code version, not a new operator.

        Experiments (tried_on_version) and lessons belong to the old code and
        are dropped. A technique's validation-failure streak belongs to the
        operator: another technique committing says nothing about whether this
        one can produce a valid kernel here.
        """
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.technique_fails["stream_compaction"] = 1
        self.agent.tried_on_version.add("stream_compaction")
        self.agent.lessons.append("stale lesson")
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.50)])
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 2)
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertEqual(self.agent.lessons, [])
        self.assertEqual(self.agent.technique_fails, {"stream_compaction": 1})

    async def test_fresh_technique_dropped_after_four_implement_failures(self):
        """A fresh entry that never produces a kernel is demoted out of the menu.

        Correctness history is what protects an entry: attempts/commits keep it
        selectable, while only an implementation that has never produced a
        valid candidate reaches TECHNIQUE_IMPLEMENT_FAILURE_LIMIT.
        """
        from src.agents import selection

        bad = "algorithmic_changes"
        await self._initialize()
        self.agent.num_iterations = 9
        offered = []
        e2e = [1.0]

        async def choose(**kwargs):
            techniques, _ = selection.menu_entries(
                self.kb,
                "high_level_inefficiency",
                "sm_86",
                exclude=set(kwargs["exclude"]),
                history=kwargs["history"],
            )
            names = [t.name for t in techniques]
            offered.append(bad in names)
            pick = bad if bad in names else names[0]
            return TechniqueChoice(pick, "single", "", "g")

        async def repair(**kwargs):
            if kwargs["technique"] == bad:
                raise RuntimeError("FAIL N=2048 offset=0 maxdiff=3.1")
            e2e[0] *= 0.5  # every other technique commits a new version
            return validation(f"code-{self.agent.step_count}", e2e[0])

        patches = self._loop_patches(AsyncMock(side_effect=choose), [])
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=repair),
        ), patches[5]:
            await self.agent.run()

        # bad is offered and chosen on steps 1-4 (fails 1..4): a failed
        # implementation does not consume the version slot.  From step 5 it
        # is a fresh entry at the implement-failure limit and is dropped.
        self.assertEqual(
            offered[:5], [True, True, True, True, False]
        )
        self.assertFalse(any(offered[5:]), offered)
        self.assertNotIn(bad, self.agent.technique_attempts)
        self.assertEqual(
            self.agent.technique_fails[bad],
            selection.TECHNIQUE_IMPLEMENT_FAILURE_LIMIT,
        )
        self.assertGreaterEqual(self.agent.version_count, 5)

    async def test_failure_notes_filter_and_limit_lessons(self):
        await self._initialize()
        self.agent.lessons = [
            "step 1: COMPILATION ERROR: first",
            "step 2: numerics mismatch on the second",
            "step 3: just a slow candidate",
            "step 4: TIMEOUT after 3 s",
        ]
        # limit=3 keeps only the last three lessons, then filters by keyword.
        self.assertEqual(
            self.agent._failure_notes(limit=3),
            "- step 2: numerics mismatch on the second\n"
            "- step 4: TIMEOUT after 3 s",
        )
        all_notes = self.agent._failure_notes(limit=10)
        self.assertIn("- step 1: COMPILATION ERROR: first", all_notes)
        self.assertIn("- step 2: numerics mismatch on the second", all_notes)
        self.assertIn("- step 4: TIMEOUT after 3 s", all_notes)
        self.assertNotIn("just a slow candidate", all_notes)

    async def test_unexplored_routes_lists_then_empties(self):
        await self._initialize()
        self.agent.last_bottleneck = "high_level_inefficiency"
        text = self.agent._unexplored_routes()
        self.assertTrue(
            text.startswith("never implemented under this bottleneck: "),
            text,
        )
        self.assertRegex(text, r"\(\d+ of \d+\)$")

        names = {
            technique.name
            for technique in self.kb.techniques_for(
                "high_level_inefficiency", self.agent.gpu_sm
            )
        } | {
            combination.name
            for combination in self.kb.combinations_for(
                "high_level_inefficiency", self.agent.gpu_sm
            )
        }
        # Implemented entries are not "unexplored".
        for name in names:
            self.agent.technique_attempts[name] = 1
        self.assertEqual(self.agent._unexplored_routes(), "")

        # Entries already tried on this code version are not unexplored either.
        self.agent.technique_attempts.clear()
        self.agent.tried_on_version.update(names)
        self.assertEqual(self.agent._unexplored_routes(), "")

    async def test_compile_failure_does_not_write_tried_on_version(self):
        from tests.test_selection import FakeChat, FakeEvaluator

        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = FakeEvaluator(fail_times=99, same_error=True)
        self.agent.chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ), patches[5]:
            await self.agent.run()
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertEqual(self.agent.technique_attempts, {})
        self.assertEqual(
            self.agent.technique_fails, {"algorithmic_changes": 1}
        )

    async def test_valid_candidate_after_a_failure_resets_the_streak(self):
        """One failure then a valid candidate must not count toward the limit."""
        from src.agents import selection

        bad = "algorithmic_changes"
        await self._initialize()
        self.agent.num_iterations = 3
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(bad, "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice(bad, "single", "", "g"),
            ]
        )
        validations = [
            RuntimeError("FAIL N=2048 offset=0 maxdiff=3.1"),  # bad: fails
            validation("c2", 0.50),                             # commit
            validation("c3", 0.499),                            # bad: valid, slow
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        self.assertNotIn(bad, self.agent.technique_fails)
        techniques, _ = selection.menu_entries(
            self.kb,
            "high_level_inefficiency",
            "sm_86",
            history=self.agent._technique_history(),
        )
        self.assertIn(bad, [t.name for t in techniques])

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

    async def test_committed_version_is_profiled_once(self):
        """Early stop and the next step share the new version's profile."""
        await self._initialize()
        self.agent.num_iterations = 2
        measure = AsyncMock(return_value=measurement())
        stop = AsyncMock(return_value=False)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        validations = [
            validation("c1", 0.5),    # commit; early stop re-profiles
            validation("c2", 0.995),  # no commit, no early stop at drought 1
        ]
        with patch("src.agents.agent.config.EARLY_STOP_MIN_STEPS", 1):
            patches = self._loop_patches(
                choose, validations, measure=measure, stop=stop
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                await self.agent.run()
        stop.assert_awaited_once()
        # one profile for V0, one for the committed version (shared by the
        # early-stop question and step 2)
        self.assertEqual(measure.await_count, 2)

    async def test_generation_failure_does_not_consume_the_tried_slot(self):
        await self._initialize()
        self.agent.num_iterations = 2
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose, [validation("c2", 0.99)]
        )
        generate = AsyncMock(
            side_effect=[FeedbackError("no ```cuda block"), "candidate"]
        )
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patches[5]:
            await self.agent.run()
        excluded = [
            set(call.kwargs["exclude"]) for call in choose.await_args_list
        ]
        self.assertEqual(excluded[0], set())
        self.assertNotIn("algorithmic_changes", excluded[1])

    async def test_failed_validation_does_not_consume_the_version_slot(self):
        await self._initialize()
        self.agent.num_iterations = 2
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose,
            [RuntimeError("repair exhausted"), validation("c2", 0.99)],
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            await self.agent.run()
        excluded = [
            set(call.kwargs["exclude"]) for call in choose.await_args_list
        ]
        # A failed implementation stays selectable on the same code version.
        self.assertNotIn("algorithmic_changes", excluded[1])
        self.assertEqual(self.agent.tried_on_version, {"stream_compaction"})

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
        # the model is told what the uncommitted steps measured, not only
        # how many there were
        self.assertIn("step 1", stop.await_args.kwargs["recent_results"])
        self.assertEqual(
            stop.await_args.kwargs["commit_gate"],
            COMMIT_SPEEDUP_THRESHOLD,
        )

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
