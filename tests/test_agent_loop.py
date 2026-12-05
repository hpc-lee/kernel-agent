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
        selection_excerpt="selection",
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
        self.assertEqual(self.agent.version_count, 1)
        self.assertEqual(self.agent.initial_e2e, 1.5)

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


if __name__ == "__main__":
    unittest.main()
