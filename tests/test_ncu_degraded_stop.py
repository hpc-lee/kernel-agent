import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import attribution as attr
from src.agents.agent import KernelAgent, _LoopContext
from src.agents.errors import NcuError
from src.agents.knowledge import KnowledgeBase
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]


class NcuDegradedStopConfigTests(unittest.TestCase):
    def test_defaults_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps({"
            "'enabled': config.NCU_DEGRADED_STOP,"
            "'failures': config.NCU_DEGRADED_STOP_FAILURES,"
            "'stale': config.NCU_DEGRADED_STOP_STALE_ROUNDS}))\n"
        )
        env = dict(os.environ)
        for key in (
            "NCU_DEGRADED_STOP",
            "NCU_DEGRADED_STOP_FAILURES",
            "NCU_DEGRADED_STOP_STALE_ROUNDS",
        ):
            env.pop(key, None)
        default = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(default["enabled"], True)
        self.assertEqual(default["failures"], 5)
        self.assertEqual(default["stale"], 1)
        env.update(
            {
                "NCU_DEGRADED_STOP": "false",
                "NCU_DEGRADED_STOP_FAILURES": "3",
                "NCU_DEGRADED_STOP_STALE_ROUNDS": "2",
            }
        )
        overridden = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(overridden["enabled"], False)
        self.assertEqual(overridden["failures"], 3)
        self.assertEqual(overridden["stale"], 2)
        env.update(
            {
                "NCU_DEGRADED_STOP_FAILURES": "0",
                "NCU_DEGRADED_STOP_STALE_ROUNDS": "-1",
            }
        )
        clamped = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertEqual(clamped["failures"], 1)
        self.assertEqual(clamped["stale"], 0)


class NcuDegradedStopReasonTests(unittest.TestCase):
    def _reason(self, **overrides):
        kwargs = {
            "ncu_failures": 5,
            "reference_ms": 2.0,
            "current_e2e": 1.5,
            "stale_rounds": 1,
            "failures": 5,
            "stale_rounds_limit": 1,
        }
        kwargs.update(overrides)
        return attr.ncu_degraded_stop_reason(**kwargs)

    def test_all_four_conditions_required(self):
        self.assertEqual(self._reason(ncu_failures=4), "")
        self.assertEqual(self._reason(reference_ms=None), "")
        self.assertEqual(self._reason(reference_ms=0.0), "")
        self.assertEqual(self._reason(current_e2e=2.5), "")
        self.assertEqual(self._reason(current_e2e=None), "")
        self.assertEqual(self._reason(stale_rounds=0), "")
        self.assertEqual(self._reason(stale_rounds_limit=2), "")

    def test_boundaries_stop_with_three_evidences(self):
        self.assertTrue(self._reason(current_e2e=2.0))
        self.assertTrue(self._reason(stale_rounds=2, stale_rounds_limit=2))
        reason = self._reason()
        self.assertIn("NCU 持续失败", reason)
        self.assertIn("已达参考时间", reason)
        self.assertIn("无新提交", reason)
        self.assertIn("PyTorch eager (TF32)", reason)


class NcuDegradedStopWiringTests(unittest.IsolatedAsyncioTestCase):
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

    def tearDown(self):
        self.tmp.cleanup()

    def _make_agent(self):
        agent = KernelAgent(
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
        agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )
        return agent

    async def _initialize(self, agent):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", 1.0)
            ),
        ):
            await agent.initialize()

    def _ctx(self, e2e=1.0):
        return _LoopContext(
            current_code="__global__ void k(){}\n",
            current_e2e=e2e,
            measurement_cache={},
        )

    def _stops(self):
        path = self.folder / "stops.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def _set_conditions(self, agent):
        agent.step_count = 2
        agent.reference_ms = 2.0
        agent.faults.ncu = 5
        agent.stale.count = 1

    async def test_all_conditions_stop_without_measuring(self):
        agent = self._make_agent()
        await self._initialize(agent)
        self._set_conditions(agent)
        measure = AsyncMock(
            side_effect=AssertionError("measure must not run on stop")
        )
        with patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP", True
        ), patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP_FAILURES", 5
        ), patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP_STALE_ROUNDS", 1
        ):
            result = await agent._direction_phase(self._ctx(1.5), measure)
        self.assertEqual(result, "stop")
        self.assertEqual(measure.await_count, 0)
        stops = self._stops()
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]["step"], 2)
        self.assertIn("NCU 持续失败", stops[0]["reason"])
        self.assertIn("已达参考时间", stops[0]["reason"])
        self.assertIn("无新提交", stops[0]["reason"])

    async def test_switch_off_does_not_stop(self):
        agent = self._make_agent()
        await self._initialize(agent)
        self._set_conditions(agent)
        agent.step_count = 2
        measure = AsyncMock(return_value=measurement())
        with patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP", False
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=None),
        ):
            result = await agent._direction_phase(self._ctx(1.5), measure)
        self.assertNotEqual(result, "stop")
        self.assertEqual(measure.await_count, 1)
        self.assertEqual(self._stops(), [])

    async def test_ncu_failure_crossing_threshold_stops(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 2
        agent.reference_ms = 2.0
        agent.faults.ncu = 4
        agent.stale.count = 1
        measure = AsyncMock(side_effect=NcuError("ncu collection failed"))
        with patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP", True
        ), patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP_FAILURES", 5
        ), patch(
            "src.agents.agent.config.NCU_DEGRADED_STOP_STALE_ROUNDS", 1
        ):
            result = await agent._direction_phase(self._ctx(1.5), measure)
        self.assertEqual(result, "stop")
        self.assertEqual(agent.faults.ncu, 5)
        stops = self._stops()
        self.assertEqual(len(stops), 1)
        self.assertIn("NCU 持续失败", stops[0]["reason"])


if __name__ == "__main__":
    unittest.main()
