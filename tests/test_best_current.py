import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.resume import load_state
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)


class BestCurrentTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        (self.folder / "driver.cpp").write_text(
            "void launch_gpu_implementation(float*, int);\n"
        )
        (self.folder / "init.cu").write_text(
            "__global__ void k(){}\n"
        )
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
        agent.evaluator.recomputes_on_repeat = AsyncMock(return_value=True)
        return agent

    async def _initialize(self, agent, e2e=1.0):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", e2e)
            ),
        ):
            await agent.initialize()

    def _loop_patches(self, choose, validations):
        return (
            patch(
                "src.agents.selection.measure_and_route",
                new=AsyncMock(return_value=measurement()),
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
        )

    async def test_initialize_initializes_v0_best_and_current(self):
        agent = self._make_agent()
        await self._initialize(agent, e2e=1.0)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(agent.best_node_id, "V0")
        self.assertEqual(agent.best_e2e, 1.0)
        state = load_state(self.folder)
        self.assertEqual(state.current_node_id, "V0")
        self.assertEqual(state.best_node_id, "V0")
        self.assertEqual(state.best_e2e, 1.0)

    async def test_commit_updates_current_and_best(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent, e2e=1.0)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g")
            ]
        )
        patches = self._loop_patches(
            choose, [validation("__global__ void v1(){}\n", 0.8)]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(agent.best_node_id, "V1")
        self.assertEqual(agent.best_e2e, 0.8)
        state = load_state(self.folder)
        self.assertEqual(state.current_node_id, "V1")
        self.assertEqual(state.best_node_id, "V1")
        self.assertEqual(state.best_e2e, 0.8)
        messages = [
            message for _, message in agent.agent_logger.messages
        ]
        self.assertTrue(
            any(
                "Best result:" in message
                and "V1/init.cu" in message
                and "0.800000" in message
                for message in messages
            ),
            messages,
        )

    async def test_best_points_to_global_minimum_not_latest(self):
        agent = self._make_agent()
        agent.num_iterations = 5
        await self._initialize(agent, e2e=1.0)
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code="__global__ void v1(){}\n",
            e2e_ms=0.5,
            message="v1",
        )
        artifacts.commit_version(
            self.folder,
            step=2,
            version=2,
            code="__global__ void v2(){}\n",
            e2e_ms=0.8,
            message="v2",
        )
        agent.version_count = 3
        agent.step_count = 2
        agent.current_e2e = 0.8
        agent._save_state(3)
        self.assertEqual(agent.current_node_id, "V2")
        self.assertEqual(agent.best_node_id, "V1")
        self.assertEqual(agent.best_e2e, 0.5)
        state = load_state(self.folder)
        self.assertEqual(state.current_node_id, "V2")
        self.assertEqual(state.best_node_id, "V1")
        self.assertEqual(state.best_e2e, 0.5)

        # Missing persisted best fields fall back to _best_committed().
        path = self.folder / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("best_node_id")
        payload.pop("best_e2e")
        payload.pop("current_node_id")
        payload.pop("nodes")
        path.write_text(json.dumps(payload), encoding="utf-8")
        resumed = self._make_agent()
        resumed.num_iterations = 5
        await resumed.initialize(resume=True)
        self.assertEqual(resumed.current_node_id, "V2")
        self.assertEqual(resumed.best_node_id, "V1")
        self.assertEqual(resumed.best_e2e, 0.5)

    async def test_run_output_prefers_persisted_best(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent, e2e=1.0)
        v1 = self.folder / "V1"
        v1.mkdir()
        (v1 / "init.cu").write_text("__global__ void v1(){}\n")
        agent.best_node_id = "V1"
        agent.best_e2e = 0.42
        with patch.object(
            agent, "_run_one_step", new=AsyncMock(return_value="advance")
        ):
            await agent.run()
        messages = [
            message for _, message in agent.agent_logger.messages
        ]
        self.assertTrue(
            any(
                "Best result:" in message
                and "V1/init.cu" in message
                and "0.420000" in message
                for message in messages
            ),
            messages,
        )

    async def test_run_output_falls_back_for_invalid_or_missing_best(self):
        agent = self._make_agent()
        await self._initialize(agent, e2e=1.0)
        for bad_id, bad_e2e in (
            ("garbage", 99.0),
            ("V99", 99.0),
            (None, 99.0),
            ("V0", None),
        ):
            agent.agent_logger.messages.clear()
            agent.best_node_id = bad_id
            agent.best_e2e = bad_e2e
            agent.num_iterations = 1
            agent.step_count = 0
            with patch.object(
                agent,
                "_run_one_step",
                new=AsyncMock(return_value="advance"),
            ):
                await agent.run()
            messages = [
                message for _, message in agent.agent_logger.messages
            ]
            self.assertTrue(
                any(
                    "Best result:" in message
                    and "V0/init.cu" in message
                    and "1.000000" in message
                    and "99.000000" not in message
                    for message in messages
                ),
                (bad_id, bad_e2e, messages),
            )


if __name__ == "__main__":
    unittest.main()
