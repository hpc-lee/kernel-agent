import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]


class GateVsBestConfigTests(unittest.TestCase):
    def test_default_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps(config.SEARCH_GATE_VS_BEST))\n"
        )
        for override, expected in ((None, False), ("true", True), ("0", False)):
            env = dict(os.environ)
            env.pop("SEARCH_GATE_VS_BEST", None)
            if override is not None:
                env["SEARCH_GATE_VS_BEST"] = override
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIs(
                json.loads(result.stdout.strip()), expected
            )


class GateVsBestTests(unittest.IsolatedAsyncioTestCase):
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
        agent.evaluator.recomputes_on_repeat = AsyncMock(return_value=True)
        return agent

    async def _initialize(self, agent):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", 1.0)
            ),
        ):
            await agent.initialize()

    async def _run(self, agent, candidate_e2e, *, base=2.0, best=1.0):
        agent.num_iterations = 1
        await self._initialize(agent)
        agent.current_e2e = base
        agent.best_e2e = best
        agent.best_node_id = "V0"
        code = "__global__ void v1(){}\n"
        patches = (
            patch(
                "src.agents.selection.measure_and_route",
                new=AsyncMock(return_value=measurement()),
            ),
            patch(
                "src.agents.selection.diagnose",
                new=AsyncMock(return_value=diagnosis()),
            ),
            patch(
                "src.agents.selection.choose_technique",
                new=AsyncMock(
                    return_value=TechniqueChoice(
                        "algorithmic_changes", "single", "", "g"
                    )
                ),
            ),
            patch(
                "src.agents.selection.generate",
                new=AsyncMock(return_value=code),
            ),
            patch(
                "src.agents.selection.repair_until_valid",
                new=AsyncMock(return_value=validation(code, candidate_e2e)),
            ),
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()

    def _messages(self, agent):
        return [message for _, message in agent.agent_logger.messages]

    async def test_disabled_keeps_old_gate_logic(self):
        agent = self._make_agent()
        with patch(
            "src.agents.agent.config.SEARCH_GATE_VS_BEST", False
        ):
            await self._run(agent, 1.5, base=2.0, best=1.0)
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(agent.current_node_id, "V1")
        self.assertFalse(
            any("gate vs best" in message for message in self._messages(agent))
        )

    async def test_enabled_blocks_candidate_slower_than_global_best(self):
        agent = self._make_agent()
        with patch(
            "src.agents.agent.config.SEARCH_GATE_VS_BEST", True
        ):
            await self._run(agent, 1.5, base=2.0, best=1.0)
        self.assertEqual(agent.version_count, 1)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(agent.best_e2e, 1.0)
        self.assertTrue(
            any(
                "Step 1: gate vs best (best=1.000000ms, base=2.000000ms)"
                in message
                for message in self._messages(agent)
            )
        )

    async def test_enabled_allows_candidate_faster_than_global_best(self):
        agent = self._make_agent()
        with patch(
            "src.agents.agent.config.SEARCH_GATE_VS_BEST", True
        ):
            await self._run(agent, 0.9, base=2.0, best=1.0)
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(agent.best_node_id, "V1")
        self.assertEqual(agent.best_e2e, 0.9)

    async def test_base_equals_best_same_result_enabled_or_disabled(self):
        results = []
        for flag in (False, True):
            agent = self._make_agent()
            with patch(
                "src.agents.agent.config.SEARCH_GATE_VS_BEST", flag
            ):
                await self._run(agent, 0.9, base=1.0, best=1.0)
            results.append(
                (
                    agent.version_count,
                    agent.current_node_id,
                    agent.best_e2e,
                )
            )
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0], 2)
        # No "vs best" log when the base is already the global best.
        agent = self._make_agent()
        with patch(
            "src.agents.agent.config.SEARCH_GATE_VS_BEST", True
        ):
            await self._run(agent, 0.9, base=1.0, best=1.0)
        self.assertFalse(
            any("gate vs best" in message for message in self._messages(agent))
        )

    async def test_missing_best_degrades_to_current_baseline(self):
        agent = self._make_agent()
        with patch(
            "src.agents.agent.config.SEARCH_GATE_VS_BEST", True
        ):
            await self._run(agent, 1.5, base=2.0, best=None)
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(agent.current_node_id, "V1")
        self.assertFalse(
            any("gate vs best" in message for message in self._messages(agent))
        )


if __name__ == "__main__":
    unittest.main()
