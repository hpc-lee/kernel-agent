import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import selection
from src.agents.agent import KernelAgent, _LoopContext
from src.agents.knowledge import KnowledgeBase
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]


class RotateOnExplorationConfigTests(unittest.TestCase):
    def test_default_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps(config.SEARCH_ROTATE_ON_EXPLORATION))\n"
        )
        for override, expected in ((None, False), ("true", True), ("0", False)):
            env = dict(os.environ)
            env.pop("SEARCH_ROTATE_ON_EXPLORATION", None)
            if override is not None:
                env["SEARCH_ROTATE_ON_EXPLORATION"] = override
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIs(json.loads(result.stdout.strip()), expected)


class RotateOnExplorationTests(unittest.IsolatedAsyncioTestCase):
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
        return agent

    async def _initialize(self, agent):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", 1.0)
            ),
        ):
            await agent.initialize()

    def _ctx(self):
        return _LoopContext(
            current_code="__global__ void k(){}\n",
            current_e2e=1.0,
            measurement_cache={},
            reference_line="",
        )

    def _menu_names(self):
        techniques, combinations = selection.menu_entries(
            self.kb, diagnosis().bottleneck, "sm_86"
        )
        return [item.name for item in techniques] + [
            item.name for item in combinations
        ]

    async def _exhausted_for(self, agent):
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        with patch(
            "src.agents.selection.choose_technique", new=choose
        ):
            await agent._choose_under(
                self._ctx(), diagnosis(), measurement(), False
            )
        return choose.await_args.kwargs["exhausted"]

    async def test_exploration_base_excludes_tried_techniques(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.current_node_id = "A001"
        agent.best_node_id = "V1"
        agent.node_scopes = {
            "A001": {"tried_on_version": ["algorithmic_changes"]}
        }
        with patch(
            "src.agents.agent.config.SEARCH_ROTATE_ON_EXPLORATION", True
        ):
            exhausted = await self._exhausted_for(agent)
        self.assertIn("algorithmic_changes", exhausted)
        self.assertTrue(
            any(
                "rotates away from tried techniques" in message
                for _, message in agent.agent_logger.messages
            )
        )

    async def test_base_equal_to_best_does_not_merge_tried(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.current_node_id = "V1"
        agent.best_node_id = "V1"
        agent.node_scopes = {
            "V1": {"tried_on_version": ["algorithmic_changes"]}
        }
        with patch(
            "src.agents.agent.config.SEARCH_ROTATE_ON_EXPLORATION", True
        ):
            exhausted = await self._exhausted_for(agent)
        self.assertNotIn("algorithmic_changes", exhausted)

    async def test_disabled_does_not_merge_tried_on_exploration(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.current_node_id = "A001"
        agent.best_node_id = "V1"
        agent.node_scopes = {
            "A001": {"tried_on_version": ["algorithmic_changes"]}
        }
        with patch(
            "src.agents.agent.config.SEARCH_ROTATE_ON_EXPLORATION", False
        ):
            exhausted = await self._exhausted_for(agent)
        self.assertNotIn("algorithmic_changes", exhausted)

    async def test_all_tried_falls_back_without_empty_menu(self):
        agent = self._make_agent()
        await self._initialize(agent)
        menu = self._menu_names()
        self.assertGreater(len(menu), 1)
        agent.current_node_id = "A001"
        agent.best_node_id = "V1"
        agent.node_scopes = {"A001": {"tried_on_version": menu}}
        with patch(
            "src.agents.agent.config.SEARCH_ROTATE_ON_EXPLORATION", True
        ):
            exhausted = await self._exhausted_for(agent)
        for name in menu:
            self.assertNotIn(name, exhausted)
        self.assertTrue(
            any(
                level == "warning" and "not rotating" in message
                for level, message in agent.agent_logger.messages
            )
        )

    async def test_live_tried_and_version_attempts_are_merged(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.current_node_id = "A001"
        agent.best_node_id = "V1"
        agent.tried_on_version = {"algorithmic_changes"}
        agent.version_attempts = {
            "redundant_computation_elimination": 1
        }
        with patch(
            "src.agents.agent.config.SEARCH_ROTATE_ON_EXPLORATION", True
        ):
            exhausted = await self._exhausted_for(agent)
        self.assertIn("algorithmic_changes", exhausted)
        self.assertIn("redundant_computation_elimination", exhausted)


if __name__ == "__main__":
    unittest.main()
