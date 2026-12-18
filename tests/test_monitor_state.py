import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import selector
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.resume import load_state
from tests.test_agent_loop import DummyLogger, validation

ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = (
    "SEARCH_MONITOR_ENABLED",
    "SEARCH_PLATEAU_WINDOW",
    "SEARCH_PLATEAU_NOISE_FLOOR",
    "SEARCH_PLATEAU_MIN_STEPS",
    "SEARCH_FALLBACK_HOLD_STEPS",
    "SEARCH_HEADROOM_MIN_GAP",
    "SEARCH_HEADROOM_MAX_SLOWDOWN",
)


class MonitorConfigTests(unittest.TestCase):
    def _run_config(self, overrides=None):
        env = dict(os.environ)
        for key in CONFIG_KEYS:
            env.pop(key, None)
        env.update(overrides or {})
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "keys = " + repr(CONFIG_KEYS) + "\n"
            "print(json.dumps({k: getattr(config, k) for k in keys}))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_defaults(self):
        values = self._run_config()
        self.assertIs(values["SEARCH_MONITOR_ENABLED"], False)
        self.assertEqual(values["SEARCH_PLATEAU_WINDOW"], 3)
        self.assertEqual(values["SEARCH_PLATEAU_NOISE_FLOOR"], 0.015)
        self.assertEqual(values["SEARCH_PLATEAU_MIN_STEPS"], 10)
        self.assertEqual(values["SEARCH_FALLBACK_HOLD_STEPS"], 10)
        self.assertEqual(values["SEARCH_HEADROOM_MIN_GAP"], 2)
        self.assertEqual(values["SEARCH_HEADROOM_MAX_SLOWDOWN"], 1.5)

    def test_env_override_and_clamps(self):
        values = self._run_config(
            {
                "SEARCH_MONITOR_ENABLED": "yes",
                "SEARCH_PLATEAU_WINDOW": "0",
                "SEARCH_PLATEAU_NOISE_FLOOR": "-1",
                "SEARCH_PLATEAU_MIN_STEPS": "0",
                "SEARCH_FALLBACK_HOLD_STEPS": "-3",
                "SEARCH_HEADROOM_MIN_GAP": "-2",
                "SEARCH_HEADROOM_MAX_SLOWDOWN": "0.5",
            }
        )
        self.assertIs(values["SEARCH_MONITOR_ENABLED"], True)
        self.assertEqual(values["SEARCH_PLATEAU_WINDOW"], 1)
        self.assertEqual(values["SEARCH_PLATEAU_NOISE_FLOOR"], 0.0)
        self.assertEqual(values["SEARCH_PLATEAU_MIN_STEPS"], 1)
        self.assertEqual(values["SEARCH_FALLBACK_HOLD_STEPS"], 0)
        self.assertEqual(values["SEARCH_HEADROOM_MIN_GAP"], 0)
        self.assertEqual(values["SEARCH_HEADROOM_MAX_SLOWDOWN"], 1.0)


class MonitorStateTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_agent_initializes_monitor_from_config(self):
        agent = self._make_agent()
        self.assertIsInstance(agent.monitor, selector.PlateauState)
        self.assertEqual(agent.monitor.window, 3)
        self.assertEqual(agent.monitor.noise_floor, 0.015)
        self.assertEqual(agent.monitor.min_steps_without_commit, 10)
        self.assertEqual(agent.node_scopes, {})

    async def test_monitor_and_node_scopes_roundtrip(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.monitor.observe(1, 1.0, False)
        agent.monitor.observe(2, 0.95, False)
        agent.monitor.observe(2, 0.94, False)
        agent.monitor.mark_fallback(2)
        agent.node_scopes = {
            "V0": {
                "tried_on_version": ["algorithmic_changes"],
                "version_attempts": {"algorithmic_changes": 2},
                "stale_bottlenecks": ["memory"],
            },
            "A001": {"tried_on_version": [], "version_attempts": {}},
        }
        agent._save_state(3)

        state = load_state(self.folder)
        self.assertEqual(state.monitor, agent.monitor.to_dict())
        self.assertEqual(state.node_scopes, agent.node_scopes)

        resumed = self._make_agent()
        await resumed.initialize(resume=True)
        self.assertEqual(resumed.monitor, agent.monitor)
        self.assertEqual(resumed.node_scopes, agent.node_scopes)
        # A second checkpoint preserves the restored monitor/scopes too.
        saved = load_state(self.folder)
        self.assertEqual(saved.monitor, agent.monitor.to_dict())
        self.assertEqual(saved.node_scopes, agent.node_scopes)

    async def test_old_checkpoint_without_monitor_fields_uses_config_defaults(
        self,
    ):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.monitor.observe(1, 1.0, True)
        agent.monitor.mark_fallback(1)
        agent.node_scopes = {"V0": {"tried_on_version": ["x"]}}
        agent._save_state(2)

        path = self.folder / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("monitor")
        payload.pop("node_scopes")
        path.write_text(json.dumps(payload), encoding="utf-8")

        old = load_state(self.folder)
        self.assertEqual(old.monitor, {})
        self.assertEqual(old.node_scopes, {})

        with patch(
            "src.agents.agent.config.SEARCH_PLATEAU_WINDOW", 5
        ), patch(
            "src.agents.agent.config.SEARCH_PLATEAU_NOISE_FLOOR", 0.02
        ), patch(
            "src.agents.agent.config.SEARCH_PLATEAU_MIN_STEPS", 7
        ):
            resumed = self._make_agent()
            await resumed.initialize(resume=True)
        self.assertEqual(
            resumed.monitor,
            selector.PlateauState(
                window=5, noise_floor=0.02, min_steps_without_commit=7
            ),
        )
        self.assertEqual(resumed.node_scopes, {})


if __name__ == "__main__":
    unittest.main()
