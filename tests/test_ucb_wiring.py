import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import selector
from src.agents.agent import KernelAgent, _LoopContext
from src.agents.knowledge import KnowledgeBase
from src.agents.population import Action, Node, NodeStats
from src.agents.resume import load_state
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = (
    "SEARCH_UCB_ENABLED",
    "SEARCH_UCB_C",
    "SEARCH_UCB_EXPLORE_EVERY",
)


def _node(
    node_id,
    *,
    e2e_ms,
    action,
    code_path,
    status="committed",
    kind="committed",
    reward_sum=0.0,
    reward_count=0,
):
    node = Node(
        node_id=node_id,
        kind=kind,
        action=action,
        e2e_ms=e2e_ms,
        code_path=code_path,
        status=status,
        stats=NodeStats(
            reward_sum=reward_sum,
            reward_count=reward_count,
        ),
    ).to_dict()
    return node


class UcbConfigTests(unittest.TestCase):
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
        self.assertIs(values["SEARCH_UCB_ENABLED"], False)
        self.assertEqual(values["SEARCH_UCB_C"], 1.4)
        self.assertEqual(values["SEARCH_UCB_EXPLORE_EVERY"], 5)

    def test_env_override_and_clamp(self):
        values = self._run_config(
            {
                "SEARCH_UCB_ENABLED": "true",
                "SEARCH_UCB_C": "-0.5",
                "SEARCH_UCB_EXPLORE_EVERY": "0",
            }
        )
        self.assertIs(values["SEARCH_UCB_ENABLED"], True)
        self.assertEqual(values["SEARCH_UCB_C"], 0.0)
        self.assertEqual(values["SEARCH_UCB_EXPLORE_EVERY"], 0)
        values = self._run_config(
            {
                "SEARCH_UCB_C": "2.0",
                "SEARCH_UCB_EXPLORE_EVERY": "-3",
            }
        )
        self.assertEqual(values["SEARCH_UCB_C"], 2.0)
        self.assertEqual(values["SEARCH_UCB_EXPLORE_EVERY"], -3)


class UcbWiringTests(unittest.IsolatedAsyncioTestCase):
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

    def _write_code(self, rel_path, code):
        path = self.folder / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        return code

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

    def _ucb_nodes(self):
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        a_code = self._write_code(
            "archive/A001.cu", "__global__ void a(){}\n"
        )
        nodes = [
            _node(
                "V1",
                e2e_ms=1.0,
                action=Action.small("tiling", "compute", 1),
                code_path="V1/init.cu",
                status="committed",
                reward_sum=-4.0,
                reward_count=2,
            ),
            _node(
                "A001",
                e2e_ms=1.2,
                action=Action.small("tcgen05", "memory", 2),
                code_path="archive/A001.cu",
                status="archived",
                kind="archive",
                reward_sum=0.0,
                reward_count=0,
            ),
        ]
        return nodes, v1_code, a_code

    async def test_disabled_ucb_keeps_stage2_selector(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        agent._upsert_node(
            _node(
                "V1",
                e2e_ms=0.8,
                action=Action.small("tiling", "compute", 1),
                code_path="V1/init.cu",
            )
        )
        agent.version_count = 2
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.step_count = 2
        ctx = _LoopContext(
            current_code=(self.folder / "V0" / "init.cu").read_text(),
            current_e2e=1.0,
            measurement_cache={},
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_ENABLED", False
        ), patch(
            "src.agents.agent.selector.select_node_ucb",
            side_effect=AssertionError("ucb must not run when disabled"),
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "V1")
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(ctx.current_code, v1_code)

    async def test_enabled_ucb_explores_then_exploits_best(self):
        agent = self._make_agent()
        await self._initialize(agent)
        nodes, _v1_code, a_code = self._ucb_nodes()
        agent.nodes = nodes
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 1.0
        agent.step_count = 2
        ctx = _LoopContext(
            current_code="__global__ void v1(){}\n",
            current_e2e=1.0,
            measurement_cache={},
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_EXPLORE_EVERY", 2
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_C", 1.4
        ), patch(
            "src.agents.agent.selector.select_node",
            side_effect=AssertionError("stage2 selector must be replaced"),
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "A001")
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(ctx.current_code, a_code)

        agent.step_count = 3
        ctx2 = _LoopContext(
            current_code=a_code,
            current_e2e=1.2,
            measurement_cache={},
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_EXPLORE_EVERY", 2
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_C", 1.4
        ), patch(
            "src.agents.agent.selector.select_node",
            side_effect=AssertionError("stage2 selector must be replaced"),
        ):
            chosen2 = agent._monitor_begin_step(ctx2)
        self.assertEqual(chosen2, "V1")
        self.assertEqual(agent.current_node_id, "V1")

    async def test_enabled_ucb_keeps_fallback_hold_priority(self):
        agent = self._make_agent()
        await self._initialize(agent)
        nodes, _v1_code, a_code = self._ucb_nodes()
        agent.nodes = nodes
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 1.0
        agent.step_count = 6
        agent.monitor.mark_fallback(5, "A001")
        ctx = _LoopContext(
            current_code="__global__ void v1(){}\n",
            current_e2e=1.0,
            measurement_cache={},
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_UCB_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ), patch(
            "src.agents.agent.selector.select_node_ucb",
            side_effect=AssertionError("hold must bypass UCB"),
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "A001")
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(ctx.current_code, a_code)
        self.assertEqual(agent.monitor.last_fallback_step, 5)

    async def test_commit_records_committed_reward_on_base_node(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(
            choose, [validation("__global__ void v1(){}\n", 0.8)]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()
        v0 = agent._find_node("V0")
        self.assertEqual(v0["stats"]["reward_count"], 1)
        expected = selector.grade_reward(
            outcome="committed", speedup=1.25
        )
        self.assertAlmostEqual(v0["stats"]["reward_sum"], expected)
        self.assertEqual(v0["stats"]["attempts"], 1)
        self.assertEqual(v0["stats"]["commits"], 1)
        state = load_state(self.folder)
        saved_v0 = next(
            node for node in state.nodes if node["node_id"] == "V0"
        )
        self.assertEqual(saved_v0["stats"]["reward_count"], 1)
        self.assertAlmostEqual(saved_v0["stats"]["reward_sum"], expected)

    async def test_no_commit_records_near_miss_reward(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(
            choose, [validation("__global__ void v1(){}\n", 0.99)]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()
        v0 = agent._find_node("V0")
        self.assertEqual(v0["stats"]["reward_count"], 1)
        self.assertAlmostEqual(
            v0["stats"]["reward_sum"], selector.REWARD_NO_COMMIT
        )
        self.assertEqual(v0["stats"]["attempts"], 1)
        self.assertEqual(v0["stats"]["commits"], 0)

    async def test_record_reward_preserves_old_stats_and_skips_missing(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.nodes[0]["stats"] = {"attempts": 2, "commits": 1}
        agent._record_node_reward("V0", outcome="no_commit")
        stats = agent._find_node("V0")["stats"]
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["commits"], 1)
        self.assertEqual(stats["reward_count"], 1)
        self.assertAlmostEqual(stats["reward_sum"], 0.05)
        # Missing nodes are ignored without raising.
        agent._record_node_reward("V999", outcome="committed", speedup=2.0)
        agent._record_node_reward(None, outcome="no_commit")


if __name__ == "__main__":
    unittest.main()
