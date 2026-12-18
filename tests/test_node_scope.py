import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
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


def _node(node_id, *, e2e_ms, action, parent=None, step=0):
    return Node(
        node_id=node_id,
        kind="committed",
        parent=parent,
        action=action,
        step=step,
        e2e_ms=e2e_ms,
        code_path=f"{node_id}/init.cu",
        status="committed",
        stats=NodeStats(),
    ).to_dict()


class NodeScopeTests(unittest.IsolatedAsyncioTestCase):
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

    async def _initialize(self, agent):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", 1.0)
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

    def _set_live(
        self,
        agent,
        *,
        tried=(),
        attempts=None,
        stale=(),
        lessons=(),
        stale_count=0,
        stale_diagnoses=(),
    ):
        agent.tried_on_version = set(tried)
        agent.version_attempts = dict(attempts or {})
        agent.stale_bottlenecks = set(stale)
        agent.lessons = list(lessons)
        agent.stale.count = stale_count
        agent.stale.diagnoses = set(stale_diagnoses)

    def _assert_live_empty(self, agent):
        self.assertEqual(agent.tried_on_version, set())
        self.assertEqual(agent.version_attempts, {})
        self.assertEqual(agent.stale_bottlenecks, set())
        self.assertEqual(agent.lessons, [])
        self.assertEqual(agent.stale.count, 0)
        self.assertEqual(agent.stale.diagnoses, set())

    async def test_store_and_switch_roundtrip_between_nodes(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.current_node_id = "V0"
        self._set_live(
            agent,
            tried=("t1", "t2"),
            attempts={"t1": 2, "t2": 1},
            stale=("b1",),
            lessons=("lesson a", "lesson b"),
            stale_count=2,
            stale_diagnoses=("b1", "b2"),
        )
        agent.continuation.pending = ("choice", "diagnosis")
        agent.continuation.rounds = 2
        agent.continuation.analysis = "old analysis"

        agent._switch_node_scope("V0", "V1")
        self.assertEqual(
            agent.node_scopes["V0"],
            {
                "tried_on_version": ["t1", "t2"],
                "version_attempts": {"t1": 2, "t2": 1},
                "stale_bottlenecks": ["b1"],
                "lessons": ["lesson a", "lesson b"],
                "stale_rounds": {
                    "count": 2,
                    "diagnoses": ["b1", "b2"],
                },
                "large_step_count": 0,
            },
        )
        self._assert_live_empty(agent)
        self.assertIsNone(agent.continuation.pending)
        self.assertEqual(agent.continuation.rounds, 0)
        self.assertEqual(agent.continuation.analysis, "")

        self._set_live(
            agent,
            tried=("t3",),
            attempts={"t3": 1},
            stale=("b3",),
            lessons=("lesson c",),
            stale_count=1,
            stale_diagnoses=("b3",),
        )
        agent._switch_node_scope("V1", "V0")
        self.assertEqual(
            agent.node_scopes["V1"]["tried_on_version"], ["t3"]
        )
        self.assertEqual(agent.tried_on_version, {"t1", "t2"})
        self.assertEqual(agent.version_attempts, {"t1": 2, "t2": 1})
        self.assertEqual(agent.stale_bottlenecks, {"b1"})
        self.assertEqual(agent.lessons, ["lesson a", "lesson b"])
        self.assertEqual(agent.stale.count, 2)
        self.assertEqual(agent.stale.diagnoses, {"b1", "b2"})

    async def test_load_missing_or_partial_scope_initializes_defaults(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.node_scopes = {
            "V1": {"tried_on_version": ["only"]},
        }
        agent._load_node_scope("V1")
        self.assertEqual(agent.tried_on_version, {"only"})
        self.assertEqual(agent.version_attempts, {})
        self.assertEqual(agent.stale_bottlenecks, set())
        self.assertEqual(agent.lessons, [])
        self.assertEqual(agent.stale.count, 0)
        self.assertEqual(agent.stale.diagnoses, set())

        self._set_live(
            agent,
            tried=("x",),
            attempts={"x": 1},
            stale=("y",),
            lessons=("z",),
            stale_count=1,
            stale_diagnoses=("y",),
        )
        agent._load_node_scope("V-missing")
        self._assert_live_empty(agent)

    async def test_store_defaults_to_current_node_and_skips_without_node(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.node_scopes = {}
        agent.current_node_id = "V0"
        self._set_live(
            agent,
            tried=("t1",),
            attempts={"t1": 1},
            stale=("b1",),
            lessons=("l1",),
            stale_count=1,
            stale_diagnoses=("b1",),
        )
        agent._store_node_scope()
        self.assertIn("V0", agent.node_scopes)
        self.assertEqual(agent.node_scopes["V0"]["tried_on_version"], ["t1"])

        empty = self._make_agent()
        empty.version_count = 0
        empty.current_node_id = None
        empty._store_node_scope()
        self.assertEqual(empty.node_scopes, {})

    async def test_commit_saves_old_base_scope_and_clears_live(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        self._set_live(
            agent,
            tried=("pre_tried",),
            attempts={"pre_tried": 2},
            stale=("pre_stale",),
            lessons=("pre lesson",),
            stale_count=2,
            stale_diagnoses=("pre_stale", "other"),
        )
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
        self.assertEqual(agent.current_node_id, "V1")
        self._assert_live_empty(agent)
        scope_v0 = agent.node_scopes["V0"]
        self.assertIn("pre_tried", scope_v0["tried_on_version"])
        self.assertIn(
            "algorithmic_changes", scope_v0["tried_on_version"]
        )
        self.assertEqual(
            scope_v0["version_attempts"].get("pre_tried"), 2
        )
        self.assertIn("pre lesson", scope_v0["lessons"])
        self.assertIn("pre_stale", scope_v0["stale_bottlenecks"])
        self.assertEqual(scope_v0["stale_rounds"]["count"], 2)
        self.assertIn(
            "pre_stale", scope_v0["stale_rounds"]["diagnoses"]
        )
        # The new committed node starts with an empty scope.
        self.assertEqual(
            agent.node_scopes["V1"],
            {
                "tried_on_version": [],
                "version_attempts": {},
                "stale_bottlenecks": [],
                "lessons": [],
                "stale_rounds": {"count": 0, "diagnoses": []},
                "large_step_count": 0,
            },
        )

    async def test_save_load_restore_restores_active_scope(self):
        agent = self._make_agent()
        await self._initialize(agent)
        self._set_live(
            agent,
            tried=("t1",),
            attempts={"t1": 1},
            stale=("b1",),
            lessons=("l1",),
            stale_count=1,
            stale_diagnoses=("b1",),
        )
        agent.node_scopes["V1"] = {
            "tried_on_version": ["other"],
            "version_attempts": {"other": 3},
            "stale_bottlenecks": [],
            "lessons": ["other lesson"],
            "stale_rounds": {"count": 0, "diagnoses": []},
        }
        agent._save_state(2)
        state = load_state(self.folder)
        self.assertEqual(
            state.node_scopes["V0"]["tried_on_version"], ["t1"]
        )
        self.assertEqual(
            state.node_scopes["V1"]["tried_on_version"], ["other"]
        )

        resumed = self._make_agent()
        await resumed.initialize(resume=True)
        self.assertEqual(resumed.current_node_id, "V0")
        self.assertEqual(resumed.node_scopes, state.node_scopes)
        self.assertEqual(resumed.tried_on_version, {"t1"})
        self.assertEqual(resumed.version_attempts, {"t1": 1})
        self.assertEqual(resumed.stale_bottlenecks, {"b1"})
        self.assertEqual(resumed.lessons, ["l1"])
        self.assertEqual(resumed.stale.count, 1)
        self.assertEqual(resumed.stale.diagnoses, {"b1"})
        self.assertEqual(
            load_state(self.folder).node_scopes["V0"]["tried_on_version"],
            ["t1"],
        )

    async def test_monitor_switch_saves_and_loads_node_scope(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v1_code = "__global__ void v1(){}\n"
        (self.folder / "V1").mkdir()
        (self.folder / "V1" / "init.cu").write_text(
            v1_code, encoding="utf-8"
        )
        agent._upsert_node(
            _node(
                "V1",
                e2e_ms=0.8,
                action=Action.small("tiling", "memory", 1),
                parent="V0",
                step=1,
            )
        )
        agent.version_count = 2
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.step_count = 2
        self._set_live(
            agent,
            tried=("v0_tried",),
            attempts={"v0_tried": 1},
            lessons=("v0 lesson",),
        )
        agent.continuation.pending = ("choice", "diag")
        agent.continuation.analysis = "v0 analysis"
        ctx = _LoopContext(
            current_code=(self.folder / "V0" / "init.cu").read_text(
                encoding="utf-8"
            ),
            current_e2e=1.0,
            measurement_cache={},
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "V1")
        self.assertEqual(agent.node_scopes["V0"]["tried_on_version"], ["v0_tried"])
        self.assertEqual(agent.node_scopes["V0"]["lessons"], ["v0 lesson"])
        self._assert_live_empty(agent)
        self.assertIsNone(agent.continuation.pending)
        self.assertEqual(agent.continuation.analysis, "")


if __name__ == "__main__":
    unittest.main()
