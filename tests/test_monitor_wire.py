import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts, mechanism, selector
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


def _node(
    node_id,
    *,
    e2e_ms,
    action=None,
    kind="committed",
    status="committed",
    code_path=None,
    parent=None,
    step=0,
    features=None,
):
    node = Node(
        node_id=node_id,
        kind=kind,
        parent=parent,
        action=action if action is not None else Action.seed(),
        step=step,
        e2e_ms=e2e_ms,
        code_path=code_path or f"{node_id}/init.cu",
        status=status,
        stats=NodeStats(),
    ).to_dict()
    if features is not None:
        node["features"] = dict(features)
    return node


class MonitorWireTests(unittest.IsolatedAsyncioTestCase):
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

    def _write_code(self, rel_path, code):
        path = self.folder / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        return code

    def _ctx(self, code, e2e):
        return _LoopContext(
            current_code=code,
            current_e2e=e2e,
            measurement_cache={},
        )

    def _messages(self, agent):
        return [message for _, message in agent.agent_logger.messages]

    async def _run_one(self, agent, validations):
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()

    async def test_disabled_flag_does_not_select_or_observe(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        with patch(
            "src.agents.agent.selector.select_node",
            side_effect=AssertionError("selector must not be called"),
        ), patch.object(
            agent,
            "_monitor_begin_step",
            side_effect=AssertionError("monitor hook must not run"),
        ):
            await self._run_one(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        self.assertEqual(agent.monitor.history, [])
        self.assertEqual(agent.monitor.last_commit_step, 0)
        self.assertEqual(load_state(self.folder).monitor, agent.monitor.to_dict())

    async def test_initial_and_continue_mode_defaults_to_best(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v0_code = (self.folder / "V0" / "init.cu").read_text(
            encoding="utf-8"
        )
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        v1 = _node(
            "V1",
            e2e_ms=0.8,
            action=Action.small("tiling", "memory", 1),
            parent="V0",
            step=1,
        )
        agent._upsert_node(v1)
        agent.version_count = 2
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.step_count = 2
        ctx = self._ctx(v0_code, 1.0)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "V1")
        self.assertEqual(agent.monitor.mode, selector.MODE_CONTINUE)
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(agent.current_e2e, 0.8)
        self.assertEqual(ctx.current_code, v1_code)
        self.assertEqual(ctx.current_e2e, 0.8)
        self.assertTrue(
            any(
                "monitor continue switched base to V1" in message
                and "0.800000" in message
                for message in self._messages(agent)
            )
        )

        # version_count <= 1 uses INITIAL mode.
        fresh = self._make_agent()
        await self._initialize(fresh)
        fresh.step_count = 1
        ctx2 = self._ctx(
            (self.folder / "V0" / "init.cu").read_text(encoding="utf-8"),
            1.0,
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            chosen = fresh._monitor_begin_step(ctx2)
        self.assertEqual(chosen, "V0")
        self.assertEqual(fresh.monitor.mode, selector.MODE_INITIAL)

    async def test_headroom_selects_slower_node_and_switches_ctx(self):
        agent = self._make_agent()
        await self._initialize(agent)
        best_code = self._write_code(
            "V1/init.cu", "__global__ void best(){}\n"
        )
        cand_code = self._write_code(
            "archive/A001.cu", "__global__ void cand(){}\n"
        )
        names = list(mechanism.FEATURES)
        best_features = {name: True for name in names}
        cand_features = {
            name: (name not in names[:2]) for name in names
        }
        best = _node(
            "V1",
            e2e_ms=1.0,
            action=Action.small("tcgen05", "compute", 1),
            parent="V0",
            step=1,
            features=best_features,
        )
        cand = _node(
            "A001",
            e2e_ms=1.4,
            action=Action.small("tiling", "memory", 2),
            kind="archive",
            status="archived",
            code_path="archive/A001.cu",
            parent="V0",
            step=2,
            features=cand_features,
        )
        agent.nodes = [best, cand]
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 1.0
        agent.step_count = 2
        ctx = self._ctx(best_code, 1.0)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_HEADROOM_MIN_GAP", 2
        ), patch(
            "src.agents.agent.config.SEARCH_HEADROOM_MAX_SLOWDOWN", 1.5
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "A001")
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(agent.current_e2e, 1.4)
        self.assertEqual(ctx.current_code, cand_code)
        self.assertEqual(ctx.current_e2e, 1.4)
        self.assertTrue(
            any(
                "monitor continue switched base to A001" in message
                for message in self._messages(agent)
            )
        )

    async def test_plateau_triggers_fallback_away_from_current(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        a_code = self._write_code(
            "archive/A001.cu", "__global__ void a(){}\n"
        )
        self._write_code("V0/init.cu", "__global__ void k(){}\n")
        nodes = [
            _node(
                "V0",
                e2e_ms=2.0,
                action=Action.seed(),
                status="committed",
            ),
            _node(
                "V1",
                e2e_ms=1.5,
                action=Action.small("tcgen05", "compute", 1),
                parent="V0",
                step=1,
                status="committed",
            ),
            _node(
                "A001",
                e2e_ms=1.0,
                action=Action.small("tiling", "memory", 2),
                kind="archive",
                status="archived",
                code_path="archive/A001.cu",
                parent="V0",
                step=2,
            ),
        ]
        agent.nodes = nodes
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 1.5
        agent.best_node_id = "V1"
        agent.best_e2e = 1.5
        agent.step_count = 10
        monitor = selector.PlateauState(
            window=3,
            noise_floor=0.015,
            min_steps_without_commit=10,
            last_commit_step=0,
        )
        for step in range(1, 10):
            monitor.observe(step, 1.5, False)
        self.assertTrue(monitor.is_plateau(10, 1.5))
        agent.monitor = monitor
        ctx = self._ctx(v1_code, 1.5)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "A001")
        self.assertEqual(agent.monitor.mode, selector.MODE_FALLBACK)
        self.assertEqual(agent.monitor.last_fallback_step, 10)
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(agent.current_e2e, 1.0)
        self.assertEqual(ctx.current_code, a_code)
        self.assertEqual(ctx.current_e2e, 1.0)
        self.assertTrue(
            any(
                "monitor fallback switched base to A001" in message
                for message in self._messages(agent)
            )
        )

    async def test_missing_code_or_e2e_keeps_current_base_with_warning(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v0_code = (self.folder / "V0" / "init.cu").read_text(
            encoding="utf-8"
        )
        bad = _node(
            "V1",
            e2e_ms=0.8,
            action=Action.small("tiling", "memory", 1),
            parent="V0",
            step=1,
            code_path="V1/missing.cu",
        )
        agent._upsert_node(bad)
        agent.version_count = 2
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.step_count = 2
        ctx = self._ctx(v0_code, 1.0)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "V0")
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(ctx.current_code, v0_code)
        self.assertTrue(
            any(
                level == "warning" and "could not switch base" in message
                for level, message in agent.agent_logger.messages
            )
        )

    async def test_step_observes_after_advance_and_skips_retry_stop(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            await self._run_one(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        self.assertEqual(
            agent.monitor.history,
            [{"step": 1, "best_e2e": 1.0}],
        )
        self.assertEqual(agent.monitor.last_commit_step, 0)
        self.assertEqual(
            load_state(self.folder).monitor, agent.monitor.to_dict()
        )

        commit_agent = self._make_agent()
        commit_agent.num_iterations = 1
        await self._initialize(commit_agent)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ):
            await self._run_one(
                commit_agent, [validation("__global__ void v2(){}\n", 0.8)]
            )
        self.assertEqual(
            commit_agent.monitor.history,
            [{"step": 1, "best_e2e": 0.8}],
        )
        self.assertEqual(commit_agent.monitor.last_commit_step, 1)
        self.assertEqual(commit_agent.monitor.mode, selector.MODE_CONTINUE)
        self.assertEqual(
            load_state(self.folder).monitor,
            commit_agent.monitor.to_dict(),
        )

        # retry/stop paths do not call observe.
        stop_agent = self._make_agent()
        await self._initialize(stop_agent)
        ctx = self._ctx(
            (self.folder / "V0" / "init.cu").read_text(encoding="utf-8"),
            1.0,
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch.object(
            stop_agent, "_direction_phase", new=AsyncMock(return_value="stop")
        ):
            self.assertEqual(await stop_agent._run_one_step(ctx), "stop")
        self.assertEqual(stop_agent.monitor.history, [])
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch.object(
            stop_agent,
            "_direction_phase",
            new=AsyncMock(return_value="retry"),
        ):
            self.assertEqual(await stop_agent._run_one_step(ctx), "retry")
        self.assertEqual(stop_agent.monitor.history, [])

    async def test_commit_parent_is_selected_base_node(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code=v1_code,
            e2e_ms=0.9,
            bottleneck="compute",
            technique="tiling",
            message="v1",
        )
        v1 = _node(
            "V1",
            e2e_ms=0.9,
            action=Action.small("tiling", "compute", 1),
            parent="V0",
            step=1,
        )
        agent._upsert_node(v1)
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 0.9
        agent.best_node_id = "V1"
        agent.best_e2e = 0.9
        agent.step_count = 2
        ctx = self._ctx(v1_code, 0.9)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(
            choose, [validation("__global__ void v2(){}\n", 0.8)]
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patches[0], patches[1], patches[2], patches[3], patches[4]:
            outcome = await agent._run_one_step(ctx)
        self.assertEqual(outcome, "advance")
        self.assertEqual(agent.version_count, 3)
        self.assertEqual(agent.current_node_id, "V2")
        versions = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        last = versions[-1]
        self.assertEqual(last["version"], 2)
        self.assertEqual(last["node_id"], "V2")
        self.assertEqual(last["parent"], "V1")
        v2 = agent._find_node("V2")
        self.assertIsNotNone(v2)
        self.assertEqual(v2["parent"], "V1")
        state = load_state(self.folder)
        state_v2 = next(
            node for node in state.nodes if node["node_id"] == "V2"
        )
        self.assertEqual(state_v2["parent"], "V1")

    async def test_restore_uses_current_node_path_even_when_not_latest(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v0_code = (self.folder / "V0" / "init.cu").read_text(
            encoding="utf-8"
        )
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code=v1_code,
            e2e_ms=0.8,
            bottleneck="compute",
            technique="tiling",
            message="v1",
        )
        v1 = _node(
            "V1",
            e2e_ms=0.8,
            action=Action.small("tiling", "compute", 1),
            parent="V0",
            step=1,
        )
        agent._upsert_node(v1)
        agent.version_count = 2
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.step_count = 1
        # Also put an archive row on disk to verify restore merges it.
        a_code = "__global__ void archived(){}\n"
        a_path = artifacts.save_archive_code(self.folder, "A001", a_code)
        artifacts.append_archive_node(
            self.folder,
            {
                "node_id": "A001",
                "parent": "V0",
                "action": Action.small("tiling", "memory", 2),
                "step": 2,
                "e2e_ms": 1.2,
                "speedup_vs_base": 0.83,
                "code_path": a_path,
                "code_sha256": hashlib.sha256(
                    a_code.encode("utf-8")
                ).hexdigest(),
                "features": {"mma": True},
                "status": "archived",
            },
        )
        agent._save_state(2)
        state = load_state(self.folder)
        self.assertEqual(state.current_node_id, "V0")
        self.assertEqual(
            state.current_code_sha,
            hashlib.sha256(v0_code.encode("utf-8")).hexdigest(),
        )

        resumed = self._make_agent()
        await resumed.initialize(resume=True)
        self.assertEqual(resumed.init_code, v0_code)
        self.assertEqual(resumed.current_node_id, "V0")
        self.assertEqual(resumed.current_e2e, 1.0)
        self.assertEqual(resumed.version_count, 2)
        self.assertEqual(
            load_state(self.folder).current_node_id, "V0"
        )
        archive_node = resumed._find_node("A001")
        self.assertIsNotNone(archive_node)
        self.assertEqual(archive_node["kind"], "archive")
        self.assertEqual(archive_node["status"], "archived")
        self.assertEqual(archive_node["features"], {"mma": True})
        self.assertEqual(archive_node["e2e_ms"], 1.2)

    async def test_features_by_node_uses_cache_and_merges_archives(self):
        agent = self._make_agent()
        await self._initialize(agent)
        # Cached features win; missing features are scanned from the file
        # and written back to the node.
        cached = _node(
            "V1",
            e2e_ms=0.9,
            action=Action.small("tiling", "compute", 1),
            parent="V0",
            step=1,
            features={"cp_async": True},
        )
        self._write_code("V0/init.cu", "float4 x;\n")
        agent.nodes[0].pop("features", None)
        agent._upsert_node(cached)
        features = agent._features_by_node()
        self.assertEqual(features["V1"], {"cp_async": True})
        self.assertIs(
            features["V1"], agent._find_node("V1")["features"]
        )
        self.assertTrue(features["V0"]["vec4"])
        self.assertIn("features", agent._find_node("V0"))
        self.assertIs(
            agent._find_node("V0")["features"],
            features["V0"],
        )

        # Archive rows are merged without overwriting an existing node.
        a_code = "__global__ void archived(){}\n"
        a_path = artifacts.save_archive_code(self.folder, "A001", a_code)
        digest = hashlib.sha256(a_code.encode("utf-8")).hexdigest()
        artifacts.append_archive_node(
            self.folder,
            {
                "node_id": "A001",
                "parent": "V0",
                "action": Action.small("tiling", "memory", 2),
                "step": 2,
                "e2e_ms": 1.2,
                "speedup_vs_base": 0.83,
                "speedup_vs_incumbent": 0.83,
                "code_path": a_path,
                "code_sha256": digest,
                "features": {"mma": True},
            },
        )
        artifacts.append_archive_node(
            self.folder,
            {
                "node_id": "A002",
                "parent": "V0",
                "action": Action.small("tiling", "memory", 3),
                "step": 3,
                "e2e_ms": 1.1,
                "code_path": "archive/A002.cu",
                "code_sha256": "missing-sha",
            },
        )
        # A row colliding with committed V0 must not overwrite it.
        artifacts.append_archive_node(
            self.folder,
            {
                "node_id": "V0",
                "parent": None,
                "action": Action.seed(),
                "step": 0,
                "e2e_ms": 0.1,
                "code_path": "V0/init.cu",
                "code_sha256": digest,
            },
        )
        agent._merge_archive_nodes()
        a1 = agent._find_node("A001")
        self.assertEqual(a1["kind"], "archive")
        self.assertEqual(a1["status"], "archived")
        self.assertEqual(a1["parent"], "V0")
        self.assertEqual(a1["action"]["bottleneck"], "memory")
        self.assertEqual(a1["step"], 2)
        self.assertEqual(a1["e2e_ms"], 1.2)
        self.assertEqual(a1["code_path"], "archive/A001.cu")
        self.assertEqual(a1["code_sha256"], digest)
        self.assertEqual(a1["features"], {"mma": True})
        self.assertEqual(a1["speedup_vs_base"], 0.83)
        a2 = agent._find_node("A002")
        self.assertEqual(a2["status"], "missing")
        v0 = agent._find_node("V0")
        self.assertEqual(v0["kind"], "committed")
        self.assertEqual(v0["e2e_ms"], 1.0)

    async def test_fallback_hold_keeps_node_then_commit_releases(self):
        agent = self._make_agent()
        await self._initialize(agent)
        v1_code = self._write_code(
            "V1/init.cu", "__global__ void v1(){}\n"
        )
        a_code = self._write_code(
            "archive/A001.cu", "__global__ void a(){}\n"
        )
        self._write_code("V0/init.cu", "__global__ void k(){}\n")
        agent.nodes = [
            _node(
                "V0",
                e2e_ms=2.0,
                action=Action.seed(),
                status="committed",
            ),
            _node(
                "V1",
                e2e_ms=1.0,
                action=Action.small("tiling", "compute", 1),
                parent="V0",
                step=1,
            ),
            _node(
                "A001",
                e2e_ms=1.2,
                action=Action.small("tcgen05", "memory", 2),
                kind="archive",
                status="archived",
                code_path="archive/A001.cu",
                parent="V0",
                step=2,
            ),
        ]
        agent.version_count = 2
        agent.current_node_id = "V1"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 1.0
        agent.step_count = 10
        monitor = selector.PlateauState(
            window=3,
            noise_floor=0.015,
            min_steps_without_commit=10,
            last_commit_step=0,
        )
        for step in range(1, 10):
            monitor.observe(step, 1.0, False)
        agent.monitor = monitor
        ctx = self._ctx(v1_code, 1.0)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "A001")
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(ctx.current_code, a_code)
        self.assertEqual(agent.monitor.fallback_node_id, "A001")
        self.assertEqual(agent.monitor.last_fallback_step, 10)
        self.assertEqual(agent.monitor.mode, selector.MODE_FALLBACK)

        # Next step inside the hold window stays on A001, never snaps to
        # best V1 and does not call select_node or renew the fallback clock.
        agent.step_count = 11
        ctx2 = self._ctx(a_code, 1.2)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ), patch(
            "src.agents.agent.selector.select_node",
            side_effect=AssertionError("select_node must not run in hold"),
        ):
            chosen2 = agent._monitor_begin_step(ctx2)
        self.assertEqual(chosen2, "A001")
        self.assertEqual(agent.current_node_id, "A001")
        self.assertEqual(ctx2.current_code, a_code)
        self.assertEqual(ctx2.current_e2e, 1.2)
        self.assertEqual(agent.monitor.last_fallback_step, 10)
        self.assertEqual(agent.monitor.fallback_node_id, "A001")

        # A commit while holding releases the hold through observe().
        agent.step_count = 12
        commit_ctx = self._ctx(a_code, 1.2)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(
            choose, [validation("__global__ void v2(){}\n", 1.05)]
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ), patches[0], patches[1], patches[2], patches[3], patches[4]:
            outcome = await agent._run_one_step(commit_ctx)
        self.assertEqual(outcome, "advance")
        self.assertEqual(agent.version_count, 3)
        self.assertEqual(agent.current_node_id, "V2")
        v2 = agent._find_node("V2")
        self.assertEqual(v2["parent"], "A001")
        self.assertEqual(agent.best_node_id, "V1")
        self.assertIsNone(agent.monitor.fallback_node_id)
        self.assertEqual(agent.monitor.mode, selector.MODE_CONTINUE)
        self.assertEqual(agent.monitor.last_fallback_step, 10)
        self.assertEqual(agent.monitor.last_commit_step, 12)

        # The next CONTINUE step may select the global best again.
        agent.step_count = 13
        ctx3 = self._ctx("__global__ void v2(){}\n", 1.05)
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ):
            chosen3 = agent._monitor_begin_step(ctx3)
        self.assertEqual(chosen3, "V1")
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(ctx3.current_code, v1_code)
        self.assertEqual(agent.monitor.mode, selector.MODE_CONTINUE)

    async def test_unavailable_fallback_hold_node_warns_and_falls_back(self):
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
                parent="V0",
                step=1,
            )
        )
        agent.version_count = 2
        agent.current_node_id = "V0"
        agent.current_e2e = 1.0
        agent.best_node_id = "V1"
        agent.best_e2e = 0.8
        agent.step_count = 6
        monitor = selector.PlateauState(
            min_steps_without_commit=10
        )
        monitor.mark_fallback(5, "A_MISSING")
        agent.monitor = monitor
        ctx = self._ctx(
            (self.folder / "V0" / "init.cu").read_text(encoding="utf-8"),
            1.0,
        )
        with patch(
            "src.agents.agent.config.SEARCH_MONITOR_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_FALLBACK_HOLD_STEPS", 10
        ):
            chosen = agent._monitor_begin_step(ctx)
        self.assertEqual(chosen, "V1")
        self.assertEqual(agent.current_node_id, "V1")
        self.assertEqual(ctx.current_code, v1_code)
        self.assertTrue(
            any(
                level == "warning"
                and "fallback hold node A_MISSING is unavailable" in message
                for level, message in agent.agent_logger.messages
            )
        )


if __name__ == "__main__":
    unittest.main()
