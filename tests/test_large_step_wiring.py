import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import selector
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.resume import load_state
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)


class ShouldLargeStepTests(unittest.TestCase):
    def _call(self, **overrides):
        args = dict(
            enabled=True,
            route="kernel",
            features_ok=True,
            features={"mma": False},
            used_count=0,
            max_per_node=1,
        )
        args.update(overrides)
        return selector.should_large_step(**args)

    def test_enabled_and_route(self):
        self.assertFalse(self._call(enabled=False))
        self.assertTrue(self._call(route="kernel"))
        self.assertTrue(self._call(route="KERNEL"))
        self.assertTrue(self._call(route=Route.KERNEL))
        self.assertFalse(self._call(route="launcher"))
        self.assertFalse(self._call(route=None))

    def test_features_ok_and_mma_presence(self):
        self.assertFalse(self._call(features_ok=False))
        self.assertFalse(self._call(features={"mma": True}))
        self.assertTrue(self._call(features={"mma": False}))
        self.assertTrue(self._call(features={}))
        self.assertTrue(self._call(features=None))

    def test_per_node_limit(self):
        # max_per_node <= 0 means unlimited.
        self.assertTrue(self._call(used_count=99, max_per_node=0))
        self.assertTrue(self._call(used_count=99, max_per_node=-1))
        self.assertTrue(self._call(used_count=0, max_per_node=1))
        self.assertFalse(self._call(used_count=1, max_per_node=1))
        self.assertFalse(self._call(used_count=2, max_per_node=1))
        self.assertTrue(self._call(used_count=1, max_per_node=2))
        self.assertFalse(self._call(used_count=2, max_per_node=2))


class LargeStepScopeTests(unittest.IsolatedAsyncioTestCase):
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

    def _loop_patches(self, choose, validations, measurement_value=None):
        return (
            patch(
                "src.agents.selection.measure_and_route",
                new=AsyncMock(
                    return_value=measurement_value or measurement()
                ),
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

    async def test_scope_store_load_and_tolerant_defaults(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.large_step_count = 3
        agent._store_node_scope()
        self.assertEqual(agent.node_scopes["V0"]["large_step_count"], 3)
        agent.large_step_count = 0
        agent._load_node_scope("V0")
        self.assertEqual(agent.large_step_count, 3)

        agent.node_scopes = {
            "V1": {},
            "V2": {"large_step_count": "bad"},
            "V3": {"large_step_count": -2},
            "V4": {"large_step_count": True},
        }
        for node_id in ("V1", "V2", "V3", "V4"):
            agent._load_node_scope(node_id)
            self.assertEqual(agent.large_step_count, 0, node_id)

        agent.current_node_id = "V0"
        agent.large_step_count = 2
        agent._switch_node_scope("V0", "V1")
        self.assertEqual(
            agent.node_scopes["V0"]["large_step_count"], 2
        )
        self.assertEqual(agent.large_step_count, 0)
        agent.large_step_count = 4
        agent._switch_node_scope("V1", "V0")
        self.assertEqual(
            agent.node_scopes["V1"]["large_step_count"], 4
        )
        self.assertEqual(agent.large_step_count, 2)


class LargeStepWiringTests(unittest.IsolatedAsyncioTestCase):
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

    def _loop_patches(self, choose, validations, measurement_value=None):
        return (
            patch(
                "src.agents.selection.measure_and_route",
                new=AsyncMock(
                    return_value=measurement_value or measurement()
                ),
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

    async def test_large_step_is_wired_and_counted_then_capped(self):
        agent = self._make_agent()
        agent.num_iterations = 2
        await self._initialize(agent)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        meas = replace(
            measurement(), features_ok=True, features={"mma": False}
        )
        patches = self._loop_patches(
            choose,
            [validation("__global__ void v1(){}\n", 0.99),
             validation("__global__ void v2(){}\n", 0.98)],
            meas,
        )
        generate = AsyncMock(return_value="candidate")
        with patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_MAX_PER_NODE", 1
        ), patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await agent.run()
        self.assertEqual(generate.await_count, 2)
        flags = [
            call.kwargs["large_step"]
            for call in generate.await_args_list
        ]
        self.assertEqual(flags, [True, False])
        self.assertEqual(agent.node_scopes["V0"]["large_step_count"], 1)
        self.assertEqual(agent.large_step_count, 1)
        self.assertEqual(
            load_state(self.folder).node_scopes["V0"]["large_step_count"],
            1,
        )
        self.assertTrue(
            any(
                "Step 1: large-step clean-slate synthesis for "
                "algorithmic_changes (no base code)" in message
                for _, message in agent.agent_logger.messages
            )
        )

    async def test_large_step_disabled_passes_false_and_does_not_count(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        meas = replace(
            measurement(), features_ok=True, features={"mma": False}
        )
        patches = self._loop_patches(
            choose,
            [validation("__global__ void v1(){}\n", 0.99)],
            meas,
        )
        generate = AsyncMock(return_value="candidate")
        with patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_ENABLED", False
        ), patch(
            "src.agents.agent.selector.should_large_step",
            side_effect=AssertionError("should not be called when disabled"),
        ), patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await agent.run()
        self.assertFalse(generate.await_args.kwargs["large_step"])
        self.assertEqual(agent.node_scopes["V0"]["large_step_count"], 0)

    async def test_large_step_rejected_for_mma_ok_launcher_or_unreadable(
        self,
    ):
        agent = self._make_agent()
        await self._initialize(agent)
        diag = diagnosis()
        base_meas = measurement()
        with patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_MAX_PER_NODE", 1
        ):
            self.assertTrue(
                agent._large_step_allowed(
                    diag,
                    replace(
                        base_meas,
                        features_ok=True,
                        features={"mma": False},
                    ),
                )
            )
            self.assertFalse(
                agent._large_step_allowed(
                    diag,
                    replace(
                        base_meas,
                        features_ok=True,
                        features={"mma": True},
                    ),
                )
            )
            self.assertFalse(
                agent._large_step_allowed(
                    diag,
                    replace(
                        base_meas,
                        features_ok=False,
                        features={"mma": False},
                    ),
                )
            )
            launcher = replace(diag, route=Route.LAUNCHER)
            self.assertFalse(
                agent._large_step_allowed(
                    launcher,
                    replace(
                        base_meas,
                        features_ok=True,
                        features={"mma": False},
                    ),
                )
            )
        with patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_ENABLED", False
        ):
            self.assertFalse(
                agent._large_step_allowed(
                    diag,
                    replace(
                        base_meas,
                        features_ok=True,
                        features={"mma": False},
                    ),
                )
            )

    async def test_commit_resets_new_node_large_step_count(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        agent.large_step_count = 2
        agent._store_node_scope()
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
        self.assertEqual(agent.large_step_count, 0)
        self.assertEqual(agent.node_scopes["V0"]["large_step_count"], 2)
        self.assertEqual(agent.node_scopes["V1"]["large_step_count"], 0)


if __name__ == "__main__":
    unittest.main()
