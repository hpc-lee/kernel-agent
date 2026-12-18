import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.agents import artifacts, selection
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


class LogStepNodeFieldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _row(self):
        return json.loads(
            (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )

    def test_log_step_without_node_fields_is_legacy(self):
        artifacts.log_step(
            self.folder,
            step=1,
            bottleneck="b",
            technique="t",
            outcome=artifacts.STEP_NO_COMMIT,
            attempts=1,
            e2e_ms=1.1,
            speedup=0.9,
            message="m",
        )
        row = self._row()
        self.assertEqual(
            list(row),
            [
                "time",
                "step",
                "bottleneck",
                "technique",
                "outcome",
                "attempts",
                "e2e_ms",
                "speedup",
                "message",
            ],
        )
        self.assertNotIn("node_id", row)
        self.assertNotIn("parent", row)

    def test_log_step_writes_supplied_node_fields(self):
        artifacts.log_step(
            self.folder,
            step=2,
            bottleneck="b",
            technique="t",
            outcome=artifacts.STEP_COMMITTED,
            message="m",
            node_id="V1",
            parent="V0",
        )
        row = self._row()
        self.assertEqual(row["node_id"], "V1")
        self.assertEqual(row["parent"], "V0")

        artifacts.log_step(
            self.folder,
            step=3,
            bottleneck="b",
            technique="t",
            outcome=artifacts.STEP_NO_COMMIT,
            message="m",
            node_id="V1",
            parent=None,
        )
        row = self._row()
        self.assertEqual(row["node_id"], "V1")
        self.assertNotIn("parent", row)


class ObserveCandidateNodeFieldTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def _observe(self, **extra):
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(side_effect=RuntimeError("profile down")),
        ), patch(
            "src.agents.selection.mechanism.detect",
            return_value=SimpleNamespace(
                sass_ok=False,
                features={"cp_async": False},
                expected=("vec4",),
                delivered=None,
                to_dict=lambda: {
                    "sass_ok": False,
                    "features": {"cp_async": False},
                    "expected": ["vec4"],
                    "delivered": None,
                },
            ),
        ):
            return await selection.observe_candidate(
                folder=self.folder,
                step=1,
                strategy="vectorized_memory_access",
                kind="single",
                code="typedef float T; __global__ void k(){}",
                base_code="base",
                base_id="V0",
                base_path="V0/init.cu",
                base_e2e=1.0,
                incumbent_e2e=1.0,
                e2e_ms=0.98,
                binary_path=Path("/tmp/fake.bin"),
                driver_path=Path("/tmp/driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=None,
                logger=SimpleNamespace(
                    warning=lambda *a: None,
                    info=lambda *a: None,
                ),
                bottleneck="memory_bandwidth_saturated",
                gate=1.05,
                **extra,
            )

    async def test_observe_candidate_without_node_fields_is_legacy(self):
        record = await self._observe()
        self.assertNotIn("node_id", record)
        self.assertNotIn("parent", record)
        rows = [
            json.loads(line)
            for line in (self.folder / "attempts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(rows), 1)
        self.assertNotIn("node_id", rows[0])
        self.assertNotIn("parent", rows[0])

    async def test_observe_candidate_writes_supplied_node_fields(self):
        record = await self._observe(node_id="V1", parent="V0")
        self.assertEqual(record["node_id"], "V1")
        self.assertEqual(record["parent"], "V0")
        row = json.loads(
            (self.folder / "attempts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(row["node_id"], "V1")
        self.assertEqual(row["parent"], "V0")

        record = await self._observe(node_id="V1")
        self.assertEqual(record["node_id"], "V1")
        self.assertNotIn("parent", record)


class AgentNodeLoggingTests(unittest.IsolatedAsyncioTestCase):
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

    def _versions(self):
        return [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    async def test_initialize_writes_v0_node_fields_and_registry(self):
        agent = self._make_agent()
        await self._initialize(agent)
        row = self._versions()[0]
        self.assertEqual(row["node_id"], "V0")
        self.assertEqual(row["action"], {"kind": "seed"})
        self.assertNotIn("parent", row)
        self.assertIn("node_stats", row)
        self.assertIn("attempts", row["node_stats"])
        self.assertEqual(
            [node["node_id"] for node in agent.nodes], ["V0"]
        )
        v0 = agent.nodes[0]
        self.assertEqual(v0["kind"], "committed")
        self.assertIsNone(v0["parent"])
        self.assertEqual(v0["action"], {"kind": "seed"})
        self.assertEqual(v0["step"], 0)
        self.assertEqual(v0["e2e_ms"], 1.0)
        self.assertEqual(v0["code_path"], "V0/init.cu")
        self.assertEqual(v0["status"], "committed")
        self.assertTrue(v0["code_sha256"])
        state = load_state(self.folder)
        self.assertEqual(state.nodes, agent.nodes)
        step_row = json.loads(
            (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(step_row["node_id"], "V0")
        self.assertNotIn("parent", step_row)

    async def test_commit_writes_v1_node_fields_registry_and_state(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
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

        rows = self._versions()
        self.assertEqual(len(rows), 2)
        v1_row = rows[-1]
        self.assertEqual(v1_row["version"], 1)
        self.assertEqual(v1_row["node_id"], "V1")
        self.assertEqual(v1_row["parent"], "V0")
        self.assertEqual(
            v1_row["action"],
            {
                "kind": "small",
                "strategy": "algorithmic_changes",
                "bottleneck": diagnosis().bottleneck,
                "step": 1,
            },
        )
        self.assertIsInstance(v1_row["node_stats"], dict)
        self.assertEqual(v1_row["node_stats"]["attempts"], 0)
        self.assertEqual(v1_row["node_stats"]["commits"], 0)

        nodes = {node["node_id"]: node for node in agent.nodes}
        self.assertEqual(list(nodes), ["V0", "V1"])
        self.assertEqual(nodes["V1"]["parent"], "V0")
        self.assertEqual(nodes["V1"]["action"], v1_row["action"])
        self.assertEqual(nodes["V1"]["e2e_ms"], 0.8)
        self.assertEqual(nodes["V1"]["code_path"], "V1/init.cu")
        self.assertEqual(nodes["V1"]["status"], "committed")
        self.assertEqual(nodes["V0"]["stats"]["attempts"], 1)
        self.assertEqual(nodes["V0"]["stats"]["valid"], 1)
        self.assertEqual(nodes["V0"]["stats"]["commits"], 1)
        self.assertEqual(nodes["V0"]["stats"]["last_attempt_step"], 1)
        self.assertEqual(nodes["V0"]["stats"]["last_commit_step"], 1)

        state = load_state(self.folder)
        self.assertEqual(
            [node["node_id"] for node in state.nodes], ["V0", "V1"]
        )
        state_nodes = {node["node_id"]: node for node in state.nodes}
        self.assertEqual(state_nodes["V1"]["parent"], "V0")
        self.assertEqual(state_nodes["V0"]["stats"]["commits"], 1)

        log_rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        commit_row = [
            row for row in log_rows if row.get("outcome") == "committed"
        ][-1]
        self.assertEqual(commit_row["node_id"], "V1")
        self.assertEqual(commit_row["parent"], "V0")


if __name__ == "__main__":
    unittest.main()
