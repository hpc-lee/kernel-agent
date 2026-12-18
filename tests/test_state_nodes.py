import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.resume import RunState, load_state, save_state
from tests.test_agent_loop import DummyLogger, validation


class NodeStateRoundTripTests(unittest.TestCase):
    def test_new_state_fields_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nodes = [
                {
                    "node_id": "V0",
                    "kind": "committed",
                    "parent": None,
                    "action": {"kind": "seed"},
                    "step": 0,
                    "e2e_ms": 1.0,
                    "code_path": "V0/init.cu",
                    "code_sha256": "abc",
                    "status": "committed",
                    "stats": {"attempts": 0, "by_action": {}},
                }
            ]
            state = RunState(
                schema=1,
                operator_dir="001",
                gpu_sm="sm_86",
                driver_sha="a",
                ncu_driver_sha="b",
                seed_sha="c",
                num_iterations=20,
                commit_gate=1.05,
                next_step=2,
                version_count=1,
                current_code_sha="d",
                current_e2e=1.0,
                initial_e2e=1.0,
                vacuous=False,
                ncu_failures=0,
                ncu_deterministic_failures=0,
                attempts={},
                nodes=nodes,
                best_node_id="V0",
                best_e2e=1.0,
                current_node_id="V0",
            )
            save_state(folder, state)
            loaded = load_state(folder)
            self.assertEqual(loaded.nodes, nodes)
            self.assertEqual(loaded.best_node_id, "V0")
            self.assertEqual(loaded.best_e2e, 1.0)
            self.assertEqual(loaded.current_node_id, "V0")


class AgentNodeStateTests(unittest.IsolatedAsyncioTestCase):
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
        return agent

    async def _initialize(self, agent, e2e=1.0):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", e2e)
            ),
        ):
            await agent.initialize()

    async def _make_three_version_run(self):
        agent = self._make_agent()
        agent.num_iterations = 5
        await self._initialize(agent, e2e=1.0)
        v1 = "__global__ void v1(){}\n"
        v2 = "__global__ void v2(){}\n"
        artifacts.commit_version(
            self.folder,
            step=1,
            version=1,
            code=v1,
            e2e_ms=0.8,
            bottleneck="memory",
            technique="tiling",
            message="commit v1",
        )
        artifacts.commit_version(
            self.folder,
            step=2,
            version=2,
            code=v2,
            e2e_ms=0.7,
            bottleneck="compute",
            technique="tcgen05",
            message="commit v2",
        )
        agent.version_count = 3
        agent.step_count = 2
        agent.current_e2e = 0.7
        agent._save_state(3)
        return agent, v1, v2

    async def test_snapshot_saves_derived_node_chain_and_best_current(self):
        agent, _v1, _v2 = await self._make_three_version_run()
        state = load_state(self.folder)
        self.assertEqual(
            [node["node_id"] for node in state.nodes], ["V0", "V1", "V2"]
        )
        v0, v1, v2 = state.nodes
        self.assertEqual(v0["kind"], "committed")
        self.assertIsNone(v0["parent"])
        self.assertEqual(v0["action"], {"kind": "seed"})
        self.assertEqual(v0["step"], 0)
        self.assertEqual(v0["code_path"], "V0/init.cu")
        self.assertEqual(v0["e2e_ms"], 1.0)
        self.assertEqual(v0["status"], "committed")
        self.assertEqual(v1["parent"], "V0")
        self.assertEqual(
            v1["action"],
            {
                "kind": "small",
                "strategy": "tiling",
                "bottleneck": "memory",
                "step": 1,
            },
        )
        self.assertEqual(v1["step"], 1)
        self.assertEqual(v1["e2e_ms"], 0.8)
        self.assertEqual(v1["code_path"], "V1/init.cu")
        self.assertEqual(v2["parent"], "V1")
        self.assertEqual(v2["action"]["strategy"], "tcgen05")
        self.assertEqual(v2["action"]["bottleneck"], "compute")
        self.assertEqual(v2["action"]["step"], 2)
        for node in state.nodes:
            path = self.folder / node["code_path"]
            self.assertEqual(
                node["code_sha256"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        self.assertEqual(state.current_node_id, "V2")
        self.assertEqual(state.best_node_id, "V2")
        self.assertEqual(state.best_e2e, 0.7)
        self.assertEqual(agent.current_node_id, "V2")
        self.assertEqual(agent.best_node_id, "V2")
        self.assertEqual(agent.best_e2e, 0.7)

    async def test_state_json_contains_no_cuda_source(self):
        _agent, v1, v2 = await self._make_three_version_run()
        raw = (self.folder / "state.json").read_text(encoding="utf-8")
        self.assertNotIn("__global__", raw)
        self.assertNotIn(v1, raw)
        self.assertNotIn(v2, raw)
        self.assertIn("V2/init.cu", raw)
        payload = json.loads(raw)
        self.assertEqual(len(payload["nodes"]), 3)

    async def test_old_checkpoint_without_node_fields_restores_chain(self):
        _agent, _v1, _v2 = await self._make_three_version_run()
        path = self.folder / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in (
            "nodes",
            "best_node_id",
            "best_e2e",
            "current_node_id",
        ):
            payload.pop(key)
        path.write_text(json.dumps(payload), encoding="utf-8")

        old = load_state(self.folder)
        self.assertEqual(old.nodes, [])
        self.assertIsNone(old.best_node_id)
        self.assertIsNone(old.best_e2e)
        self.assertIsNone(old.current_node_id)

        resumed = self._make_agent()
        resumed.num_iterations = 5
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=AssertionError("seed re-measured")),
        ):
            await resumed.initialize(resume=True)
        self.assertEqual(
            [node["node_id"] for node in resumed.nodes], ["V0", "V1", "V2"]
        )
        v0, v1, v2 = resumed.nodes
        self.assertIsNone(v0["parent"])
        self.assertEqual(v0["action"], {"kind": "seed"})
        self.assertEqual(v0["step"], 0)
        self.assertEqual(v0["code_path"], "V0/init.cu")
        self.assertEqual(v0["status"], "committed")
        self.assertEqual(v1["parent"], "V0")
        self.assertEqual(v2["parent"], "V1")
        self.assertEqual(v1["action"]["strategy"], "tiling")
        self.assertEqual(v2["action"]["strategy"], "tcgen05")
        self.assertTrue(v1["code_sha256"])
        self.assertTrue(v2["code_sha256"])
        self.assertEqual(resumed.current_node_id, "V2")
        self.assertEqual(resumed.best_node_id, "V2")
        self.assertEqual(resumed.best_e2e, 0.7)
        saved = load_state(self.folder)
        self.assertEqual(saved.nodes, resumed.nodes)
        self.assertEqual(saved.current_node_id, "V2")
        self.assertEqual(saved.best_node_id, "V2")
        self.assertEqual(saved.best_e2e, 0.7)

    def test_derive_nodes_marks_missing_code_file(self):
        folder = Path(self.tmp.name) / "missing"
        folder.mkdir()
        rows = [
            {
                "step": 0,
                "version": 0,
                "technique": None,
                "bottleneck": None,
                "e2e_ms": 1.0,
            },
            {
                "step": 1,
                "version": 1,
                "technique": "tiling",
                "bottleneck": "memory",
                "e2e_ms": 0.5,
            },
        ]
        (folder / "versions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        (folder / "V0").mkdir()
        (folder / "V0" / "init.cu").write_text("seed", encoding="utf-8")
        agent = object.__new__(KernelAgent)
        agent.folder = folder
        nodes = agent._derive_nodes_from_versions()
        self.assertEqual(nodes[0]["status"], "committed")
        self.assertEqual(
            nodes[0]["code_sha256"],
            hashlib.sha256(b"seed").hexdigest(),
        )
        self.assertEqual(nodes[1]["status"], "missing")
        self.assertEqual(nodes[1]["code_sha256"], "")
        self.assertEqual(nodes[1]["parent"], "V0")
        self.assertEqual(
            nodes[1]["action"],
            {
                "kind": "small",
                "strategy": "tiling",
                "bottleneck": "memory",
                "step": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
