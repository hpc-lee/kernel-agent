import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.resume import ResumeError, load_state, replay_history
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)


class ResumeTests(unittest.IsolatedAsyncioTestCase):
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
        self.agent = self._make_agent()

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

    async def _initialize(self, agent, code="__global__ void k(){}\n", e2e=1.0):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation(code, e2e)),
        ):
            await agent.initialize()

    async def test_state_round_trip(self):
        self.agent.num_iterations = 2
        await self._initialize(self.agent)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        validations = [
            RuntimeError("repair exhausted"),
            validation("c2", 0.99),
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()

        state = load_state(self.folder)
        self.assertEqual(state.next_step, 3)
        self.assertEqual(state.version_count, self.agent.version_count)
        # Learning history stays in optimization_log.jsonl, not in state.json.
        self.assertFalse(hasattr(state, "technique_attempts"))
        self.assertFalse(hasattr(state, "lessons"))
        self.assertEqual(state.current_e2e, self.agent.current_e2e)
        self.assertEqual(state.current_e2e, 1.0)
        self.assertEqual(
            state.initial_e2e, self.agent.initial_e2e
        )
        self.assertEqual(state.ncu_failures, self.agent.ncu_failures)
        self.assertEqual(
            state.ncu_deterministic_failures,
            self.agent.ncu_deterministic_failures,
        )
        self.assertEqual(state.attempts, self.agent.attempts)
        self.assertTrue(
            any(
                record.get("last_code_path")
                for record in state.attempts.values()
            )
        )
        # The snapshot paths survive a reload unchanged.
        self.assertEqual(
            load_state(self.folder).attempts, self.agent.attempts
        )
        # A checkpoint without the newer fields must still load.
        path = self.folder / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("ncu_failures")
        payload.pop("ncu_deterministic_failures")
        payload.pop("attempts")
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = load_state(self.folder)
        self.assertEqual(loaded.ncu_failures, 0)
        self.assertEqual(loaded.ncu_deterministic_failures, 0)
        self.assertEqual(loaded.attempts, {})
        # Steps 1-2 were correct but not committed: the baseline code is
        # still V0, the last committed version.
        v0 = self.folder / "V0" / "init.cu"
        self.assertEqual(
            state.current_code_sha,
            hashlib.sha256(v0.read_bytes()).hexdigest(),
        )

    def test_replay_prefers_structured_outcome(self):
        rows = [
            {
                "step": 1,
                "bottleneck": "b",
                "technique": "t1",
                "success": True,
                "outcome": "committed",
                "failure_kind": "",
                "message": "done",
            },
            {
                "step": 2,
                "bottleneck": "b",
                "technique": "t2",
                "success": True,
                "outcome": "no_commit",
                "failure_kind": "",
                # Prose that would fool a message-only replay.
                "message": "step 2: passed, committed V99",
            },
            {
                "step": 3,
                "bottleneck": "b",
                "technique": "t3",
                "success": False,
                "outcome": "failed",
                "failure_kind": "network",
                "message": "step 3: committed V1",
            },
        ]
        path = self.folder / "optimization_log.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )
        stats = replay_history(self.folder)
        self.assertEqual(
            stats["technique_attempts"], {"t1": 1, "t2": 1}
        )
        self.assertEqual(stats["technique_commits"], {"t1": 1})
        self.assertEqual(stats["technique_fails"], {})
        self.assertEqual(stats["tried_on_version"], {"t2"})
        self.assertEqual(stats["last_technique"], "t3")

    async def test_failed_step_keeps_the_committed_baseline(self):
        """A failed step changes no code; the checkpoint stays on V*."""
        self.agent.num_iterations = 2
        await self._initialize(self.agent)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        validations = [
            validation("c1", 0.99),          # step 1: correct, no commit
            RuntimeError("all attempts failed"),  # step 2: never correct
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()

        state = load_state(self.folder)
        self.assertEqual(state.next_step, 3)
        v0 = self.folder / "V0" / "init.cu"
        self.assertEqual(
            state.current_code_sha,
            hashlib.sha256(v0.read_bytes()).hexdigest(),
        )
        self.assertEqual(state.current_e2e, 1.0)

    async def test_resume_continues_from_saved_step(self):
        self.agent.num_iterations = 5
        await self._initialize(self.agent)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                KeyboardInterrupt(),
            ]
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.99), validation("c2", 0.99)]
        )
        # Simulate Ctrl-C in the middle of step 3: the checkpoint from the
        # end of step 2 must remain the resume point.
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with self.assertRaises(KeyboardInterrupt):
                await self.agent.run()
        self.assertEqual(self.agent.step_count, 3)
        self.assertEqual(load_state(self.folder).next_step, 3)

        resumed = self._make_agent()
        resumed.num_iterations = 5
        repair = AsyncMock(side_effect=AssertionError("seed was re-measured"))
        with patch(
            "src.agents.selection.repair_until_valid", new=repair
        ):
            await resumed.initialize(resume=True)
        repair.assert_not_awaited()
        # Resume uses the last committed version, not the uncommitted c2.
        self.assertEqual(resumed.init_code, "__global__ void k(){}\n")
        self.assertEqual(resumed.step_count, 2)
        self.assertEqual(resumed.version_count, 1)
        # The soft statistics are replayed from optimization_log.jsonl.
        self.assertEqual(
            resumed.technique_attempts,
            {"algorithmic_changes": 1, "stream_compaction": 1},
        )
        self.assertEqual(resumed.technique_fails, {})
        self.assertEqual(
            resumed.tried_on_version,
            {"algorithmic_changes", "stream_compaction"},
        )
        self.assertEqual(len(resumed.lessons), 2)
        self.assertEqual(resumed.last_technique, "stream_compaction")
        self.assertTrue(
            any(
                "resumed at step 3" in message
                for _, message in resumed.agent_logger.messages
            )
        )

        choose2 = AsyncMock(
            side_effect=[
                TechniqueChoice("fused_operations", "single", "", "g")
                for _ in range(3)
            ]
        )
        patches = self._loop_patches(
            choose2,
            [validation(f"r{i}", 0.99) for i in range(3)],
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await resumed.run()
        self.assertEqual(resumed.step_count, 5)
        self.assertEqual(choose2.await_count, 3)

    async def test_resume_backfills_the_last_version_profile(self):
        self.agent.num_iterations = 1
        await self._initialize(self.agent)
        resumed = self._make_agent()
        resumed.num_iterations = 1
        await resumed.initialize(resume=True)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.99)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await resumed.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(resumed.version_count, 1)
        self.assertEqual(rows[0]["version"], 0)
        self.assertEqual(rows[0]["kernel_ms"], 0.9)
        self.assertEqual(rows[0]["non_kernel_ms"], 0.1)
        self.assertEqual(rows[0]["profiled_step"], 1)

    async def test_resume_refuses_changed_harness(self):
        self.agent.num_iterations = 2
        await self._initialize(self.agent)
        self.agent.step_count = 0
        self.agent._save_state(1)

        path = self.folder / "state.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        state["driver_sha"] = "0" * 64
        path.write_text(json.dumps(state), encoding="utf-8")

        resumed = self._make_agent()
        resumed.num_iterations = 2
        with self.assertRaises(ResumeError) as caught:
            await resumed.initialize(resume=True)
        self.assertIn("driver_sha", str(caught.exception))

    async def test_resume_refuses_missing_version_dir(self):
        self.agent.num_iterations = 2
        await self._initialize(self.agent)
        state = load_state(self.folder)
        version_dir = self.folder / f"V{state.version_count - 1}"
        self.assertTrue(version_dir.exists())
        for child in version_dir.iterdir():
            child.unlink()
        version_dir.rmdir()

        resumed = self._make_agent()
        resumed.num_iterations = 2
        with self.assertRaises(ResumeError) as caught:
            await resumed.initialize(resume=True)
        self.assertIn("is missing", str(caught.exception))

    async def test_state_write_failure_does_not_abort_run(self):
        self.agent.num_iterations = 2
        with patch(
            "src.agents.resume.os.replace",
            side_effect=OSError("disk full"),
        ):
            await self._initialize(self.agent)
            choose = AsyncMock(
                side_effect=[
                    TechniqueChoice("algorithmic_changes", "single", "", "g"),
                    TechniqueChoice("stream_compaction", "single", "", "g"),
                ]
            )
            patches = self._loop_patches(
                choose, [validation("c1", 0.99), validation("c2", 0.99)]
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                await self.agent.run()
        self.assertEqual(self.agent.step_count, 2)
        self.assertEqual(choose.await_count, 2)
        warnings = [
            message
            for level, message in self.agent.agent_logger.messages
            if level == "warning" and "Could not write resume state" in message
        ]
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
