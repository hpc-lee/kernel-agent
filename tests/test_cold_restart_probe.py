import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
from src.agents.agent import KernelAgent
from src.agents.errors import ExecutionError, NetworkError
from src.agents.execution import KernelEvaluator
from src.agents.knowledge import KnowledgeBase
from src.agents.mechanism import MechanismReport
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]


class ColdRestartConfigTests(unittest.TestCase):
    def test_defaults_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps({"
            "'probe': config.COLD_RESTART_PROBE,"
            "'gate': config.ARCHIVE_COLD_RESTART_GATE}))\n"
        )
        env = dict(os.environ)
        for key in ("COLD_RESTART_PROBE", "ARCHIVE_COLD_RESTART_GATE"):
            env.pop(key, None)
        default = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(default["probe"], True)
        self.assertIs(default["gate"], False)
        env["COLD_RESTART_PROBE"] = "false"
        env["ARCHIVE_COLD_RESTART_GATE"] = "true"
        overridden = json.loads(
            subprocess.run(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        self.assertIs(overridden["probe"], False)
        self.assertIs(overridden["gate"], True)


class ColdRestartProbeUnitTests(unittest.IsolatedAsyncioTestCase):
    def _evaluator(self):
        return object.__new__(KernelEvaluator)

    async def _probe(self, effect):
        evaluator = self._evaluator()
        mock = AsyncMock(side_effect=effect)
        with patch(
            "src.agents.execution.run_gpu_executable", new=mock
        ):
            result = await evaluator.cold_restart_probe(
                Path("/tmp/fake.bin")
            )
        return result, mock

    async def test_two_independent_passes_return_true(self):
        result, mock = await self._probe(
            [("passed\n", ""), ("passed: ok\n", "")]
        )
        self.assertIs(result, True)
        self.assertEqual(mock.await_count, 2)
        paths = [call.args[0] for call in mock.await_args_list]
        self.assertEqual(paths, [Path("/tmp/fake.bin")] * 2)
        jobs = [call.kwargs["job_name"] for call in mock.await_args_list]
        self.assertIn("(cold restart 1/2)", jobs[0])
        self.assertIn("(cold restart 2/2)", jobs[1])

    async def test_second_verification_failure_returns_false(self):
        result, mock = await self._probe(
            [("passed\n", ""), ("failed: mismatch\n", "")]
        )
        self.assertIs(result, False)
        self.assertEqual(mock.await_count, 2)

    async def test_second_execution_verification_failure_returns_false(self):
        result, mock = await self._probe(
            [
                ("passed\n", ""),
                ExecutionError("Execution failed: stdout:\nFAIL 1e-2\n"),
            ]
        )
        self.assertIs(result, False)
        self.assertEqual(mock.await_count, 2)

    async def test_second_infrastructure_fault_returns_none(self):
        for exc in (
            NetworkError("gpu down"),
            ExecutionError("launch error: Exec format error"),
            RuntimeError("unexpected transport fault"),
        ):
            with self.subTest(exc=type(exc).__name__):
                result, _mock = await self._probe(
                    [("passed\n", ""), exc]
                )
                self.assertIsNone(result)


class ColdRestartProbeWiringTests(unittest.IsolatedAsyncioTestCase):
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

    def _loop_patches(self, e2e):
        code = "__global__ void v1(){}\n"
        return code, (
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
                new=AsyncMock(return_value=validation(code, e2e)),
            ),
        )

    async def _run(self, agent, e2e, probe):
        agent.num_iterations = 1
        await self._initialize(agent)
        agent.evaluator.cold_restart_probe = probe
        code, patches = self._loop_patches(e2e)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()
        return code

    async def test_probe_true_commits(self):
        agent = self._make_agent()
        probe = AsyncMock(return_value=True)
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", True
        ):
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(probe.await_count, 1)
        self.assertTrue(
            any(
                "cold restart probe (commit) passed" in message
                for _, message in agent.agent_logger.messages
            )
        )

    async def test_probe_false_rejects_commit(self):
        agent = self._make_agent()
        probe = AsyncMock(return_value=False)
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", True
        ):
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 1)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(probe.await_count, 1)
        self.assertTrue(
            any(
                level == "warning" and "rejected by the cold restart probe"
                in message
                for level, message in agent.agent_logger.messages
            )
        )
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(rows[-1]["outcome"], "no_commit")
        self.assertIn("cold restart probe failed", rows[-1]["message"])

    async def test_probe_none_does_not_reject_commit(self):
        agent = self._make_agent()
        probe = AsyncMock(return_value=None)
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", True
        ):
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 2)
        self.assertTrue(
            any(
                level == "warning"
                and "cold restart probe (commit) returned no verdict"
                in message
                for level, message in agent.agent_logger.messages
            )
        )

    async def test_probe_exception_does_not_reject_commit(self):
        agent = self._make_agent()
        probe = AsyncMock(side_effect=NetworkError("gpu down"))
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", True
        ):
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 2)
        self.assertTrue(
            any(
                level == "warning"
                and "cold restart probe (commit) could not run"
                in message
                for level, message in agent.agent_logger.messages
            )
        )

    async def test_probe_disabled_is_not_called(self):
        agent = self._make_agent()
        probe = AsyncMock(side_effect=AssertionError("probe must not run"))
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", False
        ):
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(probe.await_count, 0)

    async def test_rejected_commit_can_be_archived(self):
        agent = self._make_agent()
        probe = AsyncMock(return_value=False)
        mech = (
            patch(
                "src.agents.agent.mechanism.expected_features",
                return_value=("mma",),
            ),
            patch(
                "src.agents.agent.mechanism.witness_specs",
                return_value={"all": ["mma"]},
            ),
            patch(
                "src.agents.agent.mechanism.detect",
                return_value=MechanismReport(
                    sass_ok=True,
                    features={"mma": True},
                    expected=("mma",),
                    delivered=True,
                ),
            ),
        )
        with patch(
            "src.agents.agent.config.COLD_RESTART_PROBE", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.ARCHIVE_COLD_RESTART_GATE", False
        ), mech[0], mech[1], mech[2]:
            await self._run(agent, 0.8, probe)
        self.assertEqual(agent.version_count, 1)
        rows = artifacts.load_archive_nodes(self.folder)
        self.assertEqual(len(rows), 1)

    def _mechanism_patches(self):
        return (
            patch(
                "src.agents.agent.mechanism.expected_features",
                return_value=("mma",),
            ),
            patch(
                "src.agents.agent.mechanism.witness_specs",
                return_value={"all": ["mma"]},
            ),
            patch(
                "src.agents.agent.mechanism.detect",
                return_value=MechanismReport(
                    sass_ok=True,
                    features={"mma": True},
                    expected=("mma",),
                    delivered=True,
                ),
            ),
        )

    async def test_archive_cold_restart_gate_blocks_on_false(self):
        agent = self._make_agent()
        probe = AsyncMock(return_value=False)
        mech = self._mechanism_patches()
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.ARCHIVE_COLD_RESTART_GATE", True
        ), mech[0], mech[1], mech[2]:
            await self._run(agent, 0.99, probe)
        self.assertEqual(probe.await_count, 1)
        self.assertEqual(artifacts.load_archive_nodes(self.folder), [])

    async def test_archive_cold_restart_gate_allows_on_true_or_none(self):
        for verdict in (True, None):
            with self.subTest(verdict=verdict):
                self.tearDown()
                self.setUp()
                agent = self._make_agent()
                probe = AsyncMock(return_value=verdict)
                mech = self._mechanism_patches()
                with patch(
                    "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
                ), patch(
                    "src.agents.agent.config.ARCHIVE_COLD_RESTART_GATE", True
                ), mech[0], mech[1], mech[2]:
                    await self._run(agent, 0.99, probe)
                self.assertEqual(probe.await_count, 1)
                rows = artifacts.load_archive_nodes(self.folder)
                self.assertEqual(len(rows), 1)

    async def test_archive_gate_default_off_skips_probe(self):
        agent = self._make_agent()
        probe = AsyncMock(side_effect=AssertionError("probe must not run"))
        mech = self._mechanism_patches()
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.ARCHIVE_COLD_RESTART_GATE", False
        ), mech[0], mech[1], mech[2]:
            await self._run(agent, 0.99, probe)
        self.assertEqual(probe.await_count, 0)
        rows = artifacts.load_archive_nodes(self.folder)
        self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
