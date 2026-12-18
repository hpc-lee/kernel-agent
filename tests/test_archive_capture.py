import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.mechanism import MechanismReport
from src.agents.resume import load_state
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)


class ArchiveCaptureTests(unittest.IsolatedAsyncioTestCase):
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

    def _mechanism_patches(self, *, mma=True, delivered=True, sass_ok=True):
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
                    sass_ok=sass_ok,
                    features={"mma": mma},
                    expected=("mma",),
                    delivered=delivered,
                ),
            ),
        )

    async def _run_steps(self, agent, validations, *, choose_name=None):
        choices = choose_name or "algorithmic_changes"
        if isinstance(choices, list):
            choose = AsyncMock(
                side_effect=[
                    TechniqueChoice(name, "single", "", "g")
                    for name in choices
                ]
            )
        else:
            choose = AsyncMock(
                return_value=TechniqueChoice(
                    choices, "single", "", "g"
                )
            )
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()

    def _archive_rows(self):
        return artifacts.load_archive_nodes(self.folder)

    def _versions(self):
        return [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def _assert_versions_core_unchanged(self, before):
        after = self._versions()
        self.assertEqual(len(after), len(before))
        keys = (
            "version",
            "step",
            "node_id",
            "parent",
            "action",
            "node_stats",
            "e2e_ms",
            "bottleneck",
            "technique",
            "message",
        )
        for old, new in zip(before, after):
            for key in keys:
                self.assertEqual(new.get(key), old.get(key), key)

    def _log_rows(self):
        return [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    async def test_disabled_flag_writes_nothing_and_skips_detection(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        versions_before = self._versions()
        with patch.object(agent, "_archive_evidence", side_effect=AssertionError(
            "archive evidence must not run when disabled"
        )):
            await self._run_steps(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        self.assertFalse((self.folder / "archive.jsonl").exists())
        self.assertFalse((self.folder / "archive").exists())
        self._assert_versions_core_unchanged(versions_before)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(agent.best_node_id, "V0")
        self.assertEqual(agent.backups, [])
        self.assertTrue(
            any(row["outcome"] == "no_commit" for row in self._log_rows())
        )

    async def test_archive_writes_present_no_commit_candidate(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        versions_before = self._versions()
        code = "__global__ void v1(){}\n"
        mech = self._mechanism_patches(mma=True, delivered=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_MAX", 50
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent, [validation(code, 0.99)]
            )
        rows = self._archive_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        self.assertEqual(row["node_id"], "A001")
        self.assertEqual(row["parent"], "V0")
        self.assertEqual(
            row["action"],
            {
                "kind": "small",
                "strategy": "algorithmic_changes",
                "bottleneck": diagnosis().bottleneck,
                "step": 1,
            },
        )
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["e2e_ms"], 0.99)
        self.assertAlmostEqual(row["speedup_vs_base"], 1.0 / 0.99)
        self.assertAlmostEqual(row["speedup_vs_incumbent"], 1.0 / 0.99)
        self.assertEqual(row["code_path"], "archive/A001.cu")
        self.assertEqual(row["code_sha256"], digest)
        self.assertTrue(row["mechanism_present"])
        self.assertTrue(row["mechanism_delivered"])
        self.assertEqual(row["expected_mechanism"], ["mma"])
        self.assertTrue(row["features"]["mma"])
        self.assertIsNone(row["source_review"])
        self.assertEqual(
            row["validation"], {"correct": True, "vacuous": False}
        )
        self.assertIsNone(row["profile_path"])
        self.assertEqual(row["created_at_step"], 1)
        self.assertRegex(
            row["time"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
        )
        self.assertEqual(
            (self.folder / row["code_path"]).read_text(encoding="utf-8"),
            code,
        )
        # No commit happened: versions, best/current and backups unchanged.
        self._assert_versions_core_unchanged(versions_before)
        self.assertEqual(len(self._versions()), 1)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(agent.best_node_id, "V0")
        self.assertEqual(agent.backups, [])

    async def test_present_false_is_not_archived(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        mech = self._mechanism_patches(
            mma=False, delivered=False, sass_ok=True
        )
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        self.assertEqual(self._archive_rows(), [])
        self.assertFalse((self.folder / "archive").exists())

    async def test_delivered_false_with_present_true_still_archives(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        mech = self._mechanism_patches(
            mma=True, delivered=False, sass_ok=True
        )
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        rows = self._archive_rows()
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["mechanism_present"])
        self.assertFalse(rows[0]["mechanism_delivered"])

    async def test_duplicate_code_sha_is_not_archived_twice(self):
        agent = self._make_agent()
        agent.num_iterations = 2
        await self._initialize(agent)
        code = "__global__ void same(){}\n"
        mech = self._mechanism_patches(mma=True, delivered=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent,
                [validation(code, 0.99), validation(code, 0.98)],
            )
        self.assertEqual(len(self._archive_rows()), 1)
        self.assertEqual(
            [p.name for p in (self.folder / "archive").iterdir()],
            ["A001.cu"],
        )

    async def test_max_archive_limit_skips_later_candidates(self):
        agent = self._make_agent()
        agent.num_iterations = 2
        await self._initialize(agent)
        mech = self._mechanism_patches(mma=True, delivered=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_MAX", 1
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent,
                [
                    validation("__global__ void v1(){}\n", 0.99),
                    validation("__global__ void v2(){}\n", 0.98),
                ],
            )
        rows = self._archive_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["node_id"], "A001")
        self.assertEqual(
            [p.name for p in (self.folder / "archive").iterdir()],
            ["A001.cu"],
        )

    async def test_same_step_multiple_candidates_increment_seq(self):
        agent = self._make_agent()
        await self._initialize(agent)
        ctx = type(
            "Ctx", (), {"current_e2e": 1.0}
        )()
        agent.step_count = 1
        code1 = "__global__ void a(){}\n"
        code2 = "__global__ void b(){}\n"
        evidence = {
            "mechanism_present": True,
            "mechanism_delivered": True,
            "expected_mechanism": ["mma"],
            "features": {"mma": True},
        }
        with patch.object(agent, "_node_id_now", return_value="V0"), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ):
            for code in (code1, code2):
                agent._maybe_archive_candidate(
                    choice=TechniqueChoice(
                        "algorithmic_changes", "single", "", "g"
                    ),
                    diagnosis=diagnosis(),
                    validation=validation(code, 0.99),
                    record=None,
                    evidence=evidence,
                    base_node_id="V0",
                    decision_baseline=1.0,
                    ctx=ctx,
                    speedup=1.0 / 0.99,
                )
        rows = self._archive_rows()
        self.assertEqual(
            [row["node_id"] for row in rows], ["A001", "A001-1"]
        )
        self.assertEqual(rows[0]["parent"], "V0")
        self.assertEqual(rows[1]["parent"], "V0")
        self.assertEqual(
            (self.folder / "archive" / "A001-1.cu").read_text(
                encoding="utf-8"
            ),
            code2,
        )

    async def test_archive_write_failure_does_not_change_decision(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        versions_before = self._versions()
        mech = self._mechanism_patches(mma=True, delivered=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.artifacts.append_archive_node",
            side_effect=RuntimeError("disk full"),
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent, [validation("__global__ void v1(){}\n", 0.99)]
            )
        self._assert_versions_core_unchanged(versions_before)
        self.assertEqual(agent.current_node_id, "V0")
        self.assertEqual(agent.best_node_id, "V0")
        self.assertEqual(agent.backups, [])
        self.assertEqual(self._archive_rows(), [])
        self.assertTrue(
            any(row["outcome"] == "no_commit" for row in self._log_rows())
        )
        self.assertEqual(load_state(self.folder).current_node_id, "V0")
        self.assertTrue(
            any(
                level == "warning" and "archive capture failed" in message
                for level, message in agent.agent_logger.messages
            )
        )

    async def test_commit_candidate_is_not_archived(self):
        agent = self._make_agent()
        agent.num_iterations = 1
        await self._initialize(agent)
        mech = self._mechanism_patches(mma=True, delivered=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), mech[0], mech[1], mech[2]:
            await self._run_steps(
                agent, [validation("__global__ void v1(){}\n", 0.8)]
            )
        self.assertEqual(agent.version_count, 2)
        self.assertEqual(self._archive_rows(), [])
        self.assertFalse((self.folder / "archive").exists())


if __name__ == "__main__":
    unittest.main()
