import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts
from src.agents.agent import KernelAgent, _LoopContext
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


class SampleArchiveConfigTests(unittest.TestCase):
    def test_default_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps({"
            "'sample': config.SEARCH_SAMPLE_ARCHIVE,"
            "'archive': config.SEARCH_ARCHIVE_ENABLED,"
            "'max': config.SEARCH_ARCHIVE_MAX}))\n"
        )
        env = dict(os.environ)
        for key in (
            "SEARCH_SAMPLE_ARCHIVE",
            "SEARCH_ARCHIVE_ENABLED",
            "SEARCH_ARCHIVE_MAX",
        ):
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
        self.assertIs(default["sample"], False)
        self.assertIs(default["archive"], False)
        self.assertEqual(default["max"], 50)
        env["SEARCH_SAMPLE_ARCHIVE"] = "true"
        env["SEARCH_ARCHIVE_MAX"] = "3"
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
        self.assertIs(overridden["sample"], True)
        self.assertEqual(overridden["max"], 3)


class SampleArchiveTests(unittest.IsolatedAsyncioTestCase):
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

    def _ctx(self):
        return _LoopContext(
            current_code=(self.folder / "V0" / "init.cu").read_text(
                encoding="utf-8"
            ),
            current_e2e=1.0,
            measurement_cache={},
        )

    async def _candidate(self, agent, codes, e2es, repairs=None):
        agent.step_count = 1
        generate_mock = AsyncMock(side_effect=codes)
        if repairs is None:
            repairs = [
                validation(code, e2e)
                for code, e2e in zip(codes, e2es)
            ]
        repair_mock = AsyncMock(side_effect=repairs)
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", len(codes)
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await agent._candidate_phase(
                self._ctx(),
                AsyncMock(),
                diagnosis(),
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                measurement(),
                "base",
                "V0",
                "V0/init.cu",
                1.0,
                "",
                None,
                None,
                "",
            )
        return result

    def _mechanism_patches(self, *, mma=True):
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
                    features={"mma": mma},
                    expected=("mma",),
                    delivered=mma,
                ),
            ),
        )

    def _archive_rows(self):
        return artifacts.load_archive_nodes(self.folder)

    async def test_both_flags_archive_non_selected_sample(self):
        agent = self._make_agent()
        await self._initialize(agent)
        codes = [
            "__global__ void chosen(){}\n",
            "__global__ void spare(){}\n",
        ]
        mech = self._mechanism_patches(mma=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_SAMPLE_ARCHIVE", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_MAX", 50
        ), mech[0], mech[1], mech[2]:
            result = await self._candidate(
                agent, codes, [0.9, 0.95]
            )
        self.assertEqual(result[0].code, codes[0])
        rows = self._archive_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["node_id"], "A001")
        self.assertEqual(row["parent"], "V0")
        self.assertEqual(
            row["code_sha256"],
            hashlib.sha256(codes[1].encode("utf-8")).hexdigest(),
        )
        self.assertEqual(
            row["validation"], {"correct": True, "vacuous": False}
        )
        code_file = self.folder / row["code_path"]
        self.assertTrue(code_file.exists())
        self.assertEqual(code_file.read_text(encoding="utf-8"), codes[1])
        self.assertEqual(len(agent.nodes), 2)
        node = agent._find_node("A001")
        self.assertIsNotNone(node)
        self.assertEqual(node["parent"], "V0")
        self.assertEqual(node["status"], "archived")
        self.assertEqual(node["stats"]["attempts"], 0)
        self.assertEqual(node["stats"]["commits"], 0)
        self.assertEqual(node["stats"]["reward_count"], 0)
        self.assertEqual(node["stats"]["reward_sum"], 0.0)
        # The chosen sample is not archived; its normal path is untouched.
        self.assertNotEqual(result[0].code, row_code(code_file))
        self.assertTrue(
            any(
                "archived non-selected sample 1 as A001" in message
                for _, message in agent.agent_logger.messages
            )
        )
        # Existing non-selected sample snapshot is preserved.
        self.assertTrue(
            (
                self.folder
                / "attempts"
                / "step1_algorithmic_changes_sample1.cu"
            ).exists()
        )

    async def test_duplicate_sha_not_registered_twice(self):
        agent = self._make_agent()
        await self._initialize(agent)
        codes = [
            "__global__ void chosen(){}\n",
            "__global__ void g1(){}\n",
            "__global__ void g2(){}\n",
        ]
        shared = "__global__ void shared(){}\n"
        repairs = [
            validation(codes[0], 0.9),
            validation(shared, 0.95),
            validation(shared, 0.96),
        ]
        mech = self._mechanism_patches(mma=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_SAMPLE_ARCHIVE", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_MAX", 50
        ), mech[0], mech[1], mech[2]:
            await self._candidate(agent, codes, None, repairs=repairs)
        self.assertEqual(len(self._archive_rows()), 1)
        self.assertEqual(len(agent.nodes), 2)

    async def test_archive_max_skips_extra_samples(self):
        agent = self._make_agent()
        await self._initialize(agent)
        codes = [
            "__global__ void chosen(){}\n",
            "__global__ void s1(){}\n",
            "__global__ void s2(){}\n",
        ]
        mech = self._mechanism_patches(mma=True)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_SAMPLE_ARCHIVE", True
        ), patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_MAX", 1
        ), mech[0], mech[1], mech[2]:
            await self._candidate(agent, codes, [0.9, 0.95, 0.96])
        rows = self._archive_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            [p.name for p in (self.folder / "archive").iterdir()],
            ["A001.cu"],
        )
        self.assertEqual(len(agent.nodes), 2)

    async def test_either_flag_off_does_not_register(self):
        for archive_enabled, sample_archive in (
            (False, True),
            (True, False),
            (False, False),
        ):
            with self.subTest(
                archive=archive_enabled, sample=sample_archive
            ):
                folder = self.folder / f"{archive_enabled}_{sample_archive}"
                folder.mkdir()
                (folder / "driver.cpp").write_text(
                    "void launch_gpu_implementation(float*, int);\n"
                )
                (folder / "init.cu").write_text(
                    "__global__ void k(){}\n"
                )
                (folder / "ncu_driver.cpp").write_text(
                    "// ncu driver\n"
                    "void launch_gpu_implementation(float*, int);\n"
                )
                agent = KernelAgent(
                    agent_name="test",
                    base_folder=folder,
                    logger=DummyLogger(),
                    model="m",
                    gpu_model="__none__",
                    gpu_sm="sm_86",
                    test_code_path=folder / "driver.cpp",
                    init_code_path=folder / "init.cu",
                    knowledge=self.kb,
                    chat=AsyncMock(),
                    profiler=AsyncMock(),
                    evaluator=AsyncMock(),
                )
                agent.evaluator.verification_is_vacuous = AsyncMock(
                    return_value=False
                )
                agent.evaluator.recomputes_on_repeat = AsyncMock(
                    return_value=True
                )
                with patch(
                    "src.agents.selection.repair_until_valid",
                    new=AsyncMock(
                        return_value=validation(
                            "__global__ void k(){}\n", 1.0
                        )
                    ),
                ):
                    await agent.initialize()
                codes = [
                    "__global__ void chosen(){}\n",
                    "__global__ void spare(){}\n",
                ]
                agent.step_count = 1
                mech = self._mechanism_patches(mma=True)
                with patch(
                    "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED",
                    archive_enabled,
                ), patch(
                    "src.agents.agent.config.SEARCH_SAMPLE_ARCHIVE",
                    sample_archive,
                ), patch(
                    "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 2
                ), patch(
                    "src.agents.selection.generate",
                    new=AsyncMock(side_effect=codes),
                ), patch(
                    "src.agents.selection.repair_until_valid",
                    new=AsyncMock(
                        side_effect=[
                            validation(codes[0], 0.9),
                            validation(codes[1], 0.95),
                        ]
                    ),
                ), mech[0], mech[1], mech[2]:
                    await agent._candidate_phase(
                        _LoopContext(
                            current_code=(
                                folder / "V0" / "init.cu"
                            ).read_text(encoding="utf-8"),
                            current_e2e=1.0,
                            measurement_cache={},
                        ),
                        AsyncMock(),
                        diagnosis(),
                        TechniqueChoice(
                            "algorithmic_changes", "single", "", "g"
                        ),
                        measurement(),
                        "base",
                        "V0",
                        "V0/init.cu",
                        1.0,
                        "",
                        None,
                        None,
                        "",
                    )
                self.assertEqual(
                    artifacts.load_archive_nodes(folder), []
                )
                self.assertFalse((folder / "archive").exists())
                self.assertEqual(len(agent.nodes), 1)
                self.assertTrue(
                    (
                        folder
                        / "attempts"
                        / "step1_algorithmic_changes_sample1.cu"
                    ).exists()
                )

    async def test_mechanism_absent_is_not_archived(self):
        agent = self._make_agent()
        await self._initialize(agent)
        codes = [
            "__global__ void chosen(){}\n",
            "__global__ void spare(){}\n",
        ]
        mech = self._mechanism_patches(mma=False)
        with patch(
            "src.agents.agent.config.SEARCH_ARCHIVE_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_SAMPLE_ARCHIVE", True
        ), mech[0], mech[1], mech[2]:
            await self._candidate(agent, codes, [0.9, 0.95])
        self.assertEqual(self._archive_rows(), [])
        self.assertFalse((self.folder / "archive").exists())
        self.assertEqual(len(agent.nodes), 1)


def row_code(path):
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
