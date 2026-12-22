import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import reference, roofline
from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.agents.selection import TechniqueChoice
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)

ROOT = Path(__file__).resolve().parents[1]

EXAMPLE_ROW = {
    "operator": "op",
    "semantic": "gemm_fp32",
    "flops": 137400000000,
    "dram_bytes": 230000000,
    "ai": 585,
    "engine": "tf32_tc",
    "memory_bound_ms": 0.04,
    "compute_bound_ms": 0.278,
    "roofline_ms": 0.278,
    "bound": "compute:tf32_tc",
}
EXPECTED_LINE = (
    "Analytic roofline: at least 0.23 GB must cross DRAM and 137.4 GFLOP "
    "must be computed (AI 585 FLOP/B, tf32_tc engine), so no implementation "
    "can beat 0.278 ms; the binding limit is compute:tf32_tc. The current "
    "version takes 0.883 ms, 3.2x the roofline."
)


class RooflineConfigTests(unittest.TestCase):
    def test_default_empty_and_env_override(self):
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "print(json.dumps(config.ROOFLINE_PATH))\n"
        )
        env = dict(os.environ)
        env.pop("ROOFLINE_PATH", None)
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
        self.assertEqual(default, "")
        env["ROOFLINE_PATH"] = "/tmp/roofline.json"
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
        self.assertEqual(overridden, "/tmp/roofline.json")


class RooflineEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.op_dir = "001_Square_matrix_multiplication"
        self.driver = self.folder / self.op_dir / "driver.cpp"
        self.driver.parent.mkdir(parents=True)
        self.driver.write_text(
            "void launch_gpu_implementation(float*, int);\n"
        )
        self.init = self.folder / self.op_dir / "init.cu"
        self.init.write_text("__global__ void k(){}\n")
        (self.folder / self.op_dir / "ncu_driver.cpp").write_text(
            "// ncu driver\nvoid launch_gpu_implementation(float*, int);\n"
        )
        self.kb = KnowledgeBase.load()

    def tearDown(self):
        self.tmp.cleanup()

    def _write_roofline(self, payload, name="roofline.json"):
        path = self.folder / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(
                json.dumps(payload), encoding="utf-8"
            )
        return path

    def _make_agent(self, logger=None):
        return KernelAgent(
            agent_name="test",
            base_folder=self.folder / self.op_dir / "run",
            logger=logger or DummyLogger(),
            model="m",
            gpu_model="__none__",
            gpu_sm="sm_86",
            test_code_path=self.driver,
            init_code_path=self.init,
            knowledge=self.kb,
            chat=AsyncMock(),
            profiler=AsyncMock(),
            evaluator=AsyncMock(),
        )

    def test_exact_line_numbers_and_ratio(self):
        row = dict(EXAMPLE_ROW)
        self.assertEqual(roofline.roofline_text(row, 0.883), EXPECTED_LINE)

    def test_loader_matches_operator_and_misses_others(self):
        path = self._write_roofline(
            {"gpu": "A40", "rows": [dict(EXAMPLE_ROW, operator="other"),
                                    dict(EXAMPLE_ROW, operator=self.op_dir)]}
        )
        row = roofline.load_roofline_row(str(path), self.op_dir)
        self.assertIsNotNone(row)
        self.assertEqual(row["operator"], self.op_dir)
        self.assertEqual(row["engine"], "tf32_tc")
        self.assertIsNone(roofline.load_roofline_row(str(path), "absent"))
        self.assertEqual(roofline.roofline_text(None, 1.0), "")

    def test_bad_json_and_missing_fields_raise(self):
        bad = self._write_roofline("{not json", "bad.json")
        with self.assertRaises(roofline.RooflineError):
            roofline.load_roofline_row(str(bad), self.op_dir)
        missing = dict(EXAMPLE_ROW, operator=self.op_dir)
        missing.pop("roofline_ms")
        path = self._write_roofline(
            {"gpu": "A40", "rows": [missing]}, "missing.json"
        )
        with self.assertRaises(roofline.RooflineError):
            roofline.load_roofline_row(str(path), self.op_dir)

    def test_agent_warns_once_on_bad_file_and_keeps_context(self):
        bad = self._write_roofline("{broken", "broken.json")
        logger = DummyLogger()
        with patch(
            "src.agents.agent.config.ROOFLINE_PATH", str(bad)
        ):
            agent = self._make_agent(logger)
        self.assertIsNone(agent.roofline_row)
        warnings = [
            message
            for level, message in logger.messages
            if level == "warning" and "Roofline evidence skipped" in message
        ]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(agent._step_reference_line(1.0), "")

    def test_unmatched_operator_context_byte_identical(self):
        path = self._write_roofline(
            {"gpu": "A40", "rows": [dict(EXAMPLE_ROW, operator="other_op")]}
        )
        with patch(
            "src.agents.agent.config.ROOFLINE_PATH", str(path)
        ):
            agent = self._make_agent()
        self.assertIsNone(agent.roofline_row)
        agent.reference_ms = 2.0
        expected = reference.reference_text(2.0, 1.0)
        self.assertEqual(agent._step_reference_line(1.0), expected)

    def test_empty_path_does_not_read_file(self):
        with patch(
            "src.agents.agent.config.ROOFLINE_PATH", ""
        ), patch(
            "src.agents.roofline.load_roofline_row",
            side_effect=AssertionError("must not read roofline file"),
        ):
            agent = self._make_agent()
        self.assertIsNone(agent.roofline_row)

    async def test_hit_appends_one_line_to_step_decision_context(self):
        path = self._write_roofline(
            {"gpu": "A40", "rows": [dict(EXAMPLE_ROW, operator=self.op_dir)]}
        )
        with patch(
            "src.agents.agent.config.ROOFLINE_PATH", str(path)
        ):
            agent = self._make_agent()
        agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )
        agent.evaluator.recomputes_on_repeat = AsyncMock(return_value=True)
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                return_value=validation("__global__ void k(){}\n", 1.0)
            ),
        ):
            await agent.initialize()
        agent.reference_ms = 2.0
        self.assertEqual(
            agent._step_reference_line(0.883),
            reference.reference_text(2.0, 0.883)
            + "\n"
            + EXPECTED_LINE,
        )
        # Run one step and confirm the diagnosis/selection context carries
        # the roofline line.
        agent.num_iterations = 1
        diagnose = AsyncMock(return_value=diagnosis())
        code = "__global__ void v1(){}\n"
        patches = (
            patch(
                "src.agents.selection.measure_and_route",
                new=AsyncMock(return_value=measurement()),
            ),
            patch("src.agents.selection.diagnose", new=diagnose),
            patch(
                "src.agents.selection.choose_technique",
                new=AsyncMock(
                    return_value=TechniqueChoice(
                        "vectorized_memory_access", "single", "", "g"
                    )
                ),
            ),
            patch(
                "src.agents.selection.generate",
                new=AsyncMock(return_value=code),
            ),
            patch(
                "src.agents.selection.repair_until_valid",
                new=AsyncMock(return_value=validation(code, 0.99)),
            ),
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await agent.run()
        reference_text = diagnose.await_args.kwargs["reference_text"]
        self.assertIn("Analytic roofline:", reference_text)
        self.assertIn("the roofline.", reference_text)


if __name__ == "__main__":
    unittest.main()
