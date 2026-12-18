import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import KernelAgent, _LoopContext
from src.agents.errors import FeedbackError, ServiceUnavailableAbort
from src.agents.knowledge import KnowledgeBase
from src.agents.llm import NoResponseError
from src.agents.resume import load_state
from tests.test_agent_loop import (
    DummyLogger,
    choice,
    diagnosis,
    measurement,
    validation,
)


class LlmFaultRetryTests(unittest.IsolatedAsyncioTestCase):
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
        self.agent = KernelAgent(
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
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )

    def tearDown(self):
        self.tmp.cleanup()

    async def _initialize(self):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("seed", 1.0)),
        ):
            await self.agent.initialize()
        self.agent.step_count = 1

    def _ctx(self):
        return _LoopContext(
            current_code=self.agent.init_code,
            current_e2e=1.0,
            measurement_cache={},
        )

    def _timeout(self):
        exc = NoResponseError("request timeout")
        exc.kb_stop = "request-timeout"
        return exc

    async def test_generation_llm_timeout_retries_without_spending_step(self):
        await self._initialize()
        ctx = self._ctx()
        generate = AsyncMock(side_effect=self._timeout())
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch("src.agents.selection.generate", new=generate):
            outcome = await self.agent._run_one_step(ctx)
        self.assertEqual(outcome, "retry")
        self.assertEqual(generate.await_count, 1)
        state = load_state(self.folder)
        self.assertEqual(state.next_step, 1)
        self.assertNotIn("algorithmic_changes", self.agent.tried_on_version)
        events = [
            line
            for line in (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(events), 1)
        self.assertIn('"stage": "generate_llm"', events[0])
        self.assertIn('"error_kind": "llm-service"', events[0])

    async def test_consecutive_llm_faults_trip_outage_breaker(self):
        await self._initialize()
        ctx = self._ctx()
        from src.config import config

        failures = config.INFRA_MAX_CONSECUTIVE_FAILURES
        generate = AsyncMock(side_effect=self._timeout())
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch("src.agents.selection.generate", new=generate):
            for _ in range(failures - 1):
                self.assertEqual(
                    await self.agent._run_one_step(ctx), "retry"
                )
            with self.assertRaises(ServiceUnavailableAbort):
                await self.agent._run_one_step(ctx)
        self.assertEqual(generate.await_count, failures)

    async def test_parse_error_still_consumes_step(self):
        await self._initialize()
        ctx = self._ctx()
        parse_error = FeedbackError("no complete code block")
        parse_error.kb_stop = "parse-error"
        with patch(
            "src.agents.selection.generate",
            new=AsyncMock(side_effect=parse_error),
        ):
            result = await self.agent._candidate_phase(
                ctx,
                AsyncMock(),
                diagnosis(),
                choice(),
                measurement(),
                "code",
                "V0",
                "V0/init.cu",
                1.0,
                "",
                None,
                None,
                "",
            )
        self.assertIsNone(result)
        state = load_state(self.folder)
        self.assertEqual(state.next_step, 2)

    async def test_direction_parse_error_still_consumes_step(self):
        await self._initialize()
        ctx = self._ctx()
        parse_error = FeedbackError("no selected bottleneck field")
        parse_error.kb_stop = "parse-error"
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(side_effect=parse_error),
        ):
            result = await self.agent._direction_phase(
                ctx, AsyncMock(return_value=measurement())
            )
        self.assertIsNone(result)
        state = load_state(self.folder)
        self.assertEqual(state.next_step, 2)
        self.assertEqual(self.agent.faults.direction, 0)
        self.assertEqual(self.agent.faults.outage.count, 0)
        events = [
            json.loads(line)
            for line in (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(events[-1]["stage"], "direction_llm")
        self.assertEqual(events[-1]["error_kind"], "llm")


if __name__ == "__main__":
    unittest.main()
