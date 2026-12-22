import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents import artifacts, selection
from src.agents.agent import KernelAgent, _LoopContext
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.llm import NoResponseError
from src.agents.selection import (
    Diagnosis,
    Measurement,
    TechniqueChoice,
    generate,
)
from tests.test_agent_loop import (
    DummyLogger,
    diagnosis,
    measurement,
    validation,
)


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.steps = []

    async def complete(
        self,
        prompt,
        *,
        step=None,
        purpose="",
        attempt=None,
        format_issue="",
    ):
        self.steps.append((step, purpose, attempt))
        return self.responses.pop(0)


class GenerateSampleIndexTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _diagnosis(self):
        return Diagnosis(
            bottleneck="memory_bandwidth_saturated",
            route=Route.KERNEL,
            reason="why",
            operator_type="gemm",
            evidence="- ev",
            ncu_summary="NCU",
        )

    def _measurement(self):
        return Measurement(
            e2e_ms=1.0,
            kernel_ms=0.9,
            non_kernel_ms=0.1,
            share=0.1,
            durations={"k": 0.9},
            top_kernel="k",
            route=Route.KERNEL,
            ncu_summary="NCU",
            probe_ok=True,
            evidence="- ev",
        )

    async def _call(self, chat, sample_index):
        return await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=self._diagnosis(),
            measurement=self._measurement(),
            choice=TechniqueChoice("algorithmic_changes", "single", "", "g"),
            code="base",
            driver_code="void launch_gpu_implementation(float*, int);\n",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            sample_index=sample_index,
        )

    async def test_sample_index_passed_as_attempt_and_default_none(self):
        code = "void launch_gpu_implementation(float*, int) {}\n"
        response = f"```cuda\n{code}```"
        chat = FakeChat([response])
        self.assertEqual(await self._call(chat, 0), code)
        self.assertEqual(chat.steps, [(1, "generate", None)])

        chat = FakeChat([response])
        self.assertEqual(await self._call(chat, 2), code)
        self.assertEqual(chat.steps, [(1, "generate", 2)])

        chat = FakeChat(["no code", response])
        self.assertEqual(await self._call(chat, 1), code)
        self.assertEqual(
            chat.steps,
            [(1, "generate", 1), (1, "reformat", 1)],
        )


class SampleKWiringTests(unittest.IsolatedAsyncioTestCase):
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

    async def _candidate(self, agent, measurement_value=None):
        ctx = _LoopContext(
            current_code=(self.folder / "V0" / "init.cu").read_text(
                encoding="utf-8"
            ),
            current_e2e=1.0,
            measurement_cache={},
        )
        return await agent._candidate_phase(
            ctx,
            AsyncMock(),
            diagnosis(),
            TechniqueChoice("algorithmic_changes", "single", "", "g"),
            measurement_value or measurement(),
            "base",
            "V0",
            "V0/init.cu",
            1.0,
            "",
            None,
            None,
            "",
        )

    async def test_k1_default_single_generate_and_repair(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        generate_mock = AsyncMock(return_value="__global__ void one(){}\n")
        repair_mock = AsyncMock(
            return_value=validation("__global__ void one(){}\n", 0.9)
        )
        with patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertEqual(generate_mock.await_count, 1)
        self.assertEqual(repair_mock.await_count, 1)
        self.assertNotIn("sample_index", generate_mock.await_args.kwargs)
        self.assertEqual(result[0].e2e_ms, 0.9)
        self.assertEqual(result[0].code, "__global__ void one(){}\n")

    async def test_k3_selects_fastest_and_saves_non_selected(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        codes = [
            "__global__ void s0(){}\n",
            "__global__ void s1(){}\n",
            "__global__ void s2(){}\n",
        ]
        generate_mock = AsyncMock(side_effect=codes)
        repair_mock = AsyncMock(
            side_effect=[
                validation(codes[0], 0.95),
                validation(codes[1], 0.85),
                validation(codes[2], 0.99),
            ]
        )
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 3
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertEqual(generate_mock.await_count, 3)
        self.assertEqual(
            [call.kwargs["sample_index"] for call in generate_mock.await_args_list],
            [0, 1, 2],
        )
        self.assertEqual(
            [call.kwargs["sample_count"] for call in generate_mock.await_args_list],
            [3, 3, 3],
        )
        self.assertEqual(repair_mock.await_count, 3)
        self.assertEqual(result[0].e2e_ms, 0.85)
        self.assertEqual(result[0].code, codes[1])
        self.assertEqual(
            sorted(p.name for p in (self.folder / "attempts").glob("*")),
            [
                "step1_algorithmic_changes_sample0.cu",
                "step1_algorithmic_changes_sample2.cu",
            ],
        )
        self.assertEqual(
            (self.folder / "attempts" /
             "step1_algorithmic_changes_sample0.cu").read_text(),
            codes[0],
        )
        self.assertTrue(
            any(
                "sampled 3 candidates: valid=3 duplicate=0 "
                "chose=sample1" in message
                for _, message in agent.agent_logger.messages
            )
        )

    async def test_k3_duplicate_generated_code_skips_repair(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        codes = [
            "__global__ void same(){}\n",
            "__global__ void same(){}\n",
            "__global__ void other(){}\n",
        ]
        generate_mock = AsyncMock(side_effect=codes)
        repair_mock = AsyncMock(
            side_effect=[
                validation(codes[0], 0.9),
                validation(codes[2], 0.88),
            ]
        )
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 3
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertEqual(generate_mock.await_count, 3)
        self.assertEqual(repair_mock.await_count, 2)
        self.assertEqual(
            [call.kwargs["code"] for call in repair_mock.await_args_list],
            [codes[0], codes[2]],
        )
        self.assertEqual(result[0].e2e_ms, 0.88)
        self.assertEqual(result[0].code, codes[2])
        self.assertTrue(
            any(
                "sampled 3 candidates: valid=2 duplicate=1 "
                "chose=sample2" in message
                for _, message in agent.agent_logger.messages
            )
        )

    async def test_k3_partial_failure_selects_successful_sample(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        codes = ["__global__ void a(){}\n", "__global__ void b(){}\n"]
        generate_mock = AsyncMock(side_effect=[codes[0], codes[1]])
        repair_mock = AsyncMock(
            side_effect=[RuntimeError("bad sample"), validation(codes[1], 0.9)]
        )
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 2
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertEqual(repair_mock.await_count, 2)
        self.assertEqual(result[0].code, codes[1])
        self.assertEqual(result[0].e2e_ms, 0.9)

    async def test_k_all_fail_goes_through_step_failure_path(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        generate_mock = AsyncMock(
            side_effect=["__global__ void a(){}\n", "__global__ void b(){}\n"]
        )
        repair_mock = AsyncMock(
            side_effect=[
                RuntimeError("failure one"),
                RuntimeError("failure two"),
            ]
        )
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 2
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertIsNone(result)
        self.assertEqual(repair_mock.await_count, 2)
        last = (self.folder / "optimization_log.jsonl").read_text().splitlines()[-1]
        self.assertIn("failure two", last)
        self.assertIn("no_candidate", last)

    async def test_k_service_fault_aborts_sampling_for_retry(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        timeout = NoResponseError("request timeout")
        timeout.kb_stop = "request-timeout"
        generate_mock = AsyncMock(
            side_effect=[
                "__global__ void first(){}\n",
                timeout,
                "__global__ void third(){}\n",
            ]
        )
        repair_mock = AsyncMock(
            return_value=validation("__global__ void first(){}\n", 0.9)
        )
        with patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 3
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent)
        self.assertEqual(result, "retry")
        self.assertEqual(generate_mock.await_count, 2)
        self.assertEqual(repair_mock.await_count, 1)

    async def test_k3_large_step_count_incremented_once(self):
        agent = self._make_agent()
        await self._initialize(agent)
        agent.step_count = 1
        meas = measurement()
        meas.features_ok = True
        meas.features = {"mma": False}
        codes = [
            "__global__ void s0(){}\n",
            "__global__ void s1(){}\n",
            "__global__ void s2(){}\n",
        ]
        generate_mock = AsyncMock(side_effect=codes)
        repair_mock = AsyncMock(
            side_effect=[
                validation(codes[0], 0.95),
                validation(codes[1], 0.90),
                validation(codes[2], 0.99),
            ]
        )
        with patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_ENABLED", True
        ), patch(
            "src.agents.agent.config.SEARCH_LARGE_STEP_MAX_PER_NODE", 5
        ), patch(
            "src.agents.agent.config.SEARCH_SAMPLE_COUNT", 3
        ), patch(
            "src.agents.selection.generate", new=generate_mock
        ), patch(
            "src.agents.selection.repair_until_valid", new=repair_mock
        ):
            result = await self._candidate(agent, meas)
        self.assertEqual(result[0].e2e_ms, 0.90)
        self.assertEqual(generate_mock.await_count, 3)
        self.assertEqual(
            [call.kwargs["sample_index"] for call in generate_mock.await_args_list],
            [0, 1, 2],
        )
        self.assertTrue(
            all(
                call.kwargs["large_step"]
                for call in generate_mock.await_args_list
            )
        )
        self.assertEqual(agent.large_step_count, 1)
        self.assertEqual(agent.node_scopes["V0"]["large_step_count"], 1)
        self.assertEqual(
            sum(
                "large-step clean-slate synthesis" in message
                for _, message in agent.agent_logger.messages
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
