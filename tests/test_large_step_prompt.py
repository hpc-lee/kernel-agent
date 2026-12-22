import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.agents.code_block import code_block_rule
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.prompts import build_generation_prompt
from src.agents.selection import (
    Diagnosis,
    Measurement,
    TechniqueChoice,
    generate,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = (
    "SEARCH_LARGE_STEP_ENABLED",
    "SEARCH_SAMPLE_COUNT",
    "SEARCH_LARGE_STEP_MAX_PER_NODE",
)

BASE_CODE_MARKER = "UNIQUE_BASE_CODE_MARKER"
DIFF_MARKER = "UNIQUE_DIFF_MARKER"
CONTEXT_MARKER = "UNIQUE_CONTEXT_MARKER"
CONTINUATION_MARKER = "UNIQUE_CONTINUATION_MARKER"
FAILURE_MARKER = "UNIQUE_FAILURE_MARKER"

CODE = (
    "// UNIQUE_BASE_CODE_MARKER\n"
    'extern "C" void launch_gpu_implementation(float* x, int n) {}\n'
)
DRIVER = """
#include <torch/torch.h>
void launch_gpu_implementation(float* x, int n);
int main() {
    auto x = torch::randn(
        {16}, torch::TensorOptions().dtype(torch::kFloat32));
    auto ref = x.clone();
    launch_gpu_implementation(x.data_ptr<float>(), 16);
    bool passed = torch::allclose(x, ref, 1e-2, 1e-2);
    return passed ? 0 : 1;
}
"""
GPU = "A40 / sm_86"
NCU = "Kernel: k\nDuration: 1.0 ms"


class DummyLogger:
    def warning(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.calls = []
        self.steps = []
        self.format_issues = []

    async def complete(
        self,
        prompt,
        *,
        step=None,
        purpose="",
        attempt=None,
        format_issue="",
    ):
        self.calls.append(purpose)
        self.steps.append((step, purpose, attempt))
        self.prompts.append(prompt)
        self.format_issues.append(format_issue)
        return self.responses.pop(0)


def _generation_kwargs(kb):
    return dict(
        kb=kb,
        bottleneck="memory_bandwidth_saturated",
        route="kernel",
        evidence="- Route: kernel\n- e2e: 2.0 ms",
        technique_name="vectorized_memory_access",
        generation_excerpt="Use wider vector loads. STRATEGY_EXCERPT_MARKER",
        code=CODE,
        driver_code=DRIVER,
        gpu_info=GPU,
        ncu_summary=NCU,
        target_kernel="k2",
        diagnosis_reason="DRAM is saturated",
        selection_reason="scalar loads dominate",
        commit_rule="COMMIT_RULE_MARKER: must be > 1.05x faster",
        attempt_context=f"best so far: 1.1x {CONTEXT_MARKER}",
        attempt_diff=f"- old line\n+ new line {DIFF_MARKER}",
        attempt_close=False,
        continuation_analysis=f"FIX: {CONTINUATION_MARKER}",
        failure_notes=f"- previous failure {FAILURE_MARKER}",
    )


class LargeStepPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def names(self, prompt):
        return [section.name for section in prompt.sections]

    def test_large_step_false_matches_old_call_exactly(self):
        kwargs = _generation_kwargs(self.kb)
        old_call = build_generation_prompt(**kwargs)
        explicit_false = build_generation_prompt(
            **kwargs, large_step=False
        )
        self.assertEqual(old_call.text, explicit_false.text)
        self.assertIn(BASE_CODE_MARKER, explicit_false.text)
        self.assertIn(DIFF_MARKER, explicit_false.text)
        self.assertIn(CONTEXT_MARKER, explicit_false.text)
        self.assertIn(CONTINUATION_MARKER, explicit_false.text)
        self.assertEqual(
            self.names(old_call), self.names(explicit_false)
        )

    def test_large_step_prompt_is_clean_slate_and_keeps_contracts(self):
        prompt = build_generation_prompt(
            **_generation_kwargs(self.kb), large_step=True
        )
        names = self.names(prompt)
        text = prompt.text

        # No base code or previous-attempt artifacts may leak.
        for marker in (
            BASE_CODE_MARKER,
            DIFF_MARKER,
            CONTEXT_MARKER,
            CONTINUATION_MARKER,
            FAILURE_MARKER,
        ):
            self.assertNotIn(marker, text)
        self.assertNotIn("PREVIOUS ATTEMPT ON THIS TECHNIQUE", names)
        self.assertNotIn("PREVIOUS ATTEMPTS WITH THIS TECHNIQUE", names)
        self.assertNotIn("CONTINUATION: WHY THIS STRATEGY AGAIN", names)
        self.assertNotIn("RECENT FAILURES ON THIS OPERATOR", names)

        self.assertIn("CURRENT KERNEL", names)
        self.assertIn(
            "CURRENT KERNEL: withheld — clean-slate large step; do not copy "
            "or rely on any previous implementation",
            text,
        )
        self.assertIn("clean-slate large step", text)
        self.assertIn("withheld", text)

        # Modified ROLE / large-step instruction.
        self.assertIn("LARGE STEP (CLEAN-SLATE SYNTHESIS)", names)
        self.assertLess(
            names.index("LARGE STEP (CLEAN-SLATE SYNTHESIS)"),
            names.index("HARD CONSTRAINTS"),
        )
        self.assertNotIn(
            "Apply exactly the following optimization strategy to the "
            "current kernel",
            text,
        )
        self.assertIn("from scratch", text)
        self.assertIn("algorithm or architecture", text)
        self.assertIn("tensor-core", text)
        self.assertIn("only the named optimization strategy's mechanism", text)
        self.assertIn("COMPLETE kernel file", text)
        self.assertIn("launch_gpu_implementation signature", text)
        self.assertIn("structural assumptions", text)
        self.assertIn("memory layout", text)
        self.assertIn("launch geometry", text)
        self.assertIn("algorithm family", text)

        # Required sections and contracts remain.
        for name in (
            "DIAGNOSIS",
            "COMMIT RULE",
            "TEST HARNESS",
            "TARGET GPU",
            "HARD CONSTRAINTS",
            "LIBRARY BAN",
            "ANTI-CHEAT",
            "PARAMETERIZE FOR THIS OPERATOR",
            "MEASURED-EXAMPLE SCOPE",
            "NCU PROFILE",
            "COMMENT QUALITY",
            "RESPONSE FORMAT",
        ):
            self.assertIn(name, names)
        self.assertIn("vectorized_memory_access", text)
        self.assertIn("STRATEGY_EXCERPT_MARKER", text)
        self.assertIn("COMMIT_RULE_MARKER", text)
        self.assertIn("DRAM is saturated", text)
        self.assertIn("scalar loads dominate", text)
        self.assertIn("Entry:", text)
        self.assertIn("kFloat32", text)
        self.assertIn("allclose", text)
        self.assertIn("A40 / sm_86", text)
        self.assertIn("FULL value range", text)
        self.assertIn("fp16/fp8", text)
        self.assertIn("Keep the harness dtype", text)
        self.assertIn("3xTF32", text)
        self.assertIn("CUTLASS and CuTe are forbidden", text)
        self.assertIn("Do NOT call cuBLAS", text)
        self.assertIn("C2.", text)
        self.assertIn(code_block_rule(), text)


class LargeStepGenerateTests(unittest.IsolatedAsyncioTestCase):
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
            reason="DRAM is saturated",
            operator_type="gemm",
            evidence="- evidence",
            ncu_summary=NCU,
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
            ncu_summary=NCU,
            probe_ok=True,
            evidence="- Route: kernel",
        )

    def _choice(self):
        return TechniqueChoice(
            "vectorized_memory_access",
            "single",
            "scalar loads dominate",
            "Use wider vector loads.",
        )

    async def _call_generate(
        self, chat, *, large_step, sample_index=0, sample_count=1
    ):
        return await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=self._diagnosis(),
            measurement=self._measurement(),
            choice=self._choice(),
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            large_step=large_step,
            sample_index=sample_index,
            sample_count=sample_count,
        )

    async def test_generate_passes_large_step_to_prompt_and_parses_code(self):
        generated = 'void launch_gpu_implementation(float* x, int n) {}\n'
        response = f"```cuda\n{generated}```"

        chat_old = FakeChat([response])
        code_old = await self._call_generate(chat_old, large_step=False)
        self.assertEqual(code_old, generated)
        self.assertIn(BASE_CODE_MARKER, chat_old.prompts[0])
        self.assertIn("CURRENT KERNEL", chat_old.prompts[0])

        chat_large = FakeChat([response])
        code_large = await self._call_generate(chat_large, large_step=True)
        self.assertEqual(code_large, generated)
        self.assertNotIn(BASE_CODE_MARKER, chat_large.prompts[0])
        self.assertIn("LARGE STEP (CLEAN-SLATE SYNTHESIS)", chat_large.prompts[0])
        self.assertIn("withheld", chat_large.prompts[0])

    async def test_large_step_reformat_does_not_receive_base_code(self):
        generated = 'void launch_gpu_implementation(float* x, int n) {}\n'
        chat = FakeChat(["no code block", f"```cuda\n{generated}```"])
        code = await self._call_generate(chat, large_step=True)
        self.assertEqual(code, generated)
        self.assertEqual(chat.calls, ["generate", "reformat"])
        self.assertNotIn(BASE_CODE_MARKER, chat.prompts[0])
        self.assertNotIn(BASE_CODE_MARKER, chat.prompts[1])
        self.assertIn("HARNESS CONTRACT", chat.prompts[1])
        self.assertIn("RESPONSE FORMAT", chat.prompts[1])


class PromptDiversityTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def test_default_and_single_sample_prompt_unchanged(self):
        kwargs = _generation_kwargs(self.kb)
        base = build_generation_prompt(**kwargs)
        explicit = build_generation_prompt(
            **kwargs, sample_index=0, sample_count=1
        )
        self.assertEqual(base.text, explicit.text)
        self.assertNotIn("SAMPLE DIVERSITY", base.text)

    def test_k_sample_prompt_requests_structural_diversity(self):
        prompt = build_generation_prompt(
            **_generation_kwargs(self.kb),
            sample_index=1,
            sample_count=3,
        )
        self.assertIn(
            "SAMPLE DIVERSITY",
            [section.name for section in prompt.sections],
        )
        self.assertIn("sample 2 of 3", prompt.text)
        self.assertIn("structurally distinct", prompt.text)
        self.assertIn("isomorphic", prompt.text)

    async def test_generate_passes_sample_diversity_to_prompt(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        generated = 'void launch_gpu_implementation(float* x, int n) {}\n'
        chat = FakeChat([f"```cuda\n{generated}```"])
        code = await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=Diagnosis(
                bottleneck="memory_bandwidth_saturated",
                route=Route.KERNEL,
                reason="DRAM is saturated",
                operator_type="gemm",
                evidence="- evidence",
                ncu_summary=NCU,
            ),
            measurement=Measurement(
                e2e_ms=1.0,
                kernel_ms=0.9,
                non_kernel_ms=0.1,
                share=0.1,
                durations={"k": 0.9},
                top_kernel="k",
                route=Route.KERNEL,
                ncu_summary=NCU,
                probe_ok=True,
                evidence="- Route: kernel",
            ),
            choice=TechniqueChoice(
                "vectorized_memory_access",
                "single",
                "scalar loads dominate",
                "Use wider vector loads.",
            ),
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            folder=folder,
            step=1,
            logger=DummyLogger(),
            sample_index=2,
            sample_count=4,
        )
        self.assertEqual(code, generated)
        self.assertIn("sample 3 of 4", chat.prompts[0])
        self.assertIn("SAMPLE DIVERSITY", chat.prompts[0])


class LargeStepConfigTests(unittest.TestCase):
    def _run_config(self, overrides=None):
        env = dict(os.environ)
        for key in CONFIG_KEYS:
            env.pop(key, None)
        env.update(overrides or {})
        code = (
            "import json\n"
            "from src.config.config import config\n"
            "keys = " + repr(CONFIG_KEYS) + "\n"
            "print(json.dumps({k: getattr(config, k) for k in keys}))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_defaults(self):
        values = self._run_config()
        self.assertIs(values["SEARCH_LARGE_STEP_ENABLED"], False)
        self.assertEqual(values["SEARCH_SAMPLE_COUNT"], 1)
        self.assertEqual(values["SEARCH_LARGE_STEP_MAX_PER_NODE"], 1)

    def test_env_override_and_clamps(self):
        values = self._run_config(
            {
                "SEARCH_LARGE_STEP_ENABLED": "yes",
                "SEARCH_SAMPLE_COUNT": "0",
                "SEARCH_LARGE_STEP_MAX_PER_NODE": "-5",
            }
        )
        self.assertIs(values["SEARCH_LARGE_STEP_ENABLED"], True)
        self.assertEqual(values["SEARCH_SAMPLE_COUNT"], 1)
        self.assertEqual(values["SEARCH_LARGE_STEP_MAX_PER_NODE"], 0)
        maxed = self._run_config(
            {"SEARCH_SAMPLE_COUNT": "4", "SEARCH_LARGE_STEP_MAX_PER_NODE": "3"}
        )
        self.assertEqual(maxed["SEARCH_SAMPLE_COUNT"], 4)
        self.assertEqual(maxed["SEARCH_LARGE_STEP_MAX_PER_NODE"], 3)


if __name__ == "__main__":
    unittest.main()
