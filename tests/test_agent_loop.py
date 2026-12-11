import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from src.agents.agent import (
    COMMIT_SPEEDUP_THRESHOLD,
    KernelAgent,
)
from src.agents import (
    artifacts,
    cute_api,
    cute_examples,
    cute_fragment,
    cute_index,
    cute_probe,
)
from src.agents.errors import (
    CompileError,
    FeedbackError,
    NetworkError,
    ServiceUnavailableAbort,
)
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.llm import NoResponseError
from src.agents.prompts import build_generation_prompt, render_history_line
from src.agents.selection import (
    Diagnosis,
    Measurement,
    NO_LAUNCHER_BOTTLENECK,
    TechniqueChoice,
    Validation,
)
from src.config import config


class DummyLogger:
    def __init__(self):
        self.messages = []

    def bind(self, **kwargs):
        return self

    def _record(self, level, message):
        self.messages.append((level, str(message)))

    def info(self, message, *args, **kwargs):
        self._record("info", message)

    def warning(self, message, *args, **kwargs):
        self._record("warning", message)

    def error(self, message, *args, **kwargs):
        self._record("error", message)


SATURATED_NCU = """Kernel: k
  Compute (SM) throughput: 95.0 %
  Memory throughput (SOL): 40.0 %
  DRAM throughput: 35.0 %
  Achieved Occupancy: 70.0 %
  Waves per SM: 2.0
  Tensor core utilization: 96.0 %
  FMA (FP32) pipe utilization: 10.0 %
  Global load coalescing (sectors/request): 4 sector
  Shared memory bank conflicts: 0
  Local memory load sectors (register spills): 0 sector"""


def measurement(route=Route.KERNEL):
    return Measurement(
        e2e_ms=1.0,
        kernel_ms=0.9,
        non_kernel_ms=0.1,
        share=0.1,
        durations={"k": 0.9},
        top_kernel="k",
        route=route,
        ncu_summary="NCU",
        probe_ok=True,
        evidence="- evidence",
    )


def diagnosis():
    return Diagnosis(
        bottleneck="high_level_inefficiency",
        route=Route.KERNEL,
        reason="because",
        operator_type="gemm",
        evidence="- evidence",
        ncu_summary="NCU",
    )


def choice():
    return TechniqueChoice(
        name="algorithmic_changes",
        kind="single",
        reason="cheaper",
        generation_excerpt="generation",
    )


def validation(code, e2e, attempt=1, binary=None):
    return Validation(
        code=code,
        binary_path=binary or Path("/tmp/fake.bin"),
        e2e_ms=e2e,
        attempt=attempt,
    )


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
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
        # Keep the pre-fragment card/example path in the existing tests.
        # Fragment-specific tests override this inner patch.
        self.fragment_patch = patch.object(
            cute_fragment,
            "usable",
            return_value={
                "ka_gemm_stage1": "unavailable in tests",
                "ka_gemm_pipeline": "unavailable in tests",
            },
        )
        self.fragment_patch.start()

    def tearDown(self):
        self.fragment_patch.stop()
        self.tmp.cleanup()

    async def _initialize(self, code="__global__ void k(){}\n", e2e=1.0):
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation(code, e2e)),
        ):
            await self.agent.initialize()

    async def test_initialize_commits_v0(self):
        await self._initialize(code="repaired", e2e=1.5)
        self.assertTrue((self.folder / "V0" / "init.cu").exists())
        self.assertEqual(
            (self.folder / "V0" / "init.cu").read_text(encoding="utf-8"),
            "repaired",
        )
        self.assertEqual(
            (self.folder / "init.cu").read_text(encoding="utf-8"),
            "repaired",
        )
        self.assertEqual(self.agent.version_count, 1)
        self.assertEqual(self.agent.initial_e2e, 1.5)

    async def test_initialize_timeout_reports_the_request_timeout_reason(self):
        timeout = NoResponseError("seed repair did not finish")
        timeout.kb_stop = "request-timeout"
        with patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=timeout),
        ):
            with self.assertRaisesRegex(RuntimeError, "LLM request timed out"):
                await self.agent.initialize()

    def test_harness_is_frozen_without_recording_hashes(self):
        frozen_driver = self.folder / "harness" / "driver.cpp"
        frozen_ncu = self.folder / "harness" / "ncu_driver.cpp"
        self.assertEqual(self.agent.test_code_path, frozen_driver)
        self.assertEqual(self.agent.ncu_driver_path, frozen_ncu)
        self.assertEqual(
            frozen_driver.read_text(encoding="utf-8"),
            "void launch_gpu_implementation(float*, int);\n",
        )
        meta = json.loads(
            (self.folder / "harness.json").read_text(encoding="utf-8")
        )
        self.assertIn("driver_source", meta)
        self.assertNotIn("driver_sha256", meta)
        self.assertNotIn("ncu_driver_sha256", meta)

        # Editing the source changes neither the frozen copy nor what the
        # agent compiles; the change is reported exactly once.
        (self.folder / "driver.cpp").write_text("changed\n")
        self.assertEqual(self.agent.test_code_path, frozen_driver)
        self.assertIn("launch_gpu_implementation", self.agent.test_code)
        self.agent._warn_if_harness_changed()
        self.agent._warn_if_harness_changed()
        warnings = [
            message
            for level, message in self.agent.agent_logger.messages
            if level == "warning"
        ]
        self.assertEqual(len(warnings), 1)
        self.assertIn("driver.cpp changed", warnings[0])

    async def test_runs_all_iterations_even_when_profile_is_saturated(self):
        await self._initialize()
        self.agent.num_iterations = 3
        saturated = replace(measurement(), ncu_summary=SATURATED_NCU)
        measure = AsyncMock(return_value=saturated)
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        validations = [
            validation("c1", 0.50),
            validation("c2", 0.25),
            validation("c3", 0.125),
        ]
        patches = self._loop_patches(
            choose, validations, measure=measure
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()

        self.assertEqual(self.agent.step_count, 3)
        versions = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertIn(3, [row["step"] for row in versions])
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertIn(3, [row["step"] for row in rows])
        self.assertFalse(
            any(row.get("event") == "early_stop" for row in rows)
        )

    def test_no_early_stop_symbols_remain(self):
        src = Path(__file__).resolve().parents[1] / "src"
        tokens = (
            "early_stop",
            "EARLY_STOP",
            "should_stop_early",
            "EarlyStopDecision",
            "drought",
            "saturation_settled",
        )
        for token in tokens:
            offenders = [
                str(path.relative_to(src))
                for path in sorted(src.rglob("*.py"))
                if token in path.read_text(encoding="utf-8")
            ]
            self.assertEqual(offenders, [], token)

    async def test_vacuous_verification_is_flagged_not_hidden(self):
        """A driver that accepts an empty kernel must be reported loudly."""
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=True
        )
        await self._initialize()
        self.assertTrue(self.agent.vacuous)
        marker = self.folder / "UNVERIFIED.txt"
        self.assertTrue(marker.exists())
        self.assertIn("UNVERIFIED", marker.read_text(encoding="utf-8"))
        log = (self.folder / "optimization_log.jsonl").read_text(encoding="utf-8")
        self.assertIn("VACUOUS VERIFICATION", log)
        v0 = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertNotIn("verified", v0)

    async def test_vacuous_operator_warns_the_model_and_marks_the_commit(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=True
        )
        await self._initialize()
        self.agent.num_iterations = 1
        generate = AsyncMock(return_value="candidate")
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate", new=generate
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertIn(
            "VERIFICATION WARNING",
            generate.await_args.kwargs["verification_warning"],
        )
        version_row = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(version_row["version"], 1)
        self.assertNotIn("verified", version_row)
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        measured = [
            row
            for row in rows
            if row["step"] == 1 and "event" not in row
        ]
        self.assertEqual(len(measured), 1)
        self.assertIn("committed V1", measured[0]["message"])
        self.assertIn("UNVERIFIED", measured[0]["message"])
        self.assertEqual(measured[0]["e2e_ms"], 0.5)
        self.assertAlmostEqual(measured[0]["speedup"], 2.0)
        self.assertIsNone(measured[0]["failure_kind"])
        for key in ("kernel_ms", "non_kernel_ms", "verified"):
            self.assertNotIn(key, measured[0])

    async def test_sound_verification_leaves_no_marker(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            return_value=False
        )
        await self._initialize()
        self.assertFalse(self.agent.vacuous)
        self.assertFalse((self.folder / "UNVERIFIED.txt").exists())

    async def test_probe_failure_does_not_block_the_run(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            side_effect=RuntimeError("compile service down")
        )
        await self._initialize()
        self.assertFalse(self.agent.vacuous)
        self.assertEqual(self.agent.version_count, 1)
        # Artifact rows do not record verification.
        v0 = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertNotIn("verified", v0)
        self.assertFalse((self.folder / "UNVERIFIED.txt").exists())
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        step0 = [
            row
            for row in rows
            if row["step"] == 0 and "event" not in row
        ]
        self.assertTrue(step0)
        self.assertEqual(step0[-1]["e2e_ms"], 1.0)
        self.assertIsNone(step0[-1]["speedup"])
        self.assertIsNone(step0[-1]["failure_kind"])
        for key in ("kernel_ms", "non_kernel_ms", "verified"):
            self.assertNotIn(key, step0[-1])

    async def test_unknown_verification_does_not_block_commits(self):
        self.agent.evaluator.verification_is_vacuous = AsyncMock(
            side_effect=RuntimeError("probe unavailable")
        )
        await self._initialize()
        self.agent.num_iterations = 1
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        version_row = json.loads(
            (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(version_row["version"], 1)
        self.assertNotIn("verified", version_row)

    async def test_run_commits_improvements(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                side_effect=[
                    validation("candidate1", 0.5),
                    validation("candidate2", 0.4),
                ]
            ),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 3)
        self.assertTrue((self.folder / "V1" / "init.cu").exists())
        self.assertTrue((self.folder / "V2" / "init.cu").exists())

    async def test_missing_cutlass_aborts_on_a_cute_technique(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        patches = self._loop_patches(choose, [])
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patches[3], patches[4], patch.dict(
            os.environ, {"CUTLASS_INCLUDE": ""}
        ), patch.object(
            cute_index, "SYSTEM_INCLUDE", self.folder / "no-cutlass"
        ):
            with self.assertRaises(cute_index.CuteIndexError):
                await self.agent.run()

    def _fake_cutlass_toolchain(self, exit_ok=False):
        include = self.folder / "cutlass-include"
        (include / "cute").mkdir(parents=True, exist_ok=True)
        bin_dir = self.folder / "fake-bin"
        bin_dir.mkdir(exist_ok=True)
        script = bin_dir / "nvcc"
        if exit_ok:
            script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        else:
            script.write_text(
                "#!/bin/sh\n"
                "echo '/abs/probe.cu(1): error: host/device mismatch' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
        script.chmod(0o755)
        return include, bin_dir

    async def test_failed_cute_probe_disables_the_card(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain()
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="- card")
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(cute_api, "card_for", card_for):
            await self.agent.run()
        card_for.assert_not_called()
        card = generate.await_args.kwargs["cute_card"]
        self.assertTrue(
            card.startswith("CuTe mainloop probe failed on sm_86")
        )
        self.assertIn("CuTe cards are disabled for this run", card)
        self.assertIn(
            "the installed CUTLASS may not support sm_86", card
        )
        self.assertIn("see probe.cu:1", card)
        self.assertNotIn("upgrade to CUTLASS", card)
        self.assertNotIn("3.5.x", card)
        self.assertNotIn("make_fragment_A/B", card)
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence="- evidence",
            technique_name="wgmma_async",
            generation_excerpt="Use wgmma.",
            code="__global__ void k(){}\n",
            driver_code="void launch_gpu_implementation(float*, int);\n",
            gpu_info="sm_86",
            cute_card=card,
        )
        section = next(
            section
            for section in prompt.sections
            if section.name == "CUTE API CARD"
        )
        self.assertIn("CuTe cards are disabled for this run", section.text)

    async def test_failed_probe_note_stays_out_of_non_cute_prompts(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain()
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="- card")
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(cute_api, "card_for", card_for):
            await self.agent.run()
        card_for.assert_not_called()
        card = generate.await_args.kwargs["cute_card"]
        self.assertEqual(card, "")
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence="- evidence",
            technique_name="algorithmic_changes",
            generation_excerpt="Use the technique.",
            code="__global__ void k(){}\n",
            driver_code="void launch_gpu_implementation(float*, int);\n",
            gpu_info="sm_86",
            cute_card=card,
        )
        self.assertNotIn(
            "CUTE API CARD",
            [section.name for section in prompt.sections],
        )

    async def test_successful_cute_probe_keeps_the_card(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="Target SM: sm_86 card")
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(cute_api, "card_for", card_for):
            await self.agent.run()
        card_for.assert_called_once()
        self.assertEqual(
            generate.await_args.kwargs["cute_card"],
            "Target SM: sm_86 card\n"
            "verified on this host: gemm accepts smem operands",
        )

    async def test_cute_scope_injects_the_installed_example(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        reference = Mock(
            return_value=(
                "__global__ void k() {}",
                "examples/x.cu:1-3",
            )
        )
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(
            cute_api, "card_for", Mock(return_value="card")
        ), patch.object(
            cute_api,
            "compatible_arches",
            return_value=frozenset({"generic", "sm80"}),
        ), patch.object(
            cute_api,
            "atom_entries",
            return_value=[{"name": "SM80_ATOM"}],
        ), patch.object(cute_examples, "reference_for", reference):
            await self.agent.run()
        self.assertEqual(
            generate.await_args.kwargs["cute_example"],
            "__global__ void k() {}",
        )
        self.assertEqual(
            generate.await_args.kwargs["cute_example_provenance"],
            "examples/x.cu:1-3",
        )

    async def test_non_cute_scope_skips_the_reference_usage(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        reference = Mock(return_value=("example", "x.cu:1-2"))
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(cute_examples, "reference_for", reference):
            await self.agent.run()
        reference.assert_not_called()
        self.assertEqual(
            generate.await_args.kwargs["cute_example"], ""
        )

    async def test_gemm_fragment_replaces_card_and_example(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="card")
        reference = Mock(return_value=("example", "x.cu:1-2"))
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(
            cute_api, "card_for", card_for
        ), patch.object(
            cute_examples, "reference_for", reference
        ), patch.object(
            cute_fragment,
            "usable",
            return_value={
                "ka_gemm_stage1": "ok",
                "ka_gemm_pipeline": "boom",
            },
        ), patch.object(
            cute_fragment, "fragment_api", return_value="KA API"
        ):
            await self.agent.run()
        card_for.assert_not_called()
        reference.assert_not_called()
        kwargs = generate.await_args.kwargs
        self.assertIn("KA API", kwargs["fragment_api"])
        self.assertIn(
            "Available on this host: ka_gemm_stage1",
            kwargs["fragment_api"],
        )
        self.assertEqual(kwargs["cute_card"], "")
        self.assertEqual(kwargs["cute_example"], "")
        self.assertTrue(
            any(
                "ka fragment unavailable: ka_gemm_pipeline" in message
                for _, message in self.agent.agent_logger.messages
            )
        )

    async def test_unavailable_fragments_keep_the_card_and_log(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="Target SM: sm_86 card")
        reference = Mock(return_value=("example", "x.cu:1-2"))
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(
            cute_api, "card_for", card_for
        ), patch.object(
            cute_api,
            "compatible_arches",
            return_value=frozenset({"generic", "sm80"}),
        ), patch.object(
            cute_api,
            "atom_entries",
            return_value=[{"name": "SM80_ATOM"}],
        ), patch.object(
            cute_examples, "reference_for", reference
        ), patch.object(
            cute_fragment,
            "usable",
            return_value={
                "ka_gemm_stage1": "err1",
                "ka_gemm_pipeline": "err2",
            },
        ):
            await self.agent.run()
        card_for.assert_called_once()
        reference.assert_called_once()
        kwargs = generate.await_args.kwargs
        self.assertEqual(kwargs["fragment_api"], "")
        self.assertTrue(
            kwargs["cute_card"].startswith("Target SM: sm_86 card")
        )
        messages = [
            message for _, message in self.agent.agent_logger.messages
        ]
        self.assertTrue(
            any("ka fragment unavailable: ka_gemm_stage1" in m for m in messages)
        )
        self.assertTrue(
            any("ka fragment unavailable: ka_gemm_pipeline" in m for m in messages)
        )

    async def test_non_gemm_cute_technique_does_not_probe_fragments(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "shared_memory_tiled_swizzle", "single", "", "g"
            )
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        reference = Mock(return_value=("example", "x.cu:1-2"))
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=80
        ), patch.object(
            cute_examples, "reference_for", reference
        ), patch.object(cute_fragment, "usable") as usable:
            await self.agent.run()
        usable.assert_not_called()
        self.assertEqual(
            generate.await_args.kwargs["fragment_api"], ""
        )

    async def test_unverified_probe_keeps_the_card_with_a_notice(self):
        await self._initialize()
        self.agent.num_iterations = 1
        include, bin_dir = self._fake_cutlass_toolchain(exit_ok=True)
        choose = AsyncMock(
            return_value=TechniqueChoice("wgmma_async", "single", "", "g")
        )
        generate = AsyncMock(return_value="candidate")
        patches = self._loop_patches(
            choose, [validation("candidate", 0.5)]
        )
        card_for = Mock(return_value="Target SM: sm_86 card")
        notice = (
            "no mainloop probe template for the sm130 family on this "
            "machine; the card was not compile-checked"
        )
        cute_index._discover.cache_clear()
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4], patch.dict(
            os.environ,
            {
                "CUTLASS_INCLUDE": str(include),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            },
        ), patch.object(
            cute_probe, "CACHE_DIR", self.folder / "probe-cache"
        ), patch.object(
            cute_probe, "_family", return_value=130
        ), patch.object(cute_api, "card_for", card_for):
            await self.agent.run()
        card_for.assert_called_once()
        card = generate.await_args.kwargs["cute_card"]
        self.assertTrue(card.startswith(notice))
        self.assertTrue(card.endswith("Target SM: sm_86 card"))

    async def test_cute_guard_feeds_one_repair_with_the_reason(self):
        from tests.test_selection import FakeChat, FakeEvaluator

        await self._initialize()
        self.agent.num_iterations = 1
        evaluator = FakeEvaluator(fail_times=0, e2e=0.5)
        fake_compile = evaluator.compile_and_validate

        async def compile_and_validate(path):
            await fake_compile(path)
            return str(self.folder / "bin")

        evaluator.compile_and_validate = compile_and_validate
        self.agent.evaluator = evaluator
        self.agent.chat = FakeChat(["```cuda\nfixed;\n```"])
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="cute::gemm(a, b, c);\n"),
        ), patch("src.agents.selection.lint_cu", new=AsyncMock()):
            await self.agent.run()
        self.assertEqual(
            self.agent.chat.calls,
            ["repair_diagnose", "repair"],
        )
        self.assertIn(
            "CuTe call without a TiledMMA/Tensor skeleton",
            self.agent.chat.prompts[-1],
        )
        errors = [
            json.loads(line)
            for line in (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual([error["stage"] for error in errors], ["cute_guard"])
        self.assertEqual(errors[0]["reason"], "cute_guard")
        self.assertEqual(self.agent.version_count, 2)

    async def test_commit_row_has_no_own_profile_yet(self):
        await self._initialize()
        self.agent.num_iterations = 1
        patches = self._loop_patches(
            AsyncMock(return_value=choice()), [validation("candidate", 0.5)]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(rows), 2)
        # V0 is the code this step started from: it gained its own profile.
        self.assertEqual(rows[0]["kernel_ms"], 0.9)
        self.assertEqual(rows[0]["non_kernel_ms"], 0.1)
        self.assertEqual(rows[0]["profiled_step"], 1)
        v1 = rows[1]
        self.assertEqual(v1["version"], 1)
        self.assertEqual(v1["e2e_ms"], 0.5)
        self.assertIsNone(v1["kernel_ms"])
        self.assertIsNone(v1["non_kernel_ms"])
        self.assertIsNone(v1["profiled_step"])
        self.assertNotIn("base_kernel_ms", v1)
        self.assertNotIn("base_non_kernel_ms", v1)

    async def test_next_step_backfills_the_committed_version(self):
        await self._initialize()
        self.agent.num_iterations = 2
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose, [validation("c1", 0.5), validation("c2", 0.99)]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        path = self.folder / "versions.jsonl"
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(rows[0]["profiled_step"], 1)
        self.assertEqual(rows[1]["version"], 1)
        self.assertEqual(rows[1]["kernel_ms"], 0.9)
        self.assertEqual(rows[1]["non_kernel_ms"], 0.1)
        self.assertEqual(rows[1]["profiled_step"], 2)
        # Repeating the same backfill is byte-identical.
        before = path.read_bytes()
        artifacts.update_version_profile(self.folder, 1, 0.9, 0.1, 2)
        self.assertEqual(path.read_bytes(), before)

    async def test_same_code_is_profiled_once_across_steps(self):
        await self._initialize()
        self.agent.num_iterations = 2
        measure = AsyncMock(return_value=measurement())
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose,
            [validation("c1", 0.99), validation("c2", 0.99)],
            measure=measure,
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        # measure_and_route is the profiling entry point; the code-sha cache
        # must keep two steps on the same code down to one profile.
        self.assertEqual(measure.await_count, 1)
        rows = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(rows[0]["profiled_step"], 1)

    async def test_step_log_records_candidate_e2e_and_null_failure_kind(self):
        await self._initialize()
        self.agent.num_iterations = 3
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose,
            [
                validation("c1", 0.5),
                validation("c2", 0.99),
                CompileError("error: bad thing"),
            ],
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] > 0
        ]
        committed = next(row for row in rows if row["outcome"] == "committed")
        no_commit = next(row for row in rows if row["outcome"] == "no_commit")
        failed = next(row for row in rows if row["outcome"] == "failed")
        self.assertEqual(committed["e2e_ms"], 0.5)
        self.assertAlmostEqual(committed["speedup"], 2.0)
        self.assertIsNone(committed["failure_kind"])
        self.assertEqual(no_commit["e2e_ms"], 0.99)
        self.assertAlmostEqual(no_commit["speedup"], 0.5 / 0.99)
        self.assertIsNone(no_commit["failure_kind"])
        self.assertIsNone(failed["e2e_ms"])
        self.assertIsNone(failed["speedup"])
        self.assertTrue(failed["failure_kind"])

    async def test_launcher_no_bottleneck_reprofiles_kernel(self):
        await self._initialize()
        self.agent.num_iterations = 1
        sentinel = Diagnosis(
            bottleneck=NO_LAUNCHER_BOTTLENECK,
            route=Route.LAUNCHER,
            reason="no launcher bottleneck",
            operator_type=None,
            evidence="- evidence",
            ncu_summary="",
        )
        measure = AsyncMock(
            side_effect=[measurement(Route.LAUNCHER), measurement()]
        )
        diagnose_mock = AsyncMock(side_effect=[sentinel, diagnosis()])
        with patch(
            "src.agents.selection.measure_and_route", new=measure
        ), patch(
            "src.agents.selection.diagnose", new=diagnose_mock
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertEqual(measure.await_count, 2)
        self.assertTrue(measure.await_args_list[1].kwargs["force_kernel"])
        self.assertEqual(diagnose_mock.await_count, 2)
        self.assertEqual(self.agent.version_count, 2)

    async def test_run_no_commit_below_threshold(self):
        await self._initialize()
        self.agent.num_iterations = 1
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.99)),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        self.assertFalse((self.folder / "V1").exists())

    async def test_generation_failure_is_not_logged_as_exhausted_repairs(self):
        """A missing code block is not ten failed repairs.

        A generation failure or a loop that stops on repeated errors must not
        be reported as ten exhausted repair attempts.
        """
        await self._initialize()
        self.agent.num_iterations = 1
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        generate = AsyncMock(side_effect=FeedbackError("no ```cuda block"))
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await self.agent.run()
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertEqual(row["step"], 1)
        self.assertIn("generation failed before any candidate was validated", row["message"])
        self.assertNotIn("exhausted", row["message"])
        self.assertNotIn("repair attempts", row["message"])
        self.assertEqual(self.agent.lessons[-1].count("generation failed"), 1)
        self.assertNotIn("never passed validation", self.agent.lessons[-1])
        # C5: a failed generation is not a technique attempt and must not
        # mark the strategy as tried on this code version.
        self.assertEqual(self.agent.technique_attempts, {})
        self.assertEqual(self.agent.tried_on_version, set())

    async def test_network_error_retries_without_consuming_the_step(self):
        await self._initialize()
        self.agent.num_iterations = 1
        network = NetworkError(
            "lint service unreachable", reason="connection"
        )
        network.kb_stop = "network-error"
        network.kb_attempts = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(side_effect=network),
        ):
            with self.assertRaises(ServiceUnavailableAbort):
                await self.agent.run()

        # Ten failures on the same step abort without advancing the step or
        # billing the technique.
        self.assertEqual(
            self.agent._outage_count,
            config.INFRA_MAX_CONSECUTIVE_FAILURES,
        )
        self.assertEqual(self.agent.step_count, 1)
        self.assertEqual(self.agent.technique_fails, {})
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertEqual(self.agent.lessons, [])
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("service failed before judging", row["message"])
        self.assertNotIn("LINT", row["message"])

    async def test_diagnosis_fallback_is_marked_on_the_step_row(self):
        await self._initialize()
        self.agent.num_iterations = 1
        fallback = diagnosis()
        fallback.fallback = "no LLM answer"
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=fallback),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.99)),
        ):
            await self.agent.run()
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("fallback: no LLM answer", row["message"])

    async def test_empty_generation_continues_without_a_technique_failure(self):
        await self._initialize()
        self.agent.num_iterations = 2
        empty = NoResponseError("empty answer")
        empty.kb_stop = "empty-response"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        generate = AsyncMock(side_effect=[empty, "candidate"])
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.technique_fails, {})
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "generate_llm")
        self.assertEqual(self.agent.version_count, 2)

    async def test_request_timeout_fault_ends_the_step_but_continues(self):
        await self._initialize()
        self.agent.num_iterations = 2
        timeout = NoResponseError("request timeout")
        timeout.kb_stop = "request-timeout"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        generate = AsyncMock(side_effect=[timeout, "candidate"])
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.technique_fails, {})
        first_step = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ][-1]
        self.assertIn("LLM request timed out", first_step["message"])
        self.assertEqual(self.agent.version_count, 2)

    async def test_direction_request_timeout_does_not_trip_the_limit(self):
        await self._initialize()
        self.agent.num_iterations = 2
        timeout = NoResponseError("request timeout")
        timeout.kb_stop = "request-timeout"
        patches = self._loop_patches(
            AsyncMock(return_value=choice()),
            [validation("candidate", 0.5)],
        )
        diagnose = AsyncMock(side_effect=[timeout, diagnosis()])
        with patches[0], patch(
            "src.agents.selection.diagnose", new=diagnose
        ), patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.direction_failures, 0)
        self.assertEqual(self.agent.version_count, 2)

    async def test_direction_llm_fault_is_not_a_compile_error(self):
        await self._initialize()
        self.agent.num_iterations = 1
        empty = NoResponseError("empty answer")
        empty.kb_stop = "empty-response"
        patches = self._loop_patches(AsyncMock(return_value=choice()), [])
        diagnose = AsyncMock(side_effect=[empty])
        with patches[0], patch(
            "src.agents.selection.diagnose", new=diagnose
        ), patches[2], patches[3], patches[4]:
            await self.agent.run()
        event = json.loads(
            (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(event["stage"], "direction_llm")
        self.assertNotIn("COMPILATION", event["error_type"])
        self.assertIn("DIRECTION", event["error_type"])
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ]
        self.assertIn("no direction chosen", rows[-1]["message"])
        self.assertNotIn("repair", rows[-1]["message"])

    async def test_failed_step_logs_the_real_stop_reason_and_repair_count(self):
        """Through the real repair loop: three identical errors, two repairs."""
        from tests.test_selection import FakeChat, FakeEvaluator

        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = FakeEvaluator(fail_times=99, same_error=True)
        self.agent.chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ):
            await self.agent.run()
        rows = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] == 1
        ]
        final = rows[-1]
        self.assertEqual(self.agent.evaluator.calls, 3)
        self.assertEqual(
            self.agent.chat.calls.count("repair"), 2
        )
        self.assertEqual(
            self.agent.chat.calls.count("repair_diagnose"), 2
        )
        self.assertIn("after 3 attempts", final["message"])
        self.assertIn("same error", final["message"])
        self.assertNotIn("exhausted", final["message"])
        # retry counts repairs and never exceeds the budget
        self.assertEqual((final["retry"], final["retry_max"]), (2, 10))
        self.assertEqual([r["retry"] for r in rows[:-1]], [0, 1, 2])

    async def test_repair_failure_continues_to_next_step(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=choice()),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(
                side_effect=[RuntimeError("repair exhausted"), validation("c", 0.5)]
            ),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 2)
        self.assertTrue((self.folder / "V1" / "init.cu").exists())

    def _loop_patches(self, choose, validations, measure=None):
        return (
            patch(
                "src.agents.selection.measure_and_route",
                new=measure or AsyncMock(return_value=measurement()),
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

    async def test_tried_entries_are_reported_not_filtered(self):
        """Usage on the current version is prompt information, not a filter."""
        await self._initialize()
        self.agent.num_iterations = 3
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        validations = [
            validation("c1", 0.99),  # no commit
            validation("c2", 0.50),  # commit -> new version
            validation("c3", 0.499),  # no commit (1.002x < 1.05x)
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        for call in choose.await_args_list:
            self.assertNotIn("exclude", call.kwargs)
        tried = [
            set(call.kwargs["tried_on_version"])
            for call in choose.await_args_list
        ]
        self.assertEqual(tried[0], set())
        self.assertEqual(tried[1], {"algorithmic_changes"})
        # the commit at step 2 started a new version: the slate is clean
        self.assertEqual(tried[2], set())
        self.assertEqual(self.agent.version_count, 2)
        self.assertEqual(self.agent.tried_on_version, {"fused_operations"})
        entries = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if json.loads(line)["step"] > 0
        ]
        self.assertTrue(entries)
        for entry in entries:
            self.assertEqual(entry["retry"], 0)
            self.assertEqual(entry["retry_max"], 10)
            self.assertNotIn("retry", entry["message"].lower())
            self.assertIn("vs seed", entry["message"])
        versions = [
            json.loads(line)
            for line in (self.folder / "versions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertIn("vs seed", versions[-1]["message"])

    async def _lessons_after(self, e2e_values):
        """Run one non-committing step per value; return the diagnosis history."""
        await self._initialize()
        self.agent.num_iterations = len(e2e_values)
        names = [t.name for t in self.kb.techniques_for("high_level_inefficiency")]
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(n, "single", "", "g")
                for n in names[: len(e2e_values)]
            ]
        )
        validations = [validation(f"c{i}", v) for i, v in enumerate(e2e_values)]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        return self.agent._diagnosis_history()

    async def test_faster_but_below_gate_is_not_labelled_a_failure(self):
        """A correct, faster candidate under the gate is progress, not a dead end.

        An uncommitted candidate under the gate must not be listed as a failed
        direction: a real 2-5% gain is progress, not a dead end.
        """
        # incumbent e2e is 1.0: 0.97 -> 1.03x faster, below the 1.05x gate
        history = await self._lessons_after([0.97])
        self.assertEqual(self.agent.version_count, 1)
        self.assertNotIn("Failed candidates", history)
        self.assertNotIn("do not repeat", history)
        self.assertIn("1.03x", history)
        self.assertIn("faster", history)
        self.assertIn("1.05x", history)
        # one timing near 1.0x is not proof: the text must not claim more
        self.assertIn("timing noise", history)
        self.assertIn("not ruled out", history)
        self.assertNotIn("direction helps", history)

    async def test_slower_candidate_is_reported_as_slower(self):
        history = await self._lessons_after([1.25])  # 0.80x
        self.assertIn("0.80x", history)
        self.assertIn("slower", history)
        self.assertNotIn("faster but", history)

    async def test_lesson_gate_follows_the_configured_threshold(self):
        with patch("src.agents.agent.COMMIT_SPEEDUP_THRESHOLD", 1.10), patch(
            "src.agents.agent.config.COMMIT_SPEEDUP_THRESHOLD", 1.10
        ):
            history = await self._lessons_after([0.93])  # 1.075x, under 1.10
        self.assertEqual(self.agent.version_count, 1)
        self.assertIn("1.1x", history)
        self.assertNotIn("1.05x", history)

    async def test_validation_failure_lesson_is_kept_distinct(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")
        )
        patches = self._loop_patches(
            choose, [RuntimeError("FAIL N=2048 offset=0 maxdiff=3.1")]
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        history = self.agent._diagnosis_history()
        self.assertIn("no valid candidate was produced", history)
        self.assertNotIn("faster", history)

    async def test_no_commit_row_shows_the_speedup_against_the_gate(self):
        """1.049x and 1.051x both round to 1.05x; the row must not be ambiguous."""
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")
        )
        # incumbent 1.0 -> 1/0.9535 = 1.0488x: under the gate, prints "1.05x" at 2 dp
        patches = self._loop_patches(choose, [validation("c", 0.9535)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("no commit", row["message"])
        self.assertIn("speedup 1.049x", row["message"])
        self.assertIn("< 1.05x gate", row["message"])

    async def _one_real_repair_step(self, evaluator, chat):
        """One step through the real repair loop; returns the agent's fail map."""
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = evaluator
        self.agent.chat = chat
        patches = self._loop_patches(
            AsyncMock(return_value=TechniqueChoice("algorithmic_changes", "single", "", "g")),
            [],
        )
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ):
            await self.agent.run()
        return dict(self.agent.technique_fails)

    async def test_repair_interrupted_by_the_llm_is_not_a_technique_failure(self):
        """An LLM fault during repair says nothing about the technique.

        Two gateway hiccups must not be recorded as technique failures for a
        candidate that was validated once and never properly repaired.
        """
        from tests.test_selection import FakeChat, FakeEvaluator

        # Neither the repair reply nor its one format retry has a code block.
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99),
            FakeChat(["sorry, no code", "still no code"]),
        )
        self.assertEqual(fails, {})

    async def test_failed_repair_request_is_not_a_technique_failure(self):
        from tests.test_selection import FakeEvaluator

        chat = AsyncMock()
        chat.complete.side_effect = RuntimeError("Exceeded max retries")
        fails = await self._one_real_repair_step(FakeEvaluator(fail_times=99), chat)
        self.assertEqual(fails, {})

    async def test_genuine_repair_failures_still_count(self):
        """Budget used up and a repeated error are real technique failures."""
        from tests.test_selection import FakeChat, FakeEvaluator

        fence = ["```cuda\nfixed;\n```"] * 10
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99, same_error=True), FakeChat(list(fence))
        )
        self.assertEqual(fails, {"algorithmic_changes": 1})

    async def test_exhausted_budget_counts_as_a_technique_failure(self):
        from tests.test_selection import FakeChat, FakeEvaluator

        fence = ["```cuda\nfixed;\n```"] * 10
        fails = await self._one_real_repair_step(
            FakeEvaluator(fail_times=99, same_error=False), FakeChat(list(fence))
        )
        self.assertEqual(fails, {"algorithmic_changes": 1})

    async def test_valid_candidate_clears_failure_streak_without_commit(self):
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.technique_fails["algorithmic_changes"] = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.99)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertNotIn("algorithmic_changes", self.agent.technique_fails)

    async def test_commit_clears_per_version_state_but_keeps_failure_streaks(self):
        """A commit starts a new code version, not a new operator.

        Experiments (tried_on_version) and lessons belong to the previous code
        version and are dropped. A technique's validation-failure streak belongs to the
        operator: another technique committing says nothing about whether this
        one can produce a valid kernel here.
        """
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.technique_fails["stream_compaction"] = 1
        self.agent.tried_on_version.add("stream_compaction")
        self.agent.lessons.append("stale lesson")
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.50)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 2)
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertEqual(self.agent.lessons, [])
        self.assertEqual(self.agent.technique_fails, {"stream_compaction": 1})

    async def test_run_never_stops_before_num_iterations(self):
        """One bottleneck with one strategy: tried entries stay selectable."""
        await self._initialize()
        self.agent.num_iterations = 3
        technique = "algorithmic_changes"
        self.agent.technique_commits[technique] = 2
        self.agent.technique_attempts[technique] = 2
        choose = AsyncMock(
            return_value=TechniqueChoice(technique, "single", "", "g")
        )
        validations = [
            validation(f"c{i}", 0.99) for i in range(3)
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.step_count, 3)
        self.assertEqual(choose.await_count, 3)
        self.assertEqual(self.agent.version_count, 1)

    async def test_attempt_history_records_every_outcome(self):
        await self._initialize()
        self.agent.num_iterations = 4
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        validations = [
            validation("c1", 0.50),   # commit: 2.000x
            validation("c2", 0.45),   # commit: 1.111x; best stays 2.000x
            validation("c3", 0.48),   # no commit: 0.938x
            CompileError("error: bad thing"),
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()

        record = self.agent.attempts["algorithmic_changes"]
        self.assertEqual(record["attempts"], 4)
        self.assertEqual(record["commits"], 2)
        self.assertAlmostEqual(record["best_speedup"], 2.0)
        self.assertEqual(record["best_step"], 1)
        self.assertEqual(record["best_version"], 1)
        self.assertIsNone(record["last_speedup"])
        self.assertEqual(record["last_kind"], "compile")
        self.assertEqual(record["last_step"], 4)

    def test_uncommitted_attempts_still_record_the_best_speedup(self):
        for _ in range(124):
            self.agent._record_attempt(
                "wgmma_async", kind="no_commit", speedup=0.950
            )
        self.agent._record_attempt(
            "wgmma_async", kind="no_commit", speedup=1.005
        )
        self.agent._record_attempt(
            "wgmma_async", kind="no_commit", speedup=0.950
        )
        record = self.agent.attempts["wgmma_async"]
        self.assertEqual(record["attempts"], 126)
        self.assertEqual(record["commits"], 0)
        self.assertAlmostEqual(record["best_speedup"], 1.005)
        self.assertIsNone(record["best_version"])
        self.assertIn(
            "best 1.005x",
            render_history_line(self.agent.attempts, "wgmma_async"),
        )

    def test_attempt_context_hints_when_best_differs_from_last(self):
        self.agent.attempts["wgmma_async"] = {
            "attempts": 2,
            "commits": 0,
            "best_speedup": 1.20,
            "best_step": 2,
            "best_version": None,
            "last_speedup": 1.00,
            "last_step": 7,
            "last_kind": "no_commit",
        }
        context = self.agent._attempt_context("wgmma_async")
        self.assertIn("best so far: 1.200x at step 2", context)
        self.assertIn("differs from the last one by 17%", context)
        self.assertIn("prefer building on the best direction", context)

    def _seed_attempt(self, name="algorithmic_changes", code="candidate"):
        base = self.folder / "V0" / "init.cu"
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_text("line1\nline2\nline3\n", encoding="utf-8")
        rel = artifacts.save_attempt_code(self.folder, 1, name, code)
        self.agent.attempts[name] = {
            "attempts": 1,
            "commits": 0,
            "best_speedup": 1.01,
            "best_step": 1,
            "best_version": None,
            "last_speedup": 1.01,
            "last_step": 1,
            "last_kind": "no_commit",
            "last_code_path": rel,
            "last_base_path": "V0/init.cu",
            "last_code_step": 1,
            "last_code_speedup": 1.01,
            "last_code_kind": "no_commit",
        }
        return rel

    def test_attempt_diff_reports_the_last_change(self):
        code = "line1\nCHANGED\nline3\n"
        self._seed_attempt(code=code)
        diff = self.agent._attempt_diff("algorithmic_changes")
        self.assertIn("last attempt: step 1, 1.010x, no_commit", diff)
        self.assertIn("-line2", diff)
        self.assertIn("+CHANGED", diff)
        self.assertNotIn("--- ", diff)
        self.assertNotIn("+++ ", diff)

    def test_attempt_diff_is_empty_without_a_baseline(self):
        self.assertEqual(self.agent._attempt_diff("missing"), "")

    def test_attempt_diff_truncates_a_long_change(self):
        code = "\n".join(f"new{i}" for i in range(100))
        self._seed_attempt(code=code)
        base = self.folder / "V0" / "init.cu"
        base.write_text(
            "\n".join(f"old{i}" for i in range(100)), encoding="utf-8"
        )
        diff = self.agent._attempt_diff("algorithmic_changes")
        self.assertIn("more changed lines", diff)
        self.assertLessEqual(len(diff.splitlines()), 62)

    async def test_no_commit_saves_the_attempt_snapshot(self):
        await self._initialize()
        self.agent.num_iterations = 1
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("snapshot", 0.99)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        record = self.agent.attempts["algorithmic_changes"]
        self.assertEqual(record["last_kind"], "no_commit")
        self.assertEqual(
            (self.folder / record["last_code_path"]).read_text(
                encoding="utf-8"
            ),
            "snapshot",
        )
        self.assertEqual(record["last_base_path"], "V0/init.cu")
        self.assertEqual(record["last_code_step"], 1)

    async def test_identical_regeneration_is_flagged(self):
        await self._initialize()
        self.agent.num_iterations = 1
        self._seed_attempt(code="candidate")
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [validation("c", 0.99)])
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        row = [
            json.loads(line)
            for line in (self.folder / "optimization_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ][-1]
        self.assertIn("identical regeneration", row["message"])
        warnings = [
            message
            for level, message in self.agent.agent_logger.messages
            if level == "warning"
        ]
        self.assertTrue(
            any("byte-identical" in message for message in warnings)
        )

    def test_failure_notes_include_correct_but_slow_attempts(self):
        self.agent.lessons = [
            "step 1 a: correct, measured 1.04x faster, below the gate",
            "step 2 b: correct, measured 1.03x faster, below the gate",
            "step 3 c: correct, measured 1.02x faster, below the gate",
            "step 4 d: correct but slower (0.90x), not committed",
            "step 5 e: COMPILATION ERROR: broken",
        ]
        notes = self.agent._failure_notes(limit=10)
        self.assertIn("1.04x", notes)
        self.assertIn("1.03x", notes)
        self.assertIn("1.02x", notes)
        self.assertNotIn("0.90x", notes)
        self.assertIn("COMPILATION ERROR", notes)

    def test_failure_notes_parse_measured_speedup_not_name_digits(self):
        self.agent.lessons = [
            "step 1 ampere_3xtf32_gemm: correct, measured 0.61x faster, "
            "below the gate",
            "step 2 adaptive_block_sizing: correct, measured 0.81x faster, "
            "below the gate",
        ]
        notes = self.agent._failure_notes(limit=10)
        self.assertLess(
            notes.index("adaptive_block_sizing"),
            notes.index("ampere_3xtf32_gemm"),
        )

    async def test_failure_notes_filter_and_limit_lessons(self):
        await self._initialize()
        self.agent.lessons = [
            "step 1: COMPILATION ERROR: first",
            "step 2: numerics mismatch on the second",
            "step 3: just a slow candidate",
            "step 4: TIMEOUT after 3 s",
        ]
        # limit=3 keeps only the last three lessons, then filters by keyword.
        self.assertEqual(
            self.agent._failure_notes(limit=3),
            "- step 2: numerics mismatch on the second\n"
            "- step 4: TIMEOUT after 3 s",
        )
        all_notes = self.agent._failure_notes(limit=10)
        self.assertIn("- step 1: COMPILATION ERROR: first", all_notes)
        self.assertIn("- step 2: numerics mismatch on the second", all_notes)
        self.assertIn("- step 4: TIMEOUT after 3 s", all_notes)
        self.assertNotIn("just a slow candidate", all_notes)

    async def test_compile_failure_does_not_write_tried_on_version(self):
        from tests.test_selection import FakeChat, FakeEvaluator

        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.evaluator = FakeEvaluator(fail_times=99, same_error=True)
        self.agent.chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        choose = AsyncMock(
            return_value=TechniqueChoice(
                "algorithmic_changes", "single", "", "g"
            )
        )
        patches = self._loop_patches(choose, [])
        with patches[0], patches[1], patches[2], patches[3], patch(
            "src.agents.selection.lint_cu", new=AsyncMock()
        ):
            await self.agent.run()
        self.assertEqual(self.agent.tried_on_version, set())
        self.assertEqual(self.agent.technique_attempts, {})
        self.assertEqual(
            self.agent.technique_fails, {"algorithmic_changes": 1}
        )

    async def test_valid_candidate_after_a_failure_resets_the_streak(self):
        """One failure then a valid candidate must not count toward the limit."""
        from src.agents import selection

        bad = "algorithmic_changes"
        await self._initialize()
        self.agent.num_iterations = 3
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice(bad, "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice(bad, "single", "", "g"),
            ]
        )
        validations = [
            RuntimeError("FAIL N=2048 offset=0 maxdiff=3.1"),  # bad: fails
            validation("c2", 0.50),                             # commit
            validation("c3", 0.499),                            # bad: valid, slow
        ]
        patches = self._loop_patches(choose, validations)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertNotIn(bad, self.agent.technique_fails)
        techniques, _ = selection.menu_entries(
            self.kb,
            "high_level_inefficiency",
            "sm_86",
        )
        self.assertIn(bad, [t.name for t in techniques])

    async def test_measurement_is_reused_while_code_is_unchanged(self):
        await self._initialize(code="c")
        self.agent.num_iterations = 3
        measure = AsyncMock(return_value=measurement())
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
                TechniqueChoice("fused_operations", "single", "", "g"),
            ]
        )
        # Same code every step: the profile is reused. (A different validated
        # code would become the working code and force a new profile.)
        validations = [validation("c", 0.99) for _ in range(3)]
        patches = self._loop_patches(choose, validations, measure=measure)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        self.assertEqual(measure.await_count, 1)

    async def test_generation_failure_does_not_mark_the_technique_tried(self):
        await self._initialize()
        self.agent.num_iterations = 2
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose, [validation("c2", 0.99)]
        )
        generate = AsyncMock(
            side_effect=[FeedbackError("no ```cuda block"), "candidate"]
        )
        with patches[0], patches[1], patches[2], patch(
            "src.agents.selection.generate", new=generate
        ), patches[4]:
            await self.agent.run()
        tried = [
            set(call.kwargs["tried_on_version"])
            for call in choose.await_args_list
        ]
        self.assertEqual(tried[0], set())
        self.assertNotIn("algorithmic_changes", tried[1])

    async def test_failed_validation_does_not_mark_the_technique_tried(self):
        await self._initialize()
        self.agent.num_iterations = 2
        choose = AsyncMock(
            side_effect=[
                TechniqueChoice("algorithmic_changes", "single", "", "g"),
                TechniqueChoice("stream_compaction", "single", "", "g"),
            ]
        )
        patches = self._loop_patches(
            choose,
            [RuntimeError("repair exhausted"), validation("c2", 0.99)],
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await self.agent.run()
        tried = [
            set(call.kwargs["tried_on_version"])
            for call in choose.await_args_list
        ]
        # A failed implementation stays selectable on the same code version.
        self.assertNotIn("algorithmic_changes", tried[1])
        self.assertEqual(self.agent.tried_on_version, {"stream_compaction"})

    def test_operator_family_uses_the_task_directory_not_harness(self):
        op_dir = self.folder / "021_Sigmoid"
        op_dir.mkdir()
        (op_dir / "driver.cpp").write_text(
            "void launch_gpu_implementation(float*, int);\n"
        )
        (op_dir / "init.cu").write_text("__global__ void k(){}\n")
        (op_dir / "ncu_driver.cpp").write_text(
            "// ncu driver\nvoid launch_gpu_implementation(float*, int);\n"
        )
        run_dir = self.folder / "run"
        agent = KernelAgent(
            agent_name="family",
            base_folder=run_dir,
            logger=DummyLogger(),
            model="m",
            gpu_model="__none__",
            gpu_sm="sm_86",
            test_code_path=op_dir / "driver.cpp",
            init_code_path=op_dir / "init.cu",
            knowledge=self.kb,
            chat=AsyncMock(),
            profiler=AsyncMock(),
            evaluator=AsyncMock(),
        )
        self.assertEqual(agent.operator_dir, "021_Sigmoid")
        self.assertEqual(agent.operator_family, "elementwise")

    async def test_no_technique_stops(self):
        await self._initialize()
        self.agent.num_iterations = 2
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(return_value=measurement()),
        ), patch(
            "src.agents.selection.diagnose",
            new=AsyncMock(return_value=diagnosis()),
        ), patch(
            "src.agents.selection.choose_technique",
            new=AsyncMock(return_value=None),
        ), patch(
            "src.agents.selection.generate",
            new=AsyncMock(return_value="candidate"),
        ), patch(
            "src.agents.selection.repair_until_valid",
            new=AsyncMock(return_value=validation("candidate", 0.5)),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.version_count, 1)
        # An empty menu skips the step and the loop continues.
        self.assertEqual(self.agent.step_count, 2)


if __name__ == "__main__":
    unittest.main()
