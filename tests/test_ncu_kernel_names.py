import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.agent import KernelAgent
from src.agents.errors import NcuError
from src.agents.knowledge import KnowledgeBase
from src.agents.profiling import KernelProfiler
from src.agents.protocol import (
    base_kernel_symbol,
    find_kernel_names,
    find_kernel_names_ncu,
)
from src.agents.resume import load_state
from tests.test_agent_loop import DummyLogger, validation


SYMBOL_TABLE = [
    (
        "void (anonymous namespace)::matmul_transposed_a_kernel<false>"
        "(float*, float*, int)",
        "matmul_transposed_a_kernel",
    ),
    (
        "void (anonymous namespace)::group_norm_coop_kernel(float*, int)",
        "group_norm_coop_kernel",
    ),
    (
        "(anonymous namespace)::instance_norm_cluster_kernel(float*)",
        "instance_norm_cluster_kernel",
    ),
    ("matmul_naive(float*, float*, int)", "matmul_naive"),
    ("_Z13my_own_kernelPKfPf", "my_own_kernel"),
    ("_ZN7cutlass6KernelINS_4gemm" + "A" * 1400, "Kernel"),
    (
        "void cutlass::Kernel<cutlass::gemm::GemmKernel<float>>(Params)",
        "Kernel",
    ),
]

KERNEL_SOURCE = """
#include <cuda_runtime.h>

__global__ __launch_bounds__(256, 1) void k1() {}
__global__ void __launch_bounds__(128, 2) k2() {}
__global__ void k3() {}
"""

# Minimal NCU CSV the duration probe accepts, so a test can reach the parse
# stage while asserting on the command that was actually built.
DURATION_CSV = (
    '"ID","Process ID","Process Name","Host Name",'
    '"Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
    '"0","1","bin","host","k1","gpu__time_duration.sum","usecond","10.0"\n'
)


class SymbolParsingTests(unittest.TestCase):
    def test_base_kernel_symbol_table(self):
        for raw, expected in SYMBOL_TABLE:
            with self.subTest(raw=raw[:60]):
                self.assertEqual(base_kernel_symbol(raw), expected)

    @unittest.skipUnless(shutil.which("nvcc"), "nvcc is required")
    def test_find_kernel_names_ncu_reads_binary_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "kernels.cu"
            source.write_text(KERNEL_SOURCE, encoding="utf-8")
            obj = Path(tmp) / "kernels.o"
            import subprocess

            subprocess.run(
                [
                    shutil.which("nvcc"),
                    "-arch=sm_86",
                    "-c",
                    str(source),
                    "-o",
                    str(obj),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            names = find_kernel_names_ncu(obj)
            self.assertIn("k1", names)
            self.assertIn("k2", names)
            self.assertIn("k3", names)
            self.assertNotIn("__launch_bounds__", names)

    def test_source_regex_misses_launch_bounds_kernels(self):
        # The source regex is only a fallback; it misses both
        # __launch_bounds__ spellings, which is why the binary is the source
        # of truth for the NCU -k list.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "kernels.cu"
            source.write_text(KERNEL_SOURCE, encoding="utf-8")
            names = find_kernel_names(source)
        self.assertNotIn("k1", names)
        self.assertNotIn("k2", names)
        self.assertIn("k3", names)


class NcuFailureTests(unittest.IsolatedAsyncioTestCase):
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
            new=AsyncMock(return_value=validation("k", 1.0)),
        ):
            await self.agent.initialize()

    async def test_lowercase_no_kernels_profiled_is_reported(self):
        profiler = KernelProfiler(DummyLogger())
        stdout = (
            "==WARNING== No kernels were profiled.\n"
            "Available Kernels:\n1. instance_norm_kernel\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bin"
            binary.write_bytes(b"")
            source = Path(tmp) / "step.cu"
            source.write_text(KERNEL_SOURCE, encoding="utf-8")
            with patch(
                "src.agents.profiling.find_kernel_names_ncu",
                return_value=["k1", "k2", "k3"],
            ), patch(
                "src.agents.profiling.run_gpu_executable",
                new=AsyncMock(return_value=(stdout, "")),
            ):
                with self.assertRaises(NcuError) as caught:
                    await profiler.profile_kernel_durations(binary, source)
        self.assertIn("candidate -k names:", str(caught.exception))
        self.assertIn("k1", str(caught.exception))
        self.assertNotIn("Marker string not found", str(caught.exception))

    async def test_binary_names_reach_the_ncu_command(self):
        # find_kernel_names_ncu is synchronous. Awaiting it would raise
        # TypeError, the broad except would swallow it, and every run would
        # silently fall back to the source regex.
        profiler = KernelProfiler(DummyLogger())
        captured = {}

        async def fake_run(binary, timeout, job_name="", prefix_command=""):
            captured["cmd"] = prefix_command
            return (DURATION_CSV, "")

        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bin"
            binary.write_bytes(b"")
            source = Path(tmp) / "step.cu"
            source.write_text(KERNEL_SOURCE, encoding="utf-8")
            with patch(
                "src.agents.profiling.find_kernel_names_ncu",
                return_value=["from_binary_kernel"],
            ), patch(
                "src.agents.profiling.run_gpu_executable", new=fake_run
            ):
                await profiler.profile_kernel_durations(binary, source)

        self.assertIn("from_binary_kernel", captured["cmd"])
        self.assertEqual(
            profiler.last_kernel_names, ["from_binary_kernel"]
        )

    async def test_ncu_error_does_not_consume_direction_failures(self):
        await self._initialize()
        self.agent.num_iterations = 1
        self.agent.direction_failures = 2
        self.agent.ncu_failures = 0
        self.agent.technique_fails = {"algorithmic_changes": 1}
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(side_effect=NcuError("NCU exploded")),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.direction_failures, 0)
        self.assertEqual(self.agent.ncu_failures, 1)
        self.assertEqual(self.agent.ncu_deterministic_failures, 0)
        self.assertEqual(self.agent.step_count, 1)
        self.assertEqual(
            self.agent.technique_fails, {"algorithmic_changes": 1}
        )
        self.assertEqual(load_state(self.folder).ncu_failures, 1)

    async def test_deterministic_ncu_failure_is_counted_separately(self):
        await self._initialize()
        self.agent.num_iterations = 2
        self.agent.ncu_failures = 0
        self.agent.ncu_deterministic_failures = 0
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(
                side_effect=NcuError(
                    "NCU profiled no kernels for step.cu"
                )
            ),
        ):
            await self.agent.run()
        self.assertEqual(self.agent.ncu_failures, 2)
        self.assertEqual(self.agent.ncu_deterministic_failures, 2)
        state = load_state(self.folder)
        self.assertEqual(state.ncu_failures, 2)
        self.assertEqual(state.ncu_deterministic_failures, 2)

    async def test_ncu_failure_limit_stops_the_operator(self):
        await self._initialize()
        self.agent.num_iterations = 25
        with patch(
            "src.agents.selection.measure_and_route",
            new=AsyncMock(side_effect=NcuError("NCU exploded")),
        ):
            with self.assertRaises(RuntimeError) as caught:
                await self.agent.run()
        self.assertIn(
            "instrumentation unavailable, not a direction fault",
            str(caught.exception),
        )
        self.assertEqual(self.agent.ncu_failures, 20)
        self.assertEqual(self.agent.step_count, 20)
        self.assertEqual(self.agent.direction_failures, 0)


if __name__ == "__main__":
    unittest.main()
