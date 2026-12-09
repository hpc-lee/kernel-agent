import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd

from src.agents.errors import ExecutionError, NcuError
from src.agents.profiling import (
    KernelProfiler,
    NcuRunner,
    format_ncu_details_as_csv,
)

DURATION = "gpu__time_duration.sum"


class KernelFilterTests(unittest.TestCase):
    def test_cleans_unnamed_namespace_and_template(self):
        self.assertEqual(
            KernelProfiler._kernel_filter(["<unnamed>::kernel"]),
            "-k kernel",
        )
        self.assertEqual(
            KernelProfiler._kernel_filter(
                ["void <unnamed>::bmm_optimized_kernel<"]
            ),
            "-k bmm_optimized_kernel",
        )

    def test_multiple_names_use_regex(self):
        arg = KernelProfiler._kernel_filter(["k1", "k2"])
        self.assertIn("regex:k1|k2", arg)

    def test_commands_include_target_processes_and_sol_section(self):
        profiler = KernelProfiler(_DummyLogger())
        probe = profiler._probe_command(["<unnamed>::k"])
        self.assertIn("--target-processes all", probe)
        self.assertIn("-k k", probe)
        detail = profiler._detail_command(["<unnamed>::k"])
        self.assertIn("--target-processes all", detail)
        self.assertIn("--section=SpeedOfLight", detail)
        self.assertIn("-k k", detail)


class DurationTests(unittest.TestCase):
    def test_duration_units(self):
        usec = pd.DataFrame(
            {
                "Metric Name": [DURATION],
                "Metric Unit": ["usecond"],
                "Metric Value": ["10.0"],
            }
        )
        self.assertAlmostEqual(KernelProfiler._duration_ms(usec), 0.01)
        nsec = pd.DataFrame(
            {
                "Metric Name": [DURATION],
                "Metric Unit": ["nsecond"],
                "Metric Value": ["10.0"],
            }
        )
        self.assertAlmostEqual(KernelProfiler._duration_ms(nsec), 0.00001)

    def test_coverage_note(self):
        note = KernelProfiler._coverage_note("a", {"a": 0.02, "b": 0.005})
        self.assertIn("80.0%", note)
        self.assertIn("b", note)


class NcuCsvTests(unittest.TestCase):
    def test_format_ncu_details_as_csv(self):
        output = (
            "==PROF== Connected to process 1\n"
            '"ID","Process ID","Process Name","Host Name","Kernel Name",'
            '"Metric Name","Metric Unit","Metric Value"\n'
            '"0","1","app","host","k()","gpu__time_duration.sum",'
            '"usecond","10"\n'
        )
        df = format_ncu_details_as_csv(output)
        self.assertIn("Kernel Name", df.columns)
        self.assertEqual(len(df), 1)


class FakeNcu:
    async def probe(self, binary_path, source):
        return {}

    async def detail(self, binary_path, source, kernel_names=None, durations=None):
        return "", []


class NcuProtocolTests(unittest.TestCase):
    def test_fake_matches_protocol(self):
        self.assertIsInstance(FakeNcu(), NcuRunner)


class _DummyLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


class NcuFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_probe_no_kernels_raises_with_stderr(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".cu", delete=False
        ) as handle:
            handle.write("__global__ void k() {}\n")
            path = Path(handle.name)
        self.addCleanup(path.unlink, missing_ok=True)
        profiler = KernelProfiler(_DummyLogger())
        fake = AsyncMock(
            return_value=(
                "==WARNING== No kernels were profiled.",
                "stderr details",
            )
        )
        with patch("src.agents.profiling.run_gpu_executable", new=fake):
            with self.assertRaises(NcuError) as ctx:
                await profiler.profile_kernel_durations(Path("/tmp/bin"), path)
        self.assertIn("stderr details", str(ctx.exception))

    async def test_detail_no_kernels_raises_with_stderr(self):
        profiler = KernelProfiler(_DummyLogger())
        fake = AsyncMock(
            return_value=(
                "==WARNING== No kernels were profiled.",
                "stderr detail",
            )
        )
        with patch("src.agents.profiling.run_gpu_executable", new=fake):
            with self.assertRaises(NcuError) as ctx:
                await profiler.profile_details(
                    Path("/tmp/bin"), Path("current.cu"), ["k"]
                )
        self.assertIn("stderr detail", str(ctx.exception))


class NcuDetailMatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_matches_pick_the_longest_and_return_all(self):
        csv = (
            '"ID","Process ID","Process Name","Host Name",'
            '"Kernel Name","Section Name","Metric Name","Metric Unit",'
            '"Metric Value"\n'
            '"0","1","bin","host","kernel_fast(float*)",'
            '"GPU Speed Of Light Throughput","gpu__time_duration.sum",'
            '"nsec","1000"\n'
            '"1","1","bin","host","kernel_slow(float*)",'
            '"GPU Speed Of Light Throughput","gpu__time_duration.sum",'
            '"nsec","9000"\n'
        )
        profiler = KernelProfiler(_DummyLogger())
        with patch.object(
            profiler,
            "_run_detail_command",
            new=AsyncMock(return_value=(csv, "")),
        ):
            summary, matched = await profiler.profile_details(
                Path("/tmp/bin"), Path("current.cu"), ["kernel"]
            )
        self.assertEqual(matched, ["kernel_slow", "kernel_fast"])
        self.assertTrue(summary.startswith("Kernel: kernel_slow"))

    def test_coverage_note_matches_cleaned_names(self):
        durations = {
            "<unnamed>::k_impl": 0.5,
            "void k_impl<float>": 0.3,
            "void other_kernel": 0.2,
        }
        note = KernelProfiler._coverage_note("k_impl", durations)
        self.assertIn("80.0% of total kernel duration", note)
        skipped = note.split("kernels not profiled:", 1)[1]
        self.assertIn("other_kernel", skipped)
        self.assertNotIn("k_impl", skipped)


class NcuReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_launch_failed_retries_with_application_replay(self):
        profiler = KernelProfiler(_DummyLogger())
        fake = AsyncMock(
            side_effect=[ExecutionError("==ERROR== LaunchFailed"), ("ok", "")]
        )
        with patch("src.agents.profiling.run_gpu_executable", new=fake):
            stdout, stderr = await profiler._run_detail_command(
                Path("/tmp/fake.bin"), Path("current.cu"), ["kernel"]
            )
        self.assertEqual(stdout, "ok")
        self.assertEqual(stderr, "")
        self.assertEqual(fake.await_count, 2)


if __name__ == "__main__":
    unittest.main()
