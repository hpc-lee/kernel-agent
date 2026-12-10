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


class CommandTests(unittest.TestCase):
    def test_commands_use_profiler_start_stop_without_a_kernel_filter(self):
        profiler = KernelProfiler(_DummyLogger())
        probe = profiler._probe_command()
        self.assertIn("--profile-from-start off", probe)
        self.assertIn("--target-processes all", probe)
        self.assertNotIn("-k ", probe)
        detail = profiler._detail_command()
        self.assertIn("--profile-from-start off", detail)
        self.assertIn("--target-processes all", detail)
        self.assertIn("--section=SpeedOfLight", detail)
        self.assertNotIn("-k ", detail)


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

    async def detail(self, binary_path, source):
        return [], [], []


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
                    Path("/tmp/bin"), Path("current.cu")
                )
        self.assertIn("stderr detail", str(ctx.exception))


class NcuDetailMatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_top_two_kernels_are_summarized_heaviest_first(self):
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
            summaries, collected, hidden = await profiler.profile_details(
                Path("/tmp/bin"), Path("current.cu")
            )
        self.assertEqual(
            collected, ["kernel_slow(float*)", "kernel_fast(float*)"]
        )
        self.assertEqual(
            [name for name, _ in summaries],
            ["kernel_slow(float*)", "kernel_fast(float*)"],
        )
        self.assertTrue(
            summaries[0][1].startswith("Kernel: kernel_slow(float*)")
        )
        self.assertEqual(
            hidden, [("kernel_fast(float*)", 0.001)]
        )

    async def test_three_kernel_csv_exposes_hidden_durations(self):
        csv = (
            '"ID","Process ID","Process Name","Host Name",'
            '"Kernel Name","Section Name","Metric Name","Metric Unit",'
            '"Metric Value"\n'
            '"0","1","bin","host","main(float*)",'
            '"GPU Speed Of Light Throughput","gpu__time_duration.sum",'
            '"usecond","998"\n'
            '"1","1","bin","host","tiny_a(float*)",'
            '"GPU Speed Of Light Throughput","gpu__time_duration.sum",'
            '"usecond","0.9"\n'
            '"2","1","bin","host","tiny_b(float*)",'
            '"GPU Speed Of Light Throughput","gpu__time_duration.sum",'
            '"usecond","0.9"\n'
        )
        profiler = KernelProfiler(_DummyLogger())
        with patch.object(
            profiler,
            "_run_detail_command",
            new=AsyncMock(return_value=(csv, "")),
        ):
            summaries, collected, hidden = await profiler.profile_details(
                Path("/tmp/bin"), Path("current.cu")
            )
        self.assertEqual(
            [name for name, _ in summaries],
            ["main(float*)", "tiny_a(float*)"],
        )
        self.assertEqual(
            collected,
            ["main(float*)", "tiny_a(float*)", "tiny_b(float*)"],
        )
        # The second summary can still be dropped by selection, so every
        # non-primary kernel carries its CSV duration.
        self.assertEqual(
            [name for name, _ in hidden],
            ["tiny_a(float*)", "tiny_b(float*)"],
        )
        for _, duration_ms in hidden:
            self.assertAlmostEqual(duration_ms, 0.0009)

    def test_coverage_note_uses_exact_kernel_keys(self):
        durations = {
            "k_impl": 0.5,
            "<unnamed>::k_impl": 0.3,
            "void other_kernel": 0.2,
        }
        note = KernelProfiler._coverage_note("k_impl", durations)
        self.assertIn("50.0% of total kernel duration", note)
        skipped = note.split("other kernels:", 1)[1]
        self.assertIn("other_kernel", skipped)
        self.assertIn("<unnamed>::k_impl", skipped)


class NcuReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_launch_failed_retries_with_application_replay(self):
        profiler = KernelProfiler(_DummyLogger())
        fake = AsyncMock(
            side_effect=[ExecutionError("==ERROR== LaunchFailed"), ("ok", "")]
        )
        with patch("src.agents.profiling.run_gpu_executable", new=fake):
            stdout, stderr = await profiler._run_detail_command(
                Path("/tmp/fake.bin"), Path("current.cu")
            )
        self.assertEqual(stdout, "ok")
        self.assertEqual(stderr, "")
        self.assertEqual(fake.await_count, 2)


if __name__ == "__main__":
    unittest.main()
