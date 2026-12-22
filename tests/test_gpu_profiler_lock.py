import asyncio
import unittest
from unittest.mock import patch

from src.servers import gpu


class ProfilerPrefixTests(unittest.TestCase):
    def test_matches_ncu_and_nsys_tokens(self):
        for prefix in (
            "ncu --set full",
            "ncu\t--set full",
            "NVIDIA_TF32_OVERRIDE=0 ncu --metrics sm__cycles",
            "nsys profile --trace=cuda",
            "env X=1; nsys profile",
            "foo | ncu ",
        ):
            with self.subTest(prefix=prefix):
                self.assertTrue(gpu.is_profiler_prefix(prefix))

    def test_does_not_match_substrings_or_missing_space(self):
        for prefix in (
            None,
            "",
            "ncu",
            "nsys",
            "xncu --set full",
            "xnsys profile",
            "echo xncu --set full",
            "echo ncu-cli ",
            "myncu ",
        ):
            with self.subTest(prefix=prefix):
                self.assertFalse(gpu.is_profiler_prefix(prefix))


class ProfilerMutexTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        gpu.PROFILER_LOCK = asyncio.Lock()

    async def test_two_profilers_serialize_while_non_profiler_runs(self):
        order = []
        started_a = asyncio.Event()
        release_a = asyncio.Event()

        async def fake_exec(binary_path, args, **kwargs):
            order.append(("start", binary_path))
            if binary_path == "A":
                started_a.set()
                await release_a.wait()
            order.append(("end", binary_path))
            return "out", "err"

        with patch.object(
            gpu, "exec_binary", side_effect=fake_exec
        ), patch.object(gpu, "cleanup_temp_file") as cleanup:
            task_a = asyncio.create_task(
                gpu.run_binary_request(
                    "A", [], prefix_command="ncu --set full"
                )
            )
            await started_a.wait()
            task_b = asyncio.create_task(
                gpu.run_binary_request(
                    "B", [], prefix_command="nsys profile"
                )
            )
            task_c = asyncio.create_task(
                gpu.run_binary_request("C", [], prefix_command=None)
            )
            await asyncio.sleep(0.05)
            self.assertIn(("start", "C"), order)
            self.assertIn(("end", "C"), order)
            self.assertNotIn(("start", "B"), order)
            release_a.set()
            await asyncio.gather(task_a, task_b, task_c)

        starts = [name for kind, name in order if kind == "start"]
        self.assertEqual(starts.count("A"), 1)
        self.assertEqual(starts.count("B"), 1)
        self.assertEqual(starts.count("C"), 1)
        self.assertLess(
            order.index(("end", "A")), order.index(("start", "B"))
        )
        self.assertEqual(cleanup.call_count, 3)

    async def test_non_profiler_not_blocked_by_profiler_lock(self):
        order = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fake_exec(binary_path, args, **kwargs):
            order.append(("start", binary_path))
            if binary_path == "prof":
                entered.set()
                await release.wait()
            order.append(("end", binary_path))
            return "out", "err"

        async def run_prof():
            return await gpu.run_binary_request(
                "prof", [], prefix_command="ncu --set full"
            )

        with patch.object(
            gpu, "exec_binary", side_effect=fake_exec
        ), patch.object(gpu, "cleanup_temp_file"):
            prof_task = asyncio.create_task(run_prof())
            await entered.wait()
            await gpu.run_binary_request("fast", [], prefix_command=None)
            self.assertIn(("end", "fast"), order)
            self.assertNotIn(("end", "prof"), order)
            release.set()
            await prof_task


if __name__ == "__main__":
    unittest.main()
