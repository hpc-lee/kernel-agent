import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from scripts.run_optimization import (
    _run_problem_tasks,
    async_main,
    main,
    prepare_experiment_dir,
)
from src.agents.errors import ServiceUnavailableAbort
from src.config import config


class ExperimentPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name) / "experiment"

    def tearDown(self):
        self.tmp.cleanup()

    def _make_experiment(self):
        op = self.out_dir / "001_op"
        op.mkdir(parents=True)
        (op / "state.json").write_text("{}\n", encoding="utf-8")
        (op / "versions.jsonl").write_text("{}\n", encoding="utf-8")
        (self.out_dir / "run.log").write_text("log\n", encoding="utf-8")

    def test_resume_keeps_the_whole_experiment(self):
        self._make_experiment()
        self.assertTrue(
            prepare_experiment_dir(
                self.out_dir, resume=True, any_state=True
            )
        )
        self.assertTrue((self.out_dir / "001_op" / "state.json").exists())
        self.assertTrue((self.out_dir / "run.log").exists())

    def test_fresh_start_deletes_the_whole_experiment(self):
        self._make_experiment()
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=True, any_state=False
            )
        )
        self.assertFalse(self.out_dir.exists())

    def test_resume_false_deletes_the_whole_experiment(self):
        self._make_experiment()
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=False, any_state=True
            )
        )
        self.assertFalse(self.out_dir.exists())

    def test_missing_experiment_directory_is_fine(self):
        self.assertFalse(
            prepare_experiment_dir(
                self.out_dir, resume=False, any_state=False
            )
        )
        self.assertFalse(self.out_dir.exists())


class ServiceAbortTests(unittest.IsolatedAsyncioTestCase):
    async def test_abort_cancels_pending_operator_tasks(self):
        cancelled = []

        async def fail():
            await asyncio.sleep(0)
            raise ServiceUnavailableAbort("shared service down")

        async def slow():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        tasks = [
            asyncio.create_task(fail()),
            asyncio.create_task(slow()),
        ]
        with self.assertRaises(ServiceUnavailableAbort):
            await _run_problem_tasks(tasks)
        self.assertTrue(cancelled)

    async def test_cute_index_error_aborts_the_experiment(self):
        from src.agents.cute_index import CuteIndexError

        async def fail():
            await asyncio.sleep(0)
            raise CuteIndexError("CUTLASS headers not found")

        tasks = [asyncio.create_task(fail())]
        with self.assertRaises(CuteIndexError):
            await _run_problem_tasks(tasks)

    async def test_operator_results_are_kept_in_order(self):
        async def ok():
            return True

        async def failed():
            return False

        results = await _run_problem_tasks(
            [asyncio.create_task(ok()), asyncio.create_task(failed())]
        )
        self.assertEqual(results, [True, False])

    async def test_async_main_returns_three_on_service_abort(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "sys.argv",
            ["run_optimization.py", "--experiment-name", "x", "op"],
        ), patch(
            "scripts.run_optimization.ROOT_DIR", Path(tmp)
        ), patch(
            "scripts.run_optimization.build_entries_from_operator_paths",
            return_value=[{"id": "op"}],
        ), patch(
            "scripts.run_optimization.prepare_experiment_dir",
            return_value=False,
        ), patch(
            "scripts.run_optimization.KnowledgeBase.load",
            return_value=object(),
        ), patch(
            "scripts.run_optimization.process_problem",
            new=AsyncMock(
                side_effect=ServiceUnavailableAbort("shared service down")
            ),
        ), patch(
            "scripts.run_optimization.TCPClient.close_session",
            new=AsyncMock(),
        ), patch(
            "scripts.run_optimization.logger"
        ), patch(
            "scripts.run_optimization.config.print_config"
        ), patch.object(
            config, "GPU_MODEL", "A40"
        ), patch.object(
            config, "GPU_SM", "sm_86"
        ), patch.object(
            config, "GPU_FORM_FACTOR", "pcie"
        ):
            code = await async_main()
        self.assertEqual(code, 3)

    def test_main_exits_with_code_three(self):
        with patch(
            "scripts.run_optimization.async_main",
            new=AsyncMock(return_value=3),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 3)


if __name__ == "__main__":
    unittest.main()
