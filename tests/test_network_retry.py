import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp

from src.agents import selection
from src.agents.adapters import compile_cu, lint_cu
from src.agents.errors import (
    CompileError,
    FailureKind,
    LintError,
    NetworkError,
    classify_failure,
)
from src.agents.execution import classify_error
from src.config import config
from src.resources.client import TCPClient, build_connector


class _FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    async def read(self):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FailingEnter:
    def __init__(self, error):
        self.error = error

    async def __aenter__(self):
        raise self.error

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = []

    def post(self, url, data=None, timeout=None):
        self.calls.append((url, timeout))
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            return _FailingEnter(effect)
        return effect


class NetworkRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".cpp", delete=False
        )
        handle.write("void launch_gpu_implementation(float*, int);\n")
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        self.driver = Path(handle.name)
        self.cuda = Path(handle.name)

    async def test_lint_retries_a_disconnect_then_succeeds(self):
        session = _FakeSession(
            [aiohttp.ServerDisconnectedError(), _FakeResponse(200, b"ok")]
        )
        sleep = AsyncMock()
        with patch.object(TCPClient, "get_session", return_value=session), patch(
            "src.agents.adapters.asyncio.sleep", new=sleep
        ):
            await lint_cu(self.driver, self.cuda, "sm_86", job_name="retry")

        self.assertEqual(len(session.calls), 2)
        sleep.assert_awaited_once()

    async def test_compile_retries_then_raises_network_error(self):
        session = _FakeSession(
            [aiohttp.ClientConnectionError("down")] * 3
        )
        with patch.object(config, "NETWORK_RETRY_ATTEMPTS", 3), patch.object(
            config, "NETWORK_RETRY_BASE_DELAY_S", 0
        ), patch.object(
            TCPClient, "get_session", return_value=session
        ), patch(
            "src.agents.adapters.asyncio.sleep", new=AsyncMock()
        ):
            with self.assertRaises(NetworkError) as ctx:
                await compile_cu(
                    self.driver, self.cuda, "sm_86", job_name="retry"
                )

        self.assertEqual(len(session.calls), 3)
        self.assertNotIsInstance(ctx.exception, (LintError, CompileError))
        self.assertEqual(
            classify_failure(ctx.exception), FailureKind.NETWORK
        )
        text = classify_error(ctx.exception)
        self.assertIn("NETWORK", text)
        self.assertNotIn("LINT", text)
        self.assertNotIn("COMPILATION", text)

    async def test_http_status_error_is_not_retried(self):
        session = _FakeSession(
            [_FakeResponse(400, b'{"message": "syntax error"}')]
        )
        sleep = AsyncMock()
        with patch.object(TCPClient, "get_session", return_value=session), patch(
            "src.agents.adapters.asyncio.sleep", new=sleep
        ):
            with self.assertRaises(LintError):
                await lint_cu(
                    self.driver, self.cuda, "sm_86", job_name="bad-code"
                )

        self.assertEqual(len(session.calls), 1)
        sleep.assert_not_awaited()

    async def test_keepalive_is_shorter_than_the_server_default(self):
        connector = build_connector()
        try:
            self.assertEqual(connector._keepalive_timeout, 4.0)
            self.assertLess(connector._keepalive_timeout, 5.0)
        finally:
            await connector.close()


class _CountingChat:
    def __init__(self):
        self.calls = 0

    async def complete(self, *args, **kwargs):
        self.calls += 1
        return "```cuda\nint x;\n```"


class _DummyLogger:
    def warning(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


class RepairNetworkTests(unittest.IsolatedAsyncioTestCase):
    async def test_network_error_does_not_trigger_a_repair_llm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chat = _CountingChat()
            with patch(
                "src.agents.selection.lint_cu",
                new=AsyncMock(
                    side_effect=NetworkError(
                        "/lint service unreachable after 3 attempts"
                    )
                ),
            ):
                with self.assertRaises(NetworkError) as ctx:
                    await selection.repair_until_valid(
                        evaluator=AsyncMock(),
                        chat=chat,
                        kb=None,
                        driver_path=Path("/tmp/driver.cpp"),
                        gpu_sm="sm_86",
                        code="__global__ void k() {}\n",
                        driver_code=(
                            "void launch_gpu_implementation(float*, int);\n"
                        ),
                        gpu_info="",
                        folder=folder,
                        step=1,
                        bottleneck="b",
                        technique="t",
                        logger=_DummyLogger(),
                    )

            # No repair prompt, and the loop stopped on its first validation.
            self.assertEqual(chat.calls, 0)
            self.assertEqual(
                getattr(ctx.exception, "kb_stop", ""), "network-error"
            )
            self.assertEqual(getattr(ctx.exception, "kb_attempts", None), 1)
            events = [
                json.loads(line)
                for line in (folder / "error_events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(events[-1]["stage"], "lint")
            self.assertEqual(events[-1]["error_kind"], "network")
            self.assertNotIn("LINT", events[-1]["error_type"])
            rows = [
                json.loads(line)
                for line in (folder / "optimization_log.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(rows[-1]["retry"], 0)
            self.assertIn("NETWORK", rows[-1]["message"])


if __name__ == "__main__":
    unittest.main()
