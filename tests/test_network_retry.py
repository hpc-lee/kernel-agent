import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp

from src.agents import selection
from src.agents.adapters import (
    _error_full_message,
    _retry_wait,
    _run_gpu_binary,
    compile_cu,
    lint_cu,
)
from src.agents.errors import (
    CompileError,
    ExecutionError,
    FailureKind,
    LintError,
    NetworkError,
    classify_failure,
)
from src.agents.execution import classify_error
from src.config import config
from src.resources.client import TCPClient, build_connector


class RetryWaitTests(unittest.TestCase):
    def test_caps_the_delay_at_the_configured_maximum(self):
        self.assertEqual(_retry_wait(100.0, 60.0, 1800.0, 0.0), 60.0)

    def test_stops_when_the_sleep_budget_is_spent(self):
        self.assertIsNone(_retry_wait(10.0, 60.0, 100.0, 100.0))
        self.assertIsNone(_retry_wait(10.0, 60.0, 100.0, 130.0))

    def test_returns_the_normal_backoff_within_budget(self):
        self.assertEqual(_retry_wait(10.0, 60.0, 100.0, 20.0), 10.0)

    def test_trims_the_wait_to_the_remaining_budget(self):
        self.assertEqual(_retry_wait(10.0, 60.0, 100.0, 95.0), 5.0)


class FullErrorMessageTests(unittest.TestCase):
    def test_prefers_full_message(self):
        body = json.dumps(
            {"message": "short", "full_message": "the whole log"}
        )
        self.assertEqual(_error_full_message(body), "the whole log")

    def test_falls_back_to_message_then_raw_text(self):
        self.assertEqual(
            _error_full_message(json.dumps({"message": "only"})), "only"
        )
        self.assertEqual(_error_full_message("plain text"), "plain text")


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

    async def test_diagnostic_exception_carries_the_verbatim_full_message(self):
        message = "cuda_model.cu(12): error: bad thing\n" + "m" * 64000
        full = "cuda_model.cu(12): error: bad thing\n" + "f" * 200000
        body = json.dumps(
            {"message": message, "full_message": full}
        ).encode("utf-8")
        session = _FakeSession([_FakeResponse(400, body)])
        with patch.object(TCPClient, "get_session", return_value=session):
            with self.assertRaises(LintError) as ctx:
                await lint_cu(
                    self.driver, self.cuda, "sm_86", job_name="full"
                )
        self.assertGreater(len(str(ctx.exception)), 100000)
        self.assertEqual(ctx.exception.full_message, full)
        self.assertEqual(len(ctx.exception.full_message), len(full))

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
        self.assertEqual(ctx.exception.reason, "connection")
        self.assertEqual(
            classify_failure(ctx.exception), FailureKind.NETWORK
        )
        text = classify_error(ctx.exception)
        self.assertIn("NETWORK", text)
        self.assertIn("reason=connection", text)
        self.assertNotIn("LINT", text)
        self.assertNotIn("COMPILATION", text)

    async def test_http_status_error_is_not_retried(self):
        session = _FakeSession(
            [
                _FakeResponse(
                    400,
                    b'{"message": "cuda_model.cu(12): error: expected a \\";\\""}',
                )
            ]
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


class _JsonResponse:
    def __init__(self, status, payload):
        self.status = status
        self.payload = payload

    async def json(self):
        return self.payload

    async def text(self):
        return json.dumps(self.payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class GpuBinaryErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_execution_timeout_stays_execution_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "kernel.bin"
            binary.write_bytes(b"x")
            session = _FakeSession(
                [
                    _JsonResponse(
                        200,
                        {
                            "success": False,
                            "message": "Timeout: execution timed out after 3600 seconds",
                        },
                    )
                ]
            )
            with patch.object(
                TCPClient, "get_session", return_value=session
            ):
                with self.assertRaises(ExecutionError) as ctx:
                    await _run_gpu_binary(
                        binary, "http://gpu", 5.0, "job"
                    )
        self.assertIn("Timeout:", str(ctx.exception))
        self.assertNotIsInstance(ctx.exception, NetworkError)

    async def test_client_timeout_is_network_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "kernel.bin"
            binary.write_bytes(b"x")
            session = _FakeSession(
                [asyncio.TimeoutError(), asyncio.TimeoutError()]
            )
            sleep = AsyncMock()
            with patch.object(
                TCPClient, "get_session", return_value=session
            ), patch("src.agents.adapters.asyncio.sleep", new=sleep):
                with self.assertRaises(NetworkError) as ctx:
                    await _run_gpu_binary(
                        binary, "http://gpu", 5.0, "job"
                    )
        self.assertEqual(ctx.exception.reason, "client-timeout")
        sleep.assert_awaited_once()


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
            self.assertEqual(events[-1]["reason"], "connection")
            self.assertNotIn("LINT", events[-1]["error_type"])

    async def test_infrastructure_statuses_never_reach_the_repair_llm(self):
        cases = [
            (
                500,
                b'{"message": "Unexpected error during compilation"}',
                "service-5xx",
            ),
            (
                503,
                b'{"message": "Service Unavailable"}',
                "service-5xx",
            ),
            (
                429,
                b'{"message": "Too Many Requests"}',
                "service-throttled",
            ),
            (
                400,
                b'{"message": "lint timeout"}',
                "service-timeout",
            ),
            (
                422,
                b'{"detail": [{"loc": ["body"], "msg": "Field required"}]}',
                "service-validation",
            ),
        ]
        attempts = 3
        for status, body, expected_reason in cases:
            with self.subTest(status=status):
                with tempfile.TemporaryDirectory() as tmp:
                    folder = Path(tmp)
                    driver = folder / "driver.cpp"
                    driver.write_text(
                        "void launch_gpu_implementation(float*, int);\n",
                        encoding="utf-8",
                    )
                    chat = _CountingChat()
                    session = _FakeSession(
                        [_FakeResponse(status, body)] * attempts
                    )
                    with patch.object(
                        config, "NETWORK_RETRY_ATTEMPTS", attempts
                    ), patch.object(
                        config, "NETWORK_RETRY_BASE_DELAY_S", 0
                    ), patch.object(
                        TCPClient, "get_session", return_value=session
                    ), patch(
                        "src.agents.adapters.asyncio.sleep", new=AsyncMock()
                    ):
                        with self.assertRaises(NetworkError) as ctx:
                            await selection.repair_until_valid(
                                evaluator=AsyncMock(),
                                chat=chat,
                                kb=None,
                                driver_path=driver,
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

                    self.assertEqual(
                        ctx.exception.reason, expected_reason
                    )
                    # The candidate was never judged: no repair request.
                    self.assertEqual(chat.calls, 0)
                    self.assertEqual(len(session.calls), attempts)

                    events = [
                        json.loads(line)
                        for line in (folder / "error_events.jsonl")
                        .read_text(encoding="utf-8")
                        .splitlines()
                    ]
                    self.assertEqual(events[-1]["stage"], "lint")
                    self.assertEqual(events[-1]["error_kind"], "network")
                    self.assertEqual(
                        events[-1]["reason"], expected_reason
                    )
                    self.assertNotIn("LINT", events[-1]["error_type"])



if __name__ == "__main__":
    unittest.main()
