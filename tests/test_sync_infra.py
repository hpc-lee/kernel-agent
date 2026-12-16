import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.agents import artifacts, cheating_guard, execution, llm, profiling
from src.agents.adapters import run_gpu_executable
from src.agents.errors import ExecutionError, NetworkError


class _FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status = status
        self._payload = payload
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def read(self):
        if isinstance(self._payload, Exception):
            return b"{}"
        return json.dumps(self._payload or {}).encode()

    async def text(self):
        if self._text:
            return self._text
        if isinstance(self._payload, Exception):
            return "not json"
        return json.dumps(self._payload or {})

    async def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeSession:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc

    def post(self, *args, **kwargs):
        if self.exc is not None:
            raise self.exc
        return self.response


class AdapterClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, response=None, exc=None):
        with tempfile.NamedTemporaryFile(suffix=".bin") as handle:
            handle.write(b"\x7fELF")
            handle.flush()
            session = _FakeSession(response, exc)
            with patch(
                "src.agents.adapters.TCPClient.get_session",
                return_value=session,
            ), patch("asyncio.sleep", new=AsyncMockSleep()):
                return await run_gpu_executable(
                    Path(handle.name), 5, "job"
                )

    async def test_client_timeout_is_network_error(self):
        with self.assertRaises(NetworkError) as ctx:
            await self._run(exc=asyncio.TimeoutError())
        self.assertEqual(ctx.exception.reason, "client-timeout")

    async def test_gpu_5xx_is_network_error(self):
        with self.assertRaises(NetworkError) as ctx:
            await self._run(response=_FakeResponse(503, text="busy"))
        self.assertEqual(ctx.exception.reason, "service-5xx")

    async def test_gpu_invalid_json_is_network_error(self):
        with self.assertRaises(NetworkError) as ctx:
            await self._run(
                response=_FakeResponse(200, payload=ValueError("bad"))
            )
        self.assertEqual(ctx.exception.reason, "bad-response")

    async def test_server_execution_timeout_stays_execution_error(self):
        with self.assertRaises(ExecutionError) as ctx:
            await self._run(
                response=_FakeResponse(
                    200, payload={"success": False, "message": "Timeout: hang"}
                )
            )
        self.assertNotIsInstance(ctx.exception, NetworkError)


class AsyncMockSleep:
    async def __call__(self, *args, **kwargs):
        return None


class ExecutionTests(unittest.TestCase):
    def test_cross_call_state_detects_mutable_static_and_device_globals(self):
        code = (
            "static int calls = 0;\n"
            "__device__ float cache[128];\n"
            "static const int N = 4;\n"
            "__shared__ float tile[32];\n"
            "int f(){ static float acc = 0; return 0; }\n"
        )
        found = execution.cross_call_state(code)
        self.assertTrue(any("calls" in item for item in found))
        self.assertTrue(any("cache" in item for item in found))
        self.assertTrue(any("acc" in item for item in found))
        self.assertFalse(any("N =" in item for item in found))
        self.assertFalse(any("tile" in item for item in found))

    def test_harness_float_dtype_reads_tensor_options(self):
        driver = (
            "void kb_poison(torch::Tensor& t) { t.scalar_type() == torch::kFloat16; }\n"
            "auto a = torch::randn({4}, torch::TensorOptions().dtype(torch::kFloat32));\n"
        )
        self.assertEqual(execution.harness_float_dtype(driver), "fp32")
        self.assertIsNone(
            execution.harness_float_dtype(
                "auto a = torch::TensorOptions().dtype(torch::kFloat16);"
            )
        )

    def test_inject_recompute_probe_poisons_before_launch(self):
        driver = (
            "void kb_poison(torch::Tensor& t) {}\n"
            "bool kb_all_finite(const torch::Tensor& t) { return true; }\n"
            "int main() {\n"
            "  torch::Tensor out; float* x = nullptr;\n"
            "  launch_gpu_implementation(out.data_ptr(), x, 1);\n"
            "}\n"
        )
        text, ok = execution.inject_recompute_probe(driver)
        self.assertTrue(ok)
        self.assertIn(execution.RECOMPUTE_PROBE_MARKER, text)
        self.assertIn("kb_poison(out)", text)
        self.assertEqual(execution.RECOMPUTE_FAIL, "KB_RECOMPUTE_FAIL")

    def test_narrow_float_tokens_allow_tf32(self):
        driver = (
            "auto a = torch::TensorOptions().dtype(torch::kFloat32);\n"
        )
        self.assertEqual(execution.narrow_float_tokens("float x = 1;", driver), [])
        tokens = execution.narrow_float_tokens("__half x; __nv_bfloat16 y;", driver)
        self.assertTrue(tokens)
        self.assertEqual(
            execution.narrow_float_tokens("wmma::precision::tf32 x;", driver), []
        )


class CheatingGuardTests(unittest.TestCase):
    def test_comments_are_ignored(self):
        self.assertIsNone(
            cheating_guard.check("// cutlass::gemm is not used\nfloat x = 1;")
        )
        self.assertIsNone(
            cheating_guard.check("/* cute:: */ float x = 1;")
        )
        self.assertIsNotNone(
            cheating_guard.check("/* ok */ cutlass::gemm g;")
        )

    def test_fp32_precision_contract(self):
        driver = "auto a = torch::TensorOptions().dtype(torch::kFloat32);\n"
        reason = cheating_guard.check("__half2 h;", driver)
        self.assertIsNotNone(reason)
        self.assertIn("FP32 precision contract", reason)
        self.assertIsNone(
            cheating_guard.check("wmma::precision::tf32 x;", driver)
        )


class LlmEffortTests(unittest.TestCase):
    def test_phase_effort_selection(self):
        with patch(
            "src.agents.llm.config.PHASE_REASONING_EFFORT", False
        ), patch("src.agents.llm.config.REASONING_EFFORT", "max"):
            self.assertEqual(llm._effort_for("diagnose"), "max")
        with patch(
            "src.agents.llm.config.PHASE_REASONING_EFFORT", True
        ), patch(
            "src.agents.llm.config.PHASE_REASONING_EFFORT_LOW", "low"
        ), patch(
            "src.agents.llm.config.PHASE_REASONING_EFFORT_PURPOSES",
            "technique",
        ), patch("src.agents.llm.config.REASONING_EFFORT", "max"):
            self.assertEqual(llm._effort_for("technique"), "low")
            self.assertEqual(llm._effort_for("diagnose"), "max")


class ProfilingTests(unittest.TestCase):
    def test_nan_metric_renders_as_null(self):
        self.assertEqual(
            profiling.KernelProfiler._metric_text(
                {"Metric Value": float("nan")}
            ),
            "null (not executed)",
        )
        self.assertEqual(
            profiling.KernelProfiler._metric_text({"Metric Value": "12.5"}),
            "12.5",
        )


if __name__ == "__main__":
    unittest.main()


class ArtifactsTests(unittest.TestCase):
    def test_attempt_artifacts_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            diff = artifacts.save_attempt_diff(
                folder, 2, "cp.async_pipelining", "float x;", "float4 y; cp.async;"
            )
            self.assertTrue((folder / diff["path"]).exists())
            self.assertFalse(diff["identical"])
            self.assertIn("cp.async", diff["added_apis"])
            profile = artifacts.save_candidate_profile(
                folder, 2, "cp.async_pipelining", {"ncu_summary": "x"}
            )
            self.assertTrue((folder / profile).exists())
            artifacts.log_attempt(folder, {"step": 2, "status": "near_miss"})
            artifacts.log_continuation(folder, {"step": 2, "continue": "yes"})
            artifacts.log_step(
                folder,
                step=2,
                bottleneck="b",
                technique="t",
                success=True,
                outcome=artifacts.STEP_NO_COMMIT,
                attempts=2,
                message="m",
            )
            attempt_rows = (folder / "attempts.jsonl").read_text().splitlines()
            self.assertEqual(len(attempt_rows), 1)
            cont_rows = (folder / "continuations.jsonl").read_text().splitlines()
            self.assertEqual(len(cont_rows), 1)
            row = json.loads(
                (folder / "optimization_log.jsonl").read_text().splitlines()[0]
            )
            self.assertEqual(row["outcome"], "no_commit")
            self.assertEqual(row["attempts"], 2)
            self.assertEqual(
                (artifacts.STEP_COMMITTED, artifacts.STEP_NO_COMMIT, artifacts.STEP_NO_CANDIDATE),
                ("committed", "no_commit", "no_candidate"),
            )
            with self.assertRaises(ValueError):
                artifacts.log_step(
                    folder,
                    step=3,
                    bottleneck="b",
                    technique="t",
                    success=False,
                    outcome="failed",
                    message="legacy",
                )
