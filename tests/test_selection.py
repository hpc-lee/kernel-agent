import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.errors import (
    CompileError,
    FeedbackError,
    LintError,
    NcuError,
)
from src.agents.knowledge import KnowledgeBase, Route
from src.agents.llm import NoResponseError
from src.agents.profiling import KernelProfiler
from src.agents.selection import (
    _driver_dtype,
    direction_error_type,
    operator_type_hint,
    repair_stop_text,
    Diagnosis,
    Measurement,
    NO_LAUNCHER_BOTTLENECK,
    TechniqueChoice,
    bare_launcher,
    choose_technique,
    detail_filter_candidates,
    detail_kernel_names,
    diagnose,
    generate,
    is_deterministic_ncu_failure,
    match_name,
    measure_and_route,
    repair_until_valid,
)


class DummyLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


SATURATED_FP16_SUMMARY = """Kernel: k
  Compute (SM) throughput: 50.0 %
  Memory throughput (SOL): 40.0 %
  DRAM throughput: 35.0 %
  Achieved Occupancy: 60.0 %
  Waves per SM: 8.0
  Tensor core utilization: 92.0 %
  FMA (FP32) pipe utilization: 10.0 %
  Global load coalescing (sectors/request): 4.0
  Shared memory bank conflicts: 0
  Local memory load sectors (register spills): 0
  Stall: long scoreboard (memory latency): 20.0 %"""

FP32_LANE_SUMMARY = SATURATED_FP16_SUMMARY.replace(
    "Tensor core utilization: 92.0 %", "Tensor core utilization: 0.0 %"
).replace(
    "FMA (FP32) pipe utilization: 10.0 %",
    "FMA (FP32) pipe utilization: 92.0 %",
)


class ProfilerDigestBridgeTests(unittest.TestCase):
    def test_operator_type_hint_reads_tensor_reference_calls(self):
        self.assertEqual(operator_type_hint("at::matmul(a, b)"), "gemm")
        self.assertEqual(operator_type_hint("torch::conv2d(x, w)"), "conv")
        self.assertEqual(
            operator_type_hint("torch::add(a, b) + at::relu(x)"), ""
        )
        self.assertEqual(operator_type_hint(""), "")

    def test_driver_dtype_buckets(self):
        self.assertEqual(
            _driver_dtype("torch::TensorOptions().dtype(torch::kFloat32)"),
            "fp32",
        )
        self.assertEqual(
            _driver_dtype("torch::TensorOptions().dtype(torch::kFloat16)"),
            "fp16",
        )
        self.assertEqual(
            _driver_dtype("torch::TensorOptions().dtype(torch::kHalf)"),
            "fp16",
        )
        self.assertEqual(
            _driver_dtype("torch::TensorOptions().dtype(torch::kBFloat16)"),
            "bf16",
        )
        self.assertEqual(_driver_dtype(""), "fp32")
        # A bare token is not the declaration; the harness mentions all dtypes.
        self.assertEqual(_driver_dtype("at::kFloat16"), "fp32")

    def test_driver_dtype_ignores_the_harness_poison_checks(self):
        driver = """
void kb_poison(torch::Tensor& t) {
  if (t.scalar_type() == torch::kFloat16 ||
      t.scalar_type() == torch::kFloat32 ||
      t.scalar_type() == torch::kFloat64) {}
}
auto input = torch::randn(
    {n}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
"""
        self.assertEqual(_driver_dtype(driver), "fp32")

class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.steps = []
        self.prompts = []
        self.deadlines = []
        self.format_issues = []

    async def complete(
        self,
        prompt,
        *,
        step=None,
        purpose="",
        attempt=None,
        deadline=None,
        format_issue="",
    ):
        self.calls.append(purpose)
        self.steps.append((step, purpose, attempt))
        self.prompts.append(prompt)
        self.deadlines.append(deadline)
        self.format_issues.append(format_issue)
        return self.responses.pop(0)


class FakeProfiler:
    def __init__(
        self,
        durations,
        summary="NCU",
        fail_detail=False,
        detail_error=None,
        matched=None,
        matched_calls=None,
        fail_filters=(),
    ):
        self.durations = durations
        self.summary = summary
        self.fail_detail = fail_detail
        self.detail_error = detail_error
        self.matched = matched
        self.matched_calls = [
            list(value) for value in (matched_calls or [])
        ]
        self.fail_filters = [list(value) for value in fail_filters]
        self.detail_calls = []
        self.last_kernel_names = []

    async def profile_kernel_durations(self, binary_path, source):
        return self.durations

    async def profile_details(
        self, binary_path, source, kernel_names=None, durations=None
    ):
        self.detail_calls.append(kernel_names)
        if self.fail_detail or self.detail_error is not None:
            raise self.detail_error or NcuError(
                "NCU detail failed with stderr details"
            )
        if kernel_names in self.fail_filters:
            raise NcuError("NCU profiled no kernels for step.cu")
        if self.matched_calls:
            return self.summary, self.matched_calls.pop(0)
        if self.matched is not None:
            return self.summary, self.matched
        return self.summary, kernel_names or []


class CapturingLogger(DummyLogger):
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, message, *args, **kwargs):
        self.infos.append(str(message))

    def warning(self, message, *args, **kwargs):
        self.warnings.append(str(message))


def measurement(route=Route.KERNEL):
    return Measurement(
        e2e_ms=1.0,
        kernel_ms=0.9,
        non_kernel_ms=0.1,
        share=0.1,
        durations={"k": 0.9},
        top_kernel="k",
        route=route,
        ncu_summary="NCU PROFILE BODY",
        probe_ok=True,
        evidence="- Route: kernel\n- e2e: 1.0 ms",
    )


def diagnosis(bottleneck="high_level_inefficiency", route=Route.KERNEL):
    return Diagnosis(
        bottleneck=bottleneck,
        route=route,
        reason="because",
        operator_type="gemm",
        evidence="- evidence",
        ncu_summary="NCU PROFILE BODY",
    )


class BareLauncherTests(unittest.TestCase):
    def test_single_launch_is_bare(self):
        code = (
            "void launch_gpu_implementation(float* x, int n) {\n"
            "    kernel<<<1, 32>>>(x, n);\n"
            "    cudaGetLastError();\n"
            "}\n"
        )
        self.assertTrue(bare_launcher(code))

    def test_helper_with_host_work_is_not_bare(self):
        code = (
            "void launch_gpu_implementation(float* x, int n) {\n"
            "    setup(x, n);\n"
            "    kernel<<<1, 32>>>(x, n);\n"
            "}\n"
        )
        self.assertFalse(bare_launcher(code))

    def test_launch_config_declarations_are_not_host_work(self):
        """`const dim3 grid(...)` is a launch-config constructor, not a call.

        Every seed in level1-oneshape declares grid/block this way, so treating
        the declaration as an unknown call made the check unusable (93/100
        seeds "not bare").
        """
        code = (
            "void launch_gpu_implementation(void* output, void* X, int64_t n) {\n"
            "    constexpr int THREADS = 256;\n"
            "    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));\n"
            "    const dim3 block(THREADS);\n"
            "    sigmoid_kernel<<<grid, block>>>(\n"
            "        static_cast<const float*>(X),\n"
            "        static_cast<float*>(output), n);\n"
            "    cudaGetLastError();\n"
            "}\n"
        )
        self.assertTrue(bare_launcher(code))

    def test_real_seed_is_bare(self):
        seed = Path(
            "/data/lihl/code/kernel-cuda-init/level1-oneshape/021_Sigmoid/init.cu"
        )
        if not seed.exists():
            self.skipTest("operator repository not present")
        self.assertTrue(bare_launcher(seed.read_text()))

    def test_two_launches_are_not_bare(self):
        code = (
            "void launch_gpu_implementation(float* x, int n) {\n"
            "    kernel<<<1, 32>>>(x, n);\n"
            "    kernel<<<1, 32>>>(x, n);\n"
            "}\n"
        )
        self.assertFalse(bare_launcher(code))


class MatchNameTests(unittest.TestCase):
    def test_variants(self):
        candidates = ["memory_bandwidth_saturated", "high_level_inefficiency"]
        self.assertEqual(
            match_name(candidates, "memory_bandwidth_saturated"),
            "memory_bandwidth_saturated",
        )
        self.assertEqual(
            match_name(candidates, "Memory Bandwidth Saturated"),
            "memory_bandwidth_saturated",
        )
        self.assertEqual(
            match_name(candidates, "high_level_inefficiency: because"),
            "high_level_inefficiency",
        )
        self.assertIsNone(match_name(candidates, "nope"))


class DetailFilterTests(unittest.TestCase):
    def test_maps_namespace_and_template_to_source_name(self):
        self.assertEqual(
            detail_kernel_names(
                "void <unnamed>::bmm_optimized_kernel<",
                ["bmm_optimized_kernel"],
            ),
            ["bmm_optimized_kernel"],
        )

    def test_unlisted_measured_name_is_returned_as_is(self):
        self.assertEqual(
            detail_kernel_names("void <unnamed>::x<", ["other_kernel"]),
            ["x"],
        )

    def test_exact_measured_name_wins_over_a_prefix(self):
        self.assertEqual(
            detail_kernel_names(
                "<unnamed>::argmax_kernel_scalar",
                ["argmax_kernel", "argmax", "argmax_kernel_scalar"],
            ),
            ["argmax_kernel_scalar"],
        )

    def test_empty_source_list_keeps_the_measured_name(self):
        self.assertEqual(
            detail_kernel_names("<unnamed>::x", []), ["x"]
        )
        self.assertIsNone(detail_kernel_names("<unnamed>::", []))


class DetailFilterCandidateTests(unittest.TestCase):
    def test_051_real_duration_key_is_the_first_candidate(self):
        key = "void <unnamed>::argmax_kernel_scalar<4, 256>"
        candidates = detail_filter_candidates(
            key,
            ["argmax_kernel", "argmax_kernel_scalar"],
            {key: 1.0},
        )
        self.assertEqual(candidates[0], ["argmax_kernel_scalar"])
        self.assertNotEqual(candidates[0], ["argmax_kernel"])

    def test_086_real_duration_key_is_the_first_candidate(self):
        key = "<unnamed>::dsconv2d_086_depthwise_kernel_vec4"
        candidates = detail_filter_candidates(
            key,
            ["dsconv2d_086_depthwise_kernel_vec4"],
            {key: 1.0},
        )
        self.assertEqual(
            candidates[0], ["dsconv2d_086_depthwise_kernel_vec4"]
        )

    def test_016_cutlass_falls_back_from_kernel_to_regex(self):
        key = "void Kernel<Gemm<MmaMultistage<...>>>(Params)"
        candidates = detail_filter_candidates(
            key,
            ["Kernel", "matmul_transposed_a_kernel"],
            {key: 0.7, "void matmul_transposed_a_kernel": 0.3},
        )
        self.assertEqual(candidates[0], ["Kernel"])
        # The source mapping is Kernel too, so it collapses into the first
        # candidate; the next fallback is the shared duration keys as one
        # regex.
        self.assertEqual(
            detail_kernel_names(key, ["Kernel"]), ["Kernel"]
        )
        self.assertEqual(
            candidates[-1], ["Kernel", "matmul_transposed_a_kernel"]
        )
        self.assertTrue(
            KernelProfiler._kernel_filter(candidates[-1]).startswith(
                "-k 'regex:"
            )
        )

    def test_all_key_regex_keeps_only_kernels_above_one_percent(self):
        key = "void top_kernel"
        candidates = detail_filter_candidates(
            key,
            [],
            {
                key: 0.98,
                "void mid_kernel": 0.015,
                "void tiny_kernel": 0.005,
            },
        )
        self.assertEqual(
            candidates[-1], ["top_kernel", "mid_kernel"]
        )

    def test_all_key_regex_falls_back_to_the_top_three(self):
        candidates = detail_filter_candidates(
            "void top_kernel",
            [],
            {
                "void top_kernel": 0.998,
                "void tiny_a": 0.001,
                "void tiny_b": 0.001,
                "void tiny_c": 0.0,
            },
        )
        self.assertEqual(
            candidates[-1], ["top_kernel", "tiny_a", "tiny_b"]
        )


class DeterministicNcuFailureTests(unittest.TestCase):
    def test_matches_the_known_deterministic_texts(self):
        self.assertTrue(
            is_deterministic_ncu_failure(
                "NCU profiled no kernels for step.cu\n"
                "Available Kernels:\n1. distribution_elementwise_kernel"
            )
        )
        self.assertTrue(
            is_deterministic_ncu_failure(
                "failed to parse NCU duration CSV for step.cu: "
                "Marker string not found"
            )
        )
        self.assertTrue(
            is_deterministic_ncu_failure(
                "failed to parse NCU details CSV for step.cu: "
                "Marker string not found"
            )
        )

    def test_transient_texts_are_not_deterministic(self):
        for message in (
            "NCU duration probe failed for step.cu: timeout",
            "NCU detail command failed for step.cu: LaunchFailed",
            "NCU detail command failed for step.cu: timed out",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_deterministic_ncu_failure(message))


class MeasureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_kernel_route(self):
        profiler = FakeProfiler({"k": 0.9})
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code="__global__ void k() {}\n",
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(result.route, Route.KERNEL)
        self.assertEqual(result.top_kernel, "k")
        self.assertAlmostEqual(result.share, 0.1)
        self.assertEqual(result.ncu_summary, "NCU")
        self.assertEqual(profiler.detail_calls, [["k"]])

    async def test_launcher_route(self):
        profiler = FakeProfiler({"k": 0.5})
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code="code",
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(result.route, Route.LAUNCHER)
        self.assertEqual(result.ncu_summary, "")
        self.assertEqual(profiler.detail_calls, [])

    async def test_low_coverage_profiles_top_two(self):
        profiler = FakeProfiler({"k1": 0.5, "k2": 0.4})
        code = (
            "__global__ void k1() {}\n"
            "__global__ void k2() {}\n"
        )
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=code,
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(result.route, Route.KERNEL)
        self.assertEqual(result.ncu_kernels, ("k1", "k2"))
        self.assertEqual(
            result.ncu_summary.count("NCU PROFILE — KERNEL"), 2
        )
        self.assertEqual(profiler.detail_calls, [["k1"], ["k2"]])
        self.assertIn("kernel duration split", result.evidence)

    async def test_force_kernel_collects_detail(self):
        profiler = FakeProfiler({"k": 0.5})
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code="__global__ void k() {}\n",
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
                force_kernel=True,
            )
        self.assertEqual(result.route, Route.KERNEL)
        self.assertEqual(result.ncu_summary, "NCU")
        self.assertEqual(profiler.detail_calls, [["k"]])

    async def test_probe_failure_raises(self):
        profiler = FakeProfiler({})
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            with self.assertRaises(NcuError):
                await measure_and_route(
                    current_code="__global__ void k() {}\n",
                    current_e2e=1.0,
                    folder=self.folder,
                    driver_path=Path("driver.cpp"),
                    ncu_driver_path=None,
                    gpu_sm="sm_86",
                    profiler=profiler,
                    logger=DummyLogger(),
                )

    async def test_detail_failure_raises(self):
        profiler = FakeProfiler({"k": 0.9}, fail_detail=True)
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            with self.assertRaises(NcuError):
                await measure_and_route(
                    current_code="__global__ void k() {}\n",
                    current_e2e=1.0,
                    folder=self.folder,
                    driver_path=Path("driver.cpp"),
                    ncu_driver_path=None,
                    gpu_sm="sm_86",
                    profiler=profiler,
                    logger=DummyLogger(),
                )

    async def test_all_detail_candidates_failing_keeps_the_step_alive(self):
        key = "void <unnamed>::argmax_kernel_scalar<4, 256>"
        profiler = FakeProfiler(
            {key: 0.9, "void other_kernel": 0.1},
            detail_error=NcuError(
                "NCU profiled no kernels for step.cu\n"
                "stdout:\n==WARNING== No kernels were profiled.\n"
                "Available Kernels:\n"
                "1. distribution_elementwise_grid_stride_kernel"
            ),
        )
        profiler.last_kernel_names = ["argmax_kernel"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code="__global__ void argmax_kernel() {}\n",
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        self.assertEqual(result.route, Route.KERNEL)
        self.assertEqual(result.ncu_summary, "")
        self.assertEqual(result.ncu_kernels, ())
        self.assertEqual(
            profiler.detail_calls,
            [
                ["argmax_kernel_scalar"],
                ["argmax_kernel_scalar", "other_kernel"],
            ],
        )
        warning = "\n".join(logger.warnings)
        self.assertIn(key, warning)
        self.assertIn("tried -k candidates", warning)
        self.assertIn("Available Kernels", warning)
        self.assertIn("top-1 kernel", result.evidence)
        self.assertIn(
            "- NCU detail: unavailable "
            "(kernel name filter matched nothing)",
            result.evidence,
        )
        self.assertEqual(result.top_kernel, key)
        self.assertIn(f"- top-1 kernel: {key} (", result.evidence)

    async def test_top2_is_tried_after_top1_detail_fails(self):
        profiler = FakeProfiler(
            {"k1": 0.5, "k2": 0.4},
            fail_filters=[["k1"], ["k1", "k2"]],
        )
        profiler.last_kernel_names = ["k1", "k2"]
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1() {}\n"
                    "__global__ void k2() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(
            profiler.detail_calls,
            [["k1"], ["k1", "k2"], ["k2"]],
        )
        self.assertEqual(result.ncu_kernels, ("k2",))
        self.assertEqual(result.ncu_summary, "NCU")

    async def test_transient_detail_failure_still_raises(self):
        profiler = FakeProfiler(
            {"k": 0.9},
            detail_error=NcuError(
                "NCU detail command failed for step.cu: TimeoutError: "
                "the NCU detail pass timed out"
            ),
        )
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            with self.assertRaises(NcuError):
                await measure_and_route(
                    current_code="__global__ void k() {}\n",
                    current_e2e=1.0,
                    folder=self.folder,
                    driver_path=Path("driver.cpp"),
                    ncu_driver_path=None,
                    gpu_sm="sm_86",
                    profiler=profiler,
                    logger=DummyLogger(),
                )

    async def test_detail_log_line_reports_key_filter_and_matched(self):
        key = "<unnamed>::dsconv2d_086_depthwise_kernel_vec4"
        profiler = FakeProfiler({key: 0.9}, matched=[key])
        profiler.last_kernel_names = ["dsconv2d_086_depthwise_kernel_vec4"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            await measure_and_route(
                current_code=(
                    "__global__ void dsconv2d_086_depthwise_kernel_vec4() "
                    "{}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        self.assertIn(
            "NCU detail: key="
            "'<unnamed>::dsconv2d_086_depthwise_kernel_vec4'"
            " -> -k dsconv2d_086_depthwise_kernel_vec4"
            " -> matched <unnamed>::dsconv2d_086_depthwise_kernel_vec4",
            logger.infos,
        )

    async def test_header_and_kernels_use_the_matched_name(self):
        profiler = FakeProfiler(
            {"<unnamed>::k1_impl": 0.5, "<unnamed>::k2_impl": 0.4},
            matched_calls=[
                ["<unnamed>::k1_impl"],
                ["<unnamed>::k2_impl"],
            ],
        )
        profiler.last_kernel_names = ["k1_impl", "k2_impl"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1_impl() {}\n"
                    "__global__ void k2_impl() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        self.assertEqual(
            result.ncu_kernels,
            ("<unnamed>::k1_impl", "<unnamed>::k2_impl"),
        )
        self.assertIn(
            "NCU PROFILE — KERNEL 1: <unnamed>::k1_impl",
            result.ncu_summary,
        )
        self.assertIn(
            "NCU PROFILE — KERNEL 2: <unnamed>::k2_impl",
            result.ncu_summary,
        )
        matches = [
            line for line in logger.infos if line.startswith("NCU detail:")
        ]
        self.assertTrue(
            any(
                line.endswith("-> matched <unnamed>::k1_impl")
                for line in matches
            )
        )
        self.assertTrue(
            any(
                line.endswith("-> matched <unnamed>::k2_impl")
                for line in matches
            )
        )

    async def test_multi_kernel_collection_keeps_only_the_primary(self):
        profiler = FakeProfiler(
            {"<unnamed>::k1_impl": 0.5, "<unnamed>::k2_impl": 0.4},
            matched_calls=[
                ["<unnamed>::k1_impl", "<unnamed>::k1_extra"],
                ["<unnamed>::k2_impl"],
            ],
        )
        profiler.last_kernel_names = ["k1_impl", "k2_impl"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1_impl() {}\n"
                    "__global__ void k2_impl() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        self.assertEqual(
            result.ncu_kernels,
            ("<unnamed>::k1_impl", "<unnamed>::k2_impl"),
        )
        self.assertIn(
            "NCU PROFILE — KERNEL 1: <unnamed>::k1_impl",
            result.ncu_summary,
        )
        self.assertTrue(
            any(
                "also collected <unnamed>::k1_extra" in line
                for line in logger.infos
            )
        )

    async def test_collected_secondary_kernel_is_still_skipped(self):
        profiler = FakeProfiler(
            {"<unnamed>::k1": 0.5, "<unnamed>::k1_extra": 0.4},
            matched_calls=[
                ["<unnamed>::k1", "<unnamed>::k1_extra"],
            ],
        )
        profiler.last_kernel_names = ["k1", "k1_extra"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1() {}\n"
                    "__global__ void k1_extra() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        # k1_extra was collected during k1's pass and is rank 2's only
        # candidate; the dedupe set must skip it even though ncu_kernels
        # holds only the primary k1.
        self.assertEqual(profiler.detail_calls, [["k1"]])
        self.assertEqual(result.ncu_kernels, ("<unnamed>::k1",))
        self.assertTrue(
            any(
                "also collected <unnamed>::k1_extra" in line
                for line in logger.infos
            )
        )

    async def test_kernel_share_uses_the_actual_matched_kernel(self):
        profiler = FakeProfiler(
            {
                "<unnamed>::k1": 0.5,
                "<unnamed>::k2": 0.4,
                "<unnamed>::k2_impl": 0.25,
                "void k2_impl<float>": 0.25,
            },
            matched_calls=[
                ["<unnamed>::k1"],
                ["<unnamed>::k2_impl", "<unnamed>::k2_extra"],
            ],
        )
        profiler.last_kernel_names = ["k1", "k2"]
        logger = CapturingLogger()
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1() {}\n"
                    "__global__ void k2() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=logger,
            )
        self.assertEqual(profiler.detail_calls, [["k1"], ["k2"]])
        self.assertEqual(
            result.ncu_kernels,
            ("<unnamed>::k1", "<unnamed>::k2_impl"),
        )
        # k2_impl's cleaned-name total is 0.50/1.40 = 35.7%; the requested
        # key k2 alone is 0.40/1.40 = 28.6%.
        self.assertIn(
            "NCU PROFILE — KERNEL 2: <unnamed>::k2_impl "
            "(35.7% of kernel time)",
            result.ncu_summary,
        )
        self.assertTrue(
            any(
                "also collected <unnamed>::k2_extra" in line
                for line in logger.infos
            )
        )

    async def test_regex_primary_is_used_consistently(self):
        profiler = FakeProfiler(
            {
                "<unnamed>::a": 0.5,
                "<unnamed>::b": 0.3,
                "<unnamed>::c": 0.2,
            },
            matched_calls=[
                ["void c<float>", "<unnamed>::a"],
                ["<unnamed>::b"],
            ],
            fail_filters=[["a"]],
        )
        profiler.last_kernel_names = ["a", "b", "c"]
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void a() {}\n"
                    "__global__ void b() {}\n"
                    "__global__ void c() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(
            profiler.detail_calls,
            [["a"], ["a", "b", "c"], ["b"]],
        )
        # The regex pass matched c as the primary; top_kernel, the first
        # profile header, and evidence must all name c, and the duration
        # lookup must not index durations with the matched name.
        self.assertEqual(result.top_kernel, "void c<float>")
        self.assertIn(
            "NCU PROFILE — KERNEL 1: void c<float> "
            "(20.0% of kernel time)",
            result.ncu_summary,
        )
        self.assertIn(
            "- top-1 kernel (duration): <unnamed>::a "
            "(0.500000 ms, 50.0% of kernel time)",
            result.evidence,
        )
        self.assertIn(
            "- profiled kernel (detail): void c<float> "
            "(0.200000 ms, 20.0% of kernel time)",
            result.evidence,
        )

    async def test_secondary_rank_profile_is_not_labelled_top1(self):
        profiler = FakeProfiler(
            {"<unnamed>::a": 0.5, "<unnamed>::b": 0.4},
            matched_calls=[["<unnamed>::b"]],
            fail_filters=[["a"], ["a", "b"]],
        )
        profiler.last_kernel_names = ["a", "b"]
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void a() {}\n"
                    "__global__ void b() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        self.assertEqual(
            profiler.detail_calls,
            [["a"], ["a", "b"], ["b"]],
        )
        self.assertEqual(result.top_kernel, "<unnamed>::b")
        self.assertIn(
            "- top-1 kernel (duration): <unnamed>::a "
            "(0.500000 ms, 55.6% of kernel time)",
            result.evidence,
        )
        self.assertIn(
            "- profiled kernel (detail): <unnamed>::b "
            "(0.400000 ms, 44.4% of kernel time)",
            result.evidence,
        )
        self.assertNotIn("- top-1 kernel: ", result.evidence)

    async def test_regex_candidate_with_a_profiled_kernel_is_skipped(self):
        profiler = FakeProfiler(
            {"<unnamed>::k1_impl": 0.5, "<unnamed>::k2_impl": 0.4},
            matched_calls=[["<unnamed>::k1_impl"]],
            fail_filters=[["k2_impl"]],
        )
        profiler.last_kernel_names = ["k1_impl", "k2_impl"]
        with patch(
            "src.agents.selection.compile_cu",
            new=AsyncMock(return_value="/tmp/bin"),
        ):
            result = await measure_and_route(
                current_code=(
                    "__global__ void k1_impl() {}\n"
                    "__global__ void k2_impl() {}\n"
                ),
                current_e2e=1.0,
                folder=self.folder,
                driver_path=Path("driver.cpp"),
                ncu_driver_path=None,
                gpu_sm="sm_86",
                profiler=profiler,
                logger=DummyLogger(),
            )
        # The all-key regex candidate ["k1_impl", "k2_impl"] contains the
        # already profiled k1_impl, so it must not be sent to NCU again.
        self.assertEqual(
            profiler.detail_calls, [["k1_impl"], ["k2_impl"]]
        )
        self.assertEqual(result.ncu_kernels, ("<unnamed>::k1_impl",))


class DiagnoseTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_kernel_diagnosis(self):
        chat = FakeChat(
            [
                "SELECTED_BOTTLENECK: memory_bandwidth_saturated\n"
                "OPERATOR_TYPE: GEMM\n"
                "REASON: DRAM bound"
            ]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.bottleneck, "memory_bandwidth_saturated")
        self.assertEqual(result.operator_type, "gemm")

    async def test_missing_detail_is_warned_not_fatal(self):
        chat = FakeChat(
            [
                "SELECTED_BOTTLENECK: memory_bandwidth_saturated\n"
                "OPERATOR_TYPE: GEMM\n"
                "REASON: DRAM bound"
            ]
        )
        logger = CapturingLogger()
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=replace(
                measurement(),
                ncu_summary="",
                evidence="- Route: kernel\n- e2e: 1.0 ms\n",
            ),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=logger,
        )
        self.assertEqual(result.bottleneck, "memory_bandwidth_saturated")
        self.assertIn("- NCU detail: unavailable", chat.prompts[0])
        self.assertTrue(
            any(
                "NCU detail is unavailable" in line
                for line in logger.warnings
            )
        )

    async def test_kernel_diagnosis_injects_the_lane_check(self):
        chat = FakeChat(
            [
                "SELECTED_BOTTLENECK: compute_throughput_saturated\n"
                "OPERATOR_TYPE: GEMM\n"
                "REASON: tensor pipe idle"
            ]
        )
        await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=replace(
                measurement(), ncu_summary=FP32_LANE_SUMMARY
            ),
            code="code",
            driver_code=(
                "void f(){ at::matmul(a, b); "
                "torch::TensorOptions().dtype(torch::kFloat32); }"
            ),
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        prompt = chat.prompts[0]
        self.assertIn("PROFILER DIGEST:", prompt)
        self.assertIn("TF32", prompt)
        self.assertIn("lane change", prompt)

    async def test_kernel_diagnosis_selects_target_kernel(self):
        chat = FakeChat(
            [
                "TARGET_KERNEL: k2\n"
                "SELECTED_BOTTLENECK: memory_bandwidth_saturated\n"
                "OPERATOR_TYPE: GEMM\n"
                "REASON: k2 has the clearer signal"
            ]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=replace(
                measurement(), ncu_kernels=("k1", "k2")
            ),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.target_kernel, "k2")
        self.assertEqual(result.bottleneck, "memory_bandwidth_saturated")

    async def test_empty_answer_is_a_logged_fallback(self):
        chat = FakeChat([""])
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.fallback, "no LLM answer")
        # The deterministic first category is still usable.
        self.assertEqual(
            result.bottleneck,
            self.kb.bottlenecks_for_route(Route.KERNEL)[0].name,
        )
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "diagnose_llm")

    async def test_markdown_decorated_diagnosis_is_parsed(self):
        chat = FakeChat(
            [
                "- **SELECTED_BOTTLENECK**: memory_bandwidth_saturated\n"
                "**REASON**: DRAM bound"
            ]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.bottleneck, "memory_bandwidth_saturated")
        self.assertEqual(result.fallback, "")

    async def test_unknown_falls_back_to_first(self):
        reply = "SELECTED_BOTTLENECK: not_a_category\nREASON: x"
        chat = FakeChat([reply])
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.bottleneck, "high_level_inefficiency")
        self.assertEqual(result.fallback, "unparsed answer")
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "diagnose_llm")
        raw = (self.folder / event["raw_path"]).read_text(encoding="utf-8")
        self.assertEqual(raw, reply)

    async def test_unknown_proposal_is_saved_then_falls_back(self):
        chat = FakeChat(
            [
                "PROPOSED_BOTTLENECK: my_bottleneck\n"
                "PROPOSAL_REASON: new pattern"
            ]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.bottleneck, "high_level_inefficiency")
        self.assertTrue(
            (self.folder / "proposals" / "bottlenecks.jsonl").exists()
        )

    async def test_launcher_diagnosis(self):
        chat = FakeChat(
            ["BOTTLENECK: api_overhead_dominant\nOPERATOR: elementwise"]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(Route.LAUNCHER),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(result.bottleneck, "api_overhead_dominant")

    async def test_launcher_no_bottleneck_returns_sentinel(self):
        chat = FakeChat(
            [
                "BOTTLENECK: no_launcher_bottleneck\n"
                "OPERATOR: elementwise\n"
                "REASON: fixed harness overhead"
            ]
        )
        result = await diagnose(
            kb=self.kb,
            chat=chat,
            measurement=measurement(Route.LAUNCHER),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(chat.calls, ["diagnose"])
        self.assertEqual(result.route, Route.LAUNCHER)
        self.assertEqual(result.bottleneck, NO_LAUNCHER_BOTTLENECK)


class ChooseTechniqueTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_single_technique(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: cheaper"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(choice.name, "algorithmic_changes")
        self.assertEqual(choice.kind, "single")
        self.assertIn("Implementation Notes", choice.generation_excerpt)

    async def test_family_playbook_reaches_the_technique_prompt(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: scan"]
        )
        await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            family="scan",
        )
        self.assertIn("OPERATOR FAMILY PLAYBOOK", chat.prompts[0])
        self.assertIn("Prefix scans", chat.prompts[0])

    async def test_empty_answer_falls_back_and_is_marked(self):
        chat = FakeChat([""])
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertIsNotNone(choice)
        self.assertEqual(choice.fallback, "no LLM answer")
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "technique_llm")

    async def test_previous_technique_is_still_selectable(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: rework"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=2,
            logger=DummyLogger(),
            previous_technique="algorithmic_changes",
        )
        self.assertEqual(choice.name, "algorithmic_changes")
        self.assertIn(
            "re-selecting `algorithmic_changes` is allowed",
            chat.prompts[0],
        )

    async def test_combination(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: contiguous_tensor_reduction\nREASON: reduce"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis("memory_bandwidth_saturated"),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(choice.name, "contiguous_tensor_reduction")
        self.assertEqual(choice.kind, "combination")

    async def test_unknown_falls_back_to_first(self):
        reply = "SELECTED_OPTIMIZATION: nope\nREASON: x"
        chat = FakeChat([reply])
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(choice.name, "algorithmic_changes")
        self.assertEqual(choice.fallback, "unparsed answer")
        event = json.loads(
            (self.folder / "error_events.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(event["stage"], "technique_llm")
        raw = (self.folder / event["raw_path"]).read_text(encoding="utf-8")
        self.assertEqual(raw, reply)

    async def test_tried_entry_is_still_offered_and_accepted(self):
        """An entry tried on this code version is reported, not removed."""
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: again"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=3,
            logger=DummyLogger(),
            tried_on_version={"algorithmic_changes", "stream_compaction"},
        )
        self.assertEqual(choice.name, "algorithmic_changes")
        self.assertIn("  - algorithmic_changes:", chat.prompts[0])
        self.assertIn("  - stream_compaction:", chat.prompts[0])
        self.assertIn("tried on this code version", chat.prompts[0])

    async def test_architecture_filter_hides_unusable_entries(self):
        chat = FakeChat(["SELECTED_OPTIMIZATION: wgmma_async\nREASON: hopper"])
        prompts = []
        original = chat.complete

        async def spy(prompt, **kwargs):
            prompts.append(prompt)
            return await original(prompt, **kwargs)

        chat.complete = spy
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis("compute_throughput_saturated"),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            gpu_sm="sm_86",
        )
        # wgmma needs sm_90a: neither listed nor accepted on an A40
        self.assertNotEqual(choice.name, "wgmma_async")
        self.assertNotIn("  - wgmma_async:", prompts[0])
        self.assertNotIn("sm90_gemm_tma_warpspecialized", prompts[0])
        self.assertIn("  - tensor_core_utilization:", prompts[0])

    async def test_tried_entry_remains_selectable(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: retry"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=5,
            logger=DummyLogger(),
            history={"algorithmic_changes": (2, 0, 2)},
        )
        # The entry stays selectable despite its failures.
        self.assertEqual(choice.name, "algorithmic_changes")

    async def test_failure_notes_are_forwarded_to_the_technique_prompt(self):
        chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: retry"]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            failure_notes="- step 1: COMPILATION ERROR: boom",
        )
        self.assertEqual(choice.name, "algorithmic_changes")
        self.assertIn("PAST ATTEMPT FAILURES ON THIS OPERATOR:", chat.prompts[0])
        self.assertIn("COMPILATION ERROR: boom", chat.prompts[0])

        clean_chat = FakeChat(
            ["SELECTED_OPTIMIZATION: algorithmic_changes\nREASON: retry"]
        )
        await choose_technique(
            kb=self.kb,
            chat=clean_chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertNotIn(
            "PAST ATTEMPT FAILURES ON THIS OPERATOR", clean_chat.prompts[0]
        )

    def test_menu_entries_returns_every_entry_for_the_gpu(self):
        from src.agents import selection

        bottleneck = "high_level_inefficiency"
        techniques, combinations = selection.menu_entries(
            self.kb, bottleneck, "sm_86"
        )
        expected_techniques = list(
            dict.fromkeys(
                t.name
                for t in self.kb.techniques_for(bottleneck, "sm_86")
            )
        )
        self.assertEqual(
            [t.name for t in techniques], expected_techniques
        )
        self.assertEqual(
            [c.name for c in combinations],
            [
                c.name
                for c in self.kb.combinations_for(bottleneck, "sm_86")
            ],
        )
        # Usage history is not an input: a committed entry and one that failed
        # ten implementations both stay in the list.
        self.assertIn("algorithmic_changes", expected_techniques)
        self.assertIn("fused_operations", expected_techniques)

    async def test_proposal_is_saved(self):
        chat = FakeChat(
            [
                "PROPOSED_STRATEGY: my_idea\n"
                "PROPOSED_STRATEGY_DESCRIPTION: do the thing"
            ]
        )
        choice = await choose_technique(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            code="code",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            model="m",
        )
        self.assertEqual(choice.kind, "single")
        self.assertTrue(
            (self.folder / "proposals" / "strategies.jsonl").exists()
        )


class GenerateTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_code_fence(self):
        generated = "void launch_gpu_implementation() {}\n"
        chat = FakeChat([f"```cuda\n{generated}```"])
        code = await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            choice=TechniqueChoice(
                "algorithmic_changes", "single", "", "do it"
            ),
            code="old",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(code, generated)
        self.assertEqual(chat.calls, ["generate"])
        self.assertEqual(chat.steps, [(1, "generate", None)])

    async def test_verification_warning_reaches_the_generation_prompt(self):
        chat = FakeChat(
            ["```cuda\nvoid launch_gpu_implementation() {}\n```"]
        )
        await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            choice=TechniqueChoice(
                "algorithmic_changes", "single", "", "do it"
            ),
            code="old",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
            verification_warning="VERIFICATION WARNING: unverified operator",
        )
        self.assertIn(
            "VERIFICATION WARNING: unverified operator", chat.prompts[0]
        )

    async def test_no_warning_when_verification_is_sound(self):
        chat = FakeChat(
            ["```cuda\nvoid launch_gpu_implementation() {}\n```"]
        )
        await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            choice=TechniqueChoice(
                "algorithmic_changes", "single", "", "do it"
            ),
            code="old",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertNotIn("VERIFICATION WARNING", chat.prompts[0])

    async def test_empty_answer_raises_a_tagged_no_response(self):
        chat = FakeChat([""])
        with self.assertRaises(NoResponseError) as ctx:
            await generate(
                kb=self.kb,
                chat=chat,
                diagnosis=diagnosis(),
                measurement=measurement(),
                choice=TechniqueChoice(
                    "algorithmic_changes", "single", "", "do it"
                ),
                code="old",
                driver_code="driver",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                logger=DummyLogger(),
            )
        self.assertEqual(
            getattr(ctx.exception, "kb_stop", ""), "empty-response"
        )

    async def test_one_format_retry(self):
        generated = "void launch_gpu_implementation() { } // y\n"
        chat = FakeChat(["no code", f"```cuda\n{generated}```"])
        code = await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            choice=TechniqueChoice(
                "algorithmic_changes", "single", "", "do it"
            ),
            code="old",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(code, generated)
        self.assertEqual(chat.calls, ["generate", "reformat"])
        self.assertEqual(
            chat.steps,
            [(1, "generate", None), (1, "reformat", None)],
        )

    async def test_outside_text_triggers_one_format_retry(self):
        generated = "void launch_gpu_implementation() {}\n"
        dirty = f"Here it is:\n```cuda\n{generated}```\nDone."
        chat = FakeChat([dirty, f"```cuda\n{generated}```"])
        code = await generate(
            kb=self.kb,
            chat=chat,
            diagnosis=diagnosis(),
            measurement=measurement(),
            choice=TechniqueChoice(
                "algorithmic_changes", "single", "", "do it"
            ),
            code="old",
            driver_code="driver",
            gpu_info="gpu",
            folder=self.folder,
            step=1,
            logger=DummyLogger(),
        )
        self.assertEqual(code, generated)
        self.assertEqual(chat.calls, ["generate", "reformat"])
        self.assertIn("FORMAT PROBLEM:", chat.prompts[1])
        self.assertIn(
            "characters outside the code block", chat.format_issues[1]
        )

    async def test_outside_text_after_retry_is_rejected(self):
        generated = "void launch_gpu_implementation() {}\n"
        dirty = f"Here it is:\n```cuda\n{generated}```\nDone."
        chat = FakeChat([dirty, dirty])
        with self.assertRaises(FeedbackError):
            await generate(
                kb=self.kb,
                chat=chat,
                diagnosis=diagnosis(),
                measurement=measurement(),
                choice=TechniqueChoice(
                    "algorithmic_changes", "single", "", "do it"
                ),
                code="old",
                driver_code="driver",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                logger=DummyLogger(),
            )
        self.assertEqual(chat.calls, ["generate", "reformat"])


class FakeEvaluator:
    def __init__(self, fail_times=0, e2e=0.8, same_error=False):
        self.fail_times = fail_times
        self.e2e = e2e
        self.same_error = same_error
        self.calls = 0
        self.last_e2e_ms = 1.0

    async def compile_and_validate(self, path):
        self.calls += 1
        if self.calls <= self.fail_times:
            # A real repair loop makes progress: each attempt fails differently
            # unless the test asks for a stuck candidate.
            suffix = "" if self.same_error else f" {self.calls}"
            raise CompileError(f"error: bad thing{suffix}")
        self.last_e2e_ms = self.e2e
        return "/tmp/bin"


class RepairTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_succeeds_after_repair(self):
        chat = FakeChat(["```cuda\nfixed;\n```"])
        evaluator = FakeEvaluator(fail_times=1, e2e=0.8)
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            validation = await repair_until_valid(
                evaluator=evaluator,
                chat=chat,
                kb=self.kb,
                driver_path=Path("driver.cpp"),
                gpu_sm="sm_86",
                code="broken",
                driver_code="driver",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                bottleneck="b",
                technique="t",
                logger=DummyLogger(),
                max_attempts=3,
            )
        self.assertEqual(validation.e2e_ms, 0.8)
        self.assertEqual(validation.attempt, 2)
        self.assertEqual(chat.steps, [(1, "repair", 1)])
        lines = (
            self.folder / "optimization_log.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        entry = json.loads(lines[0])
        # No repair call has happened yet when the first validation fails.
        self.assertEqual(entry["retry"], 0)
        self.assertEqual(entry["retry_max"], 2)
        self.assertFalse(entry["success"])

        checks = [
            json.loads(line)
            for line in (self.folder / "check_stats.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(
            [(check["stage"], check["success"]) for check in checks],
            [
                ("lint", True),
                ("evaluate", False),
                ("lint", True),
                ("evaluate", True),
            ],
        )
        self.assertEqual(checks[1]["error_type"], "compile")

        errors = [
            json.loads(line)
            for line in (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["stage"], "evaluate")
        self.assertEqual(errors[0]["error_kind"], "compile")
        self.assertEqual(errors[0]["attempt"], 1)
        for key in ("raw_path", "report_path", "code_path"):
            self.assertTrue((self.folder / errors[0][key]).exists())

    async def test_narrow_float_candidate_is_rejected_before_compiling(self):
        """An fp16 split on an fp32 harness goes to repair without a GPU run."""
        fp32_driver = (
            "void launch_gpu_implementation(void* o, void* a, int64_t n);\n"
            "auto t = torch::randn({8}, "
            "torch::TensorOptions().dtype(torch::kFloat32));\n"
        )
        chat = FakeChat(["```cuda\nfloat acc = a * b;\n```"])
        evaluator = FakeEvaluator(fail_times=0, e2e=0.7)
        lint = AsyncMock()
        with patch("src.agents.selection.lint_cu", new=lint):
            validation = await repair_until_valid(
                evaluator=evaluator,
                chat=chat,
                kb=self.kb,
                driver_path=Path("driver.cpp"),
                gpu_sm="sm_86",
                code="__half h = __float2half_rn(x);\n",
                driver_code=fp32_driver,
                gpu_info="gpu",
                folder=self.folder,
                step=3,
                bottleneck="compute_throughput_saturated",
                technique="tensor_core_utilization",
                logger=DummyLogger(),
            )
        # the first candidate never reached lint or the evaluator
        self.assertEqual(lint.await_count, 1)
        self.assertEqual(evaluator.calls, 1)
        self.assertEqual(validation.attempt, 2)
        self.assertEqual(validation.code, "float acc = a * b;\n")
        self.assertTrue(validation.first_error.startswith("contract:"))
        errors = [
            json.loads(line)
            for line in (self.folder / "error_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(errors[0]["stage"], "contract")
        self.assertEqual(errors[0]["error_kind"], "contract")
        prompt = (self.folder / "errors" / errors[0]["report_path"].split("/")[-1])
        self.assertIn(
            "narrower floating-point constructs",
            prompt.read_text(encoding="utf-8"),
        )

    async def test_default_budget_allows_ten_repairs(self):
        chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        evaluator = FakeEvaluator(fail_times=11)
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            with self.assertRaises(CompileError):
                await repair_until_valid(
                    evaluator=evaluator,
                    chat=chat,
                    kb=self.kb,
                    driver_path=Path("driver.cpp"),
                    gpu_sm="sm_86",
                    code="broken",
                    driver_code="driver",
                    gpu_info="gpu",
                    folder=self.folder,
                    step=1,
                    bottleneck="b",
                    technique="t",
                    logger=DummyLogger(),
                )
        self.assertEqual(evaluator.calls, 11)
        self.assertEqual(len(chat.calls), 10)

    async def test_repeated_identical_error_stops_early(self):
        chat = FakeChat(["```cuda\nfixed;\n```"] * 10)
        evaluator = FakeEvaluator(fail_times=11, same_error=True)
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            with self.assertRaises(CompileError):
                await repair_until_valid(
                    evaluator=evaluator,
                    chat=chat,
                    kb=self.kb,
                    driver_path=Path("driver.cpp"),
                    gpu_sm="sm_86",
                    code="broken",
                    driver_code="driver",
                    gpu_info="gpu",
                    folder=self.folder,
                    step=1,
                    bottleneck="b",
                    technique="t",
                    logger=DummyLogger(),
                )
        # first failure + two identical repeats, then the loop gives up
        self.assertEqual(evaluator.calls, 3)
        self.assertEqual(len(chat.calls), 2)

    async def _fail_until_stop(self, evaluator, chat=None):
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            with self.assertRaises(Exception) as ctx:
                await repair_until_valid(
                    evaluator=evaluator,
                    chat=chat or FakeChat(["```cuda\nfixed;\n```"] * 10),
                    kb=self.kb,
                    driver_path=Path("driver.cpp"),
                    gpu_sm="sm_86",
                    code="broken",
                    driver_code="driver",
                    gpu_info="gpu",
                    folder=self.folder,
                    step=1,
                    bottleneck="b",
                    technique="t",
                    logger=DummyLogger(),
                )
        return ctx.exception

    async def test_budget_exhaustion_is_tagged_with_the_attempt_count(self):
        exc = await self._fail_until_stop(FakeEvaluator(fail_times=11, same_error=False))
        self.assertEqual(exc.kb_stop, "budget")
        self.assertEqual(exc.kb_attempts, 11)
        self.assertIn("11 attempts", repair_stop_text(exc))
        self.assertIn("repair budget was used up", repair_stop_text(exc))

    async def test_repeated_error_is_tagged_as_such(self):
        exc = await self._fail_until_stop(FakeEvaluator(fail_times=11, same_error=True))
        self.assertEqual(exc.kb_stop, "repeated-error")
        self.assertEqual(exc.kb_attempts, 3)
        self.assertIn("3 attempts", repair_stop_text(exc))
        self.assertIn("same error", repair_stop_text(exc))

    async def test_repair_reply_without_a_code_block_is_tagged(self):
        exc = await self._fail_until_stop(
            FakeEvaluator(fail_times=1),
            chat=FakeChat(["no code block here", "still no code"]),
        )
        self.assertEqual(exc.kb_stop, "parse-error")
        self.assertIn("no code block", repair_stop_text(exc))

    async def test_repair_outside_text_triggers_a_repair_retry(self):
        clean = "```cuda\nfixed;\n```"
        dirty = f"Here it is:\n{clean}\nDone."
        chat = FakeChat([dirty, clean])
        evaluator = FakeEvaluator(fail_times=1, e2e=0.8)
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            validation = await repair_until_valid(
                evaluator=evaluator,
                chat=chat,
                kb=self.kb,
                driver_path=Path("driver.cpp"),
                gpu_sm="sm_86",
                code="broken",
                driver_code="driver",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                bottleneck="b",
                technique="t",
                logger=DummyLogger(),
                max_attempts=4,
            )
        self.assertEqual(validation.e2e_ms, 0.8)
        self.assertEqual(validation.attempt, 2)
        self.assertEqual(
            chat.steps, [(1, "repair", 1), (1, "reformat", 1)]
        )

    def test_generation_phase_text_does_not_claim_repairs(self):
        text = repair_stop_text(Exception("boom"), phase="generate")
        self.assertIn("generation failed", text)
        self.assertNotIn("attempt", text)
        self.assertNotIn("budget", text)

    def test_direction_phase_is_not_labelled_as_a_compile_or_repair_failure(self):
        empty = NoResponseError("empty")
        empty.kb_stop = "empty-response"
        text = repair_stop_text(empty, phase="direction")
        self.assertIn("no direction chosen", text)
        self.assertIn("empty", text)
        self.assertNotIn("repair", text)
        self.assertNotIn("COMPILATION", direction_error_type(empty))

        budget = NoResponseError("budget")
        budget.kb_stop = "step-budget"
        self.assertIn("budget", repair_stop_text(budget, phase="direction"))
        self.assertIn("TIMED OUT", direction_error_type(budget))

        # A non-LLM direction error (for example a failed NCU profile) must
        # not inherit the candidate compiler wording either.
        self.assertIn("DIRECTION SELECTION FAILED", direction_error_type(NcuError("x")))

    async def test_exhausts_budget(self):
        chat = FakeChat(["```cuda\nfixed;\n```", "```cuda\nfixed2;\n```"])
        evaluator = FakeEvaluator(fail_times=2)
        with patch("src.agents.selection.lint_cu", new=AsyncMock()):
            with self.assertRaises(CompileError):
                await repair_until_valid(
                    evaluator=evaluator,
                    chat=chat,
                    kb=self.kb,
                    driver_path=Path("driver.cpp"),
                    gpu_sm="sm_86",
                    code="broken",
                    driver_code="driver",
                    gpu_info="gpu",
                    folder=self.folder,
                    step=1,
                    bottleneck="b",
                    technique="t",
                    logger=DummyLogger(),
                    max_attempts=2,
                )
        self.assertEqual(evaluator.calls, 2)
        self.assertEqual(chat.steps, [(1, "repair", 1)])


class _CapturingEvaluator:
    def __init__(self):
        self.calls = []
        self.last_e2e_ms = 1.0

    async def compile_and_validate(self, path):
        self.calls.append(Path(path).read_text())
        return "/tmp/bin"


class AdvisoryLintTests(unittest.IsolatedAsyncioTestCase):
    """`/lint` is a front-end advisory: no LLM call, deterministic fixes only."""

    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    async def _run(self, lint, code, evaluator, chat):
        with patch("src.agents.selection.lint_cu", new=lint):
            return await repair_until_valid(
                evaluator=evaluator,
                chat=chat,
                kb=self.kb,
                driver_path=Path("driver.cpp"),
                gpu_sm="sm_86",
                code=code,
                driver_code="driver",
                gpu_info="gpu",
                folder=self.folder,
                step=1,
                bottleneck="b",
                technique="t",
                logger=DummyLogger(),
            )

    async def test_lint_failure_never_calls_the_llm(self):
        report = (
            'cuda_model.cu(1): error: identifier "mystery_symbol" is undefined'
        )
        code = "__global__ void k() {}\n"
        lint = AsyncMock(side_effect=LintError(report))
        chat = FakeChat([])
        evaluator = _CapturingEvaluator()

        validation = await self._run(lint, code, evaluator, chat)

        self.assertEqual(chat.calls, [])
        self.assertEqual(lint.await_count, 1)
        self.assertEqual(validation.code, code)
        self.assertEqual(evaluator.calls, [code])

    async def test_mechanical_fix_is_applied_when_lint_then_passes(self):
        report = (
            'cuda_model.cu(1): error: identifier "mbarrier_t" is undefined'
        )
        code = "__global__ void k() { mbarrier_t bar; }\n"
        lint = AsyncMock(side_effect=[LintError(report), None])
        chat = FakeChat([])
        evaluator = _CapturingEvaluator()

        validation = await self._run(lint, code, evaluator, chat)

        self.assertEqual(chat.calls, [])
        self.assertEqual(lint.await_count, 2)
        self.assertIn("__mbarrier_t", validation.code)
        self.assertIn("#include <cuda_pipeline.h>", validation.code)
        self.assertEqual(evaluator.calls, [validation.code])
        self.assertEqual(
            (self.folder / "current.cu").read_text(), validation.code
        )

    async def test_fix_is_rolled_back_when_lint_does_not_improve(self):
        report = (
            'cuda_model.cu(1): error: identifier "mbarrier_t" is undefined'
        )
        code = "__global__ void k() { mbarrier_t bar; }\n"
        lint = AsyncMock(side_effect=[LintError(report), LintError(report)])
        chat = FakeChat([])
        evaluator = _CapturingEvaluator()

        validation = await self._run(lint, code, evaluator, chat)

        self.assertEqual(chat.calls, [])
        self.assertEqual(lint.await_count, 2)
        self.assertEqual(validation.code, code)
        self.assertEqual(evaluator.calls, [code])
        self.assertEqual((self.folder / "current.cu").read_text(), code)

    async def test_compile_error_still_triggers_the_repair_llm(self):
        report = (
            'cuda_model.cu(1): error: identifier "mbarrier_t" is undefined'
        )
        lint = AsyncMock(side_effect=[LintError(report), None, None])
        chat = FakeChat(["```cuda\nfixed;\n```"])
        evaluator = FakeEvaluator(fail_times=1, e2e=0.8)

        validation = await self._run(
            lint, "__global__ void k() { mbarrier_t bar; }\n", evaluator, chat
        )

        self.assertEqual(chat.calls, ["repair"])
        self.assertEqual(validation.attempt, 2)
        self.assertEqual(evaluator.calls, 2)


if __name__ == "__main__":
    unittest.main()
