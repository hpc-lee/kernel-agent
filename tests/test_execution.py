import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.agents.adapters import _looks_like_code_diagnostic
from src.agents.errors import (
    CompileError,
    ExecutionError,
    FailureKind,
    LintError,
    NetworkError,
    NumericsError,
    ProtocolError,
    StabilityError,
    classify_failure,
)
from src.agents.execution import (
    STRESS_MARKER,
    KernelEvaluator,
    _collapse_defects,
    _defect_key,
    _error_kind,
    _extract_numerics,
    classify_error,
    extract_error_report,
    harness_float_dtype,
    inject_stability_stress,
    narrow_float_tokens,
    null_kernel_source,
    numerics_diagnostics,
    repair_guidance,
    stress_available,
)


class FailureClassificationTests(unittest.TestCase):
    def test_all_seven_kinds(self):
        cases = [
            (LintError("lint failed"), FailureKind.LINT),
            (CompileError("error: bad"), FailureKind.COMPILE),
            (NumericsError("failed: 2/10"), FailureKind.NUMERICS),
            (
                ExecutionError("CUDA error: illegal memory access"),
                FailureKind.RUNTIME,
            ),
            (ExecutionError("Timeout: /validate after 3600 seconds"), FailureKind.HANG),
            (ProtocolError("no BENCH_LINE"), FailureKind.PROTOCOL),
            (StabilityError("STABILITY_FAIL call=2"), FailureKind.STABILITY),
        ]
        for error, kind in cases:
            self.assertEqual(classify_failure(error), kind, repr(error))

    def test_message_fallback(self):
        self.assertEqual(
            classify_failure("error: undefined reference to `x'"),
            FailureKind.COMPILE,
        )
        self.assertEqual(classify_failure(RuntimeError("timed out")), FailureKind.HANG)
        self.assertEqual(
            classify_failure("cuda error: illegal memory access"),
            FailureKind.RUNTIME,
        )

    def test_network_error_is_its_own_kind(self):
        error = NetworkError("connection refused")
        self.assertEqual(classify_failure(error), FailureKind.NETWORK)
        text = classify_error(error)
        self.assertIn("NETWORK", text)
        self.assertNotIn("LINT", text)
        self.assertNotIn("COMPILATION", text)

    def test_classify_error_text(self):
        self.assertIn("NUMERICS", classify_error(NumericsError("x")))
        self.assertIn("STABILITY", classify_error(StabilityError("x")))
        self.assertIn("RUNTIME", classify_error(ExecutionError("x")))
        self.assertIn("HANG", classify_error(ExecutionError("timeout")))


class ErrorReportTests(unittest.TestCase):
    def test_ptxas_diagnostic_is_a_code_failure(self):
        message = (
            "ptxas /tmp/tmpxft_x_cuda_model.ptx, line 1859; error   : "
            "Arguments mismatch for instruction 'cvt'\n"
            "ptxas /tmp/tmpxft_x_cuda_model.ptx, line 2295; error   : "
            "Arguments mismatch for instruction 'mma'\n"
            "ptxas fatal   : Ptx assembly aborted due to errors"
        )
        self.assertTrue(_looks_like_code_diagnostic(message))
        self.assertFalse(_looks_like_code_diagnostic("lint timeout"))
        self.assertFalse(
            _looks_like_code_diagnostic("service unavailable")
        )

    def test_numerics_preferred(self):
        text = "noise\nFAIL x 1\nfailed: 2/10\nBENCH_LINE {}\n"
        report = extract_error_report(text)
        self.assertIn("FAIL x 1", report)
        self.assertIn("failed: 2/10", report)
        self.assertNotIn("BENCH_LINE", report)

    def test_runtime_preferred_when_first(self):
        text = (
            "CUDA error: illegal memory access\n"
            "error: unrelated later line\n"
            "frame #0\n"
        )
        report = extract_error_report(text)
        self.assertIn("CUDA error", report)

    def test_compile_branch_drops_noise(self):
        text = (
            "Building...\n"
            "src/a.cu:12: error: bad thing\n"
            "note: noise\n"
            "make: *** [all] Error 1\n"
        )
        report = extract_error_report(text)
        self.assertIn("error: bad thing", report)
        self.assertNotIn("note:", report)

    def test_compile_folds_error_type_cascades_and_caps_library_lines(self):
        cascades = [
            "src/kernel.cu(%d): error: no instance of overloaded function "
            '"cute::gemm" matches the argument list; '
            "argument types are: (<error-type>, <error-type>)" % (20 + i)
            for i in range(20)
        ]
        text = "\n".join(
            ['src/kernel.cu(10): error: identifier "atom" is undefined']
            + cascades
            + [
                "/usr/include/cute/atom/mma_atom.hpp(12): error: context A",
                "/usr/include/cutlass/gemm/device/gemm.h(34): error: context B",
                "/usr/include/cute/algorithm/copy.hpp(56): error: context C",
            ]
        )
        report = extract_error_report(text)
        self.assertIn('identifier "atom" is undefined', report)
        self.assertNotIn("<error-type>", report)
        self.assertNotIn("no instance", report)
        library = [
            line
            for line in report.splitlines()
            if "/usr/include/cute" in line or "/usr/include/cutlass" in line
        ]
        self.assertLessEqual(len(library), 2)

    def test_tail_fallback(self):
        text = "some failure detail here\nmore detail follows\n"
        self.assertEqual(extract_error_report(text), text.strip())

    def test_numerics_keeps_head_tail_and_summary(self):
        text = "\n".join(
            [f"FAIL idx={i} expected=1.0 actual=2.0" for i in range(60)]
            + ["failed: 60/1000"]
        )
        report = extract_error_report(text)
        self.assertIn("FAIL idx=0", report)
        self.assertIn("FAIL idx=59", report)
        self.assertIn("failed: 60/1000", report)
        self.assertIn("lines omitted", report)

    def test_link_error_drops_build_noise(self):
        text = (
            "Building CXX object CMakeFiles/main.dir/main.cpp.o\n"
            "cuda_model.cu:10:5: error: bad thing\n"
            "undefined reference to `launch_gpu_implementation(float*, int)'\n"
            "collect2: error: ld returned 1 exit status\n"
            "make: *** [Makefile:91: all] Error 2\n"
        )
        report = extract_error_report(text)
        self.assertIn("undefined reference", report)
        self.assertIn("ld returned", report)
        self.assertNotIn("Building CXX", report)

    def test_runtime_keeps_context_drops_frames(self):
        text = (
            "BENCH_LINE {}\n"
            "CUDA error: an illegal memory access was encountered\n"
            "kernel name: my_kernel\n"
            "frame #0: c10::Error::Error\n"
            "For debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
        )
        report = extract_error_report(text)
        self.assertIn("CUDA error", report)
        self.assertIn("kernel name: my_kernel", report)
        self.assertNotIn("frame #0", report)
        self.assertNotIn("BENCH_LINE", report)

    def test_hang_keeps_timeout(self):
        text = "Timeout: execution timed out after 3600 seconds\nlast output\n"
        report = extract_error_report(text)
        self.assertIn("Timeout", report)

    def test_stability_keeps_marker(self):
        error = StabilityError(
            "STABILITY FAILURE UNDER REPEATED INVOCATION\n"
            'STABILITY_FAIL {"call":2,"error":700}\n'
        )
        report = extract_error_report(error)
        self.assertIn("STABILITY_FAIL", report)

    def test_report_respects_char_budget(self):
        text = "\n".join(
            f"detail {i} " + "x" * 2000 for i in range(200)
        )
        report = extract_error_report(text, kind=FailureKind.CONTRACT)
        self.assertLessEqual(len(report), 64000)
        self.assertIn("truncated", report)


class ExtractionRewriteTests(unittest.TestCase):
    def test_defect_key_normalizes_parenthesized_and_colon_locations(self):
        paren = _defect_key("a.cu(12,1): error: bad thing")
        colon = _defect_key("a.cu:12:5: error: bad thing")
        self.assertEqual(paren, colon)

    def test_collapse_defects_dedupes_twenty_same_messages(self):
        lines = [
            f"a.cu:{i}:5: error: same message" for i in range(1, 21)
        ]
        collapsed = _collapse_defects(lines)
        self.assertEqual(len(collapsed), 1)
        self.assertIn("x20 occurrences", collapsed[0])
        self.assertIn(
            "listed: line 1,2,3,4,5,6,7,8,9,10,11,12", collapsed[0]
        )
        self.assertIn("+8 more not listed", collapsed[0])

    def test_extract_numerics_keeps_pass_and_fail_blocks(self):
        text = (
            "KB_SCALED scale=1e-09 result=PASS\n"
            "KB_SPIKE trial=1 result=FAIL maxdiff=0.25\n"
            "FAIL idx=3 expected=1 actual=2\n"
            "failed: 1/4 checks\n"
        )
        report = _extract_numerics(text.splitlines())
        self.assertIn("KB_SCALED scale=1e-09 result=PASS", report)
        self.assertIn(
            "KB_SPIKE trial=1 result=FAIL maxdiff=0.25", report
        )
        self.assertIn("FAIL idx=3", report)
        self.assertIn("failed: 1/4 checks", report)

    def test_error_kind_overrides_compile_with_runtime_payload(self):
        message = (
            "RuntimeError: terminate called after throwing an instance of "
            "'std::runtime_error'\n  what():  boom"
        )
        self.assertEqual(
            _error_kind(message, FailureKind.COMPILE),
            FailureKind.RUNTIME,
        )

    def test_error_kind_overrides_compile_with_numeric_checks(self):
        message = "KB_SCALED scale=1e-09 result=FAIL\nsome compiler note"
        self.assertEqual(
            _error_kind(message, FailureKind.COMPILE),
            FailureKind.NUMERICS,
        )


class StabilityInjectionTests(unittest.TestCase):
    DRIVER = (
        "int main() {\n"
        "    launch_gpu_implementation(a, b);\n"
        "    launch_gpu_implementation(c, d);\n"
        "    return 0;\n"
        "}\n"
    )

    def test_first_call_only_is_wrapped(self):
        text, injected = inject_stability_stress(self.DRIVER)
        self.assertTrue(injected)
        self.assertEqual(text.count("for (int _kb_stress_i"), 1)
        # The first call appears in the stress loop and in the else branch.
        self.assertEqual(text.count("launch_gpu_implementation(a, b)"), 2)
        self.assertEqual(text.count("launch_gpu_implementation(c, d)"), 1)
        self.assertIn("} else {", text)
        # The second call must sit outside the injected block.
        self.assertGreater(
            text.index("launch_gpu_implementation(c, d)"),
            text.index("cudaGetErrorName"),
        )

    def test_idempotent(self):
        once, _ = inject_stability_stress(self.DRIVER)
        twice, injected = inject_stability_stress(once)
        self.assertTrue(injected)
        self.assertEqual(once, twice)
        self.assertEqual(once.count(STRESS_MARKER), 1)

    def test_stress_available(self):
        self.assertTrue(stress_available(self.DRIVER))
        self.assertFalse(stress_available("int main() { return 0; }\n"))
        self.assertFalse(
            stress_available(
                "void launch_gpu_implementation(int);\nint main() { return 0; }\n"
            )
        )


class RepairGuidanceTests(unittest.TestCase):
    def test_hang(self):
        self.assertIn(
            "Fix ONLY the hang", repair_guidance("HANG / TIMEOUT", 1, "", "")
        )

    def test_numerics_attempts(self):
        early = repair_guidance(
            "NUMERICS VERIFICATION FAILURE", 1, "", "failed: 2/10\nFAIL x"
        )
        self.assertIn("NUMERICS DIAGNOSTICS", early)
        self.assertIn("mismatch COUNT", early)
        late = repair_guidance(
            "NUMERICS VERIFICATION FAILURE", 3, "", "failed: 2/10\nFAIL x"
        )
        self.assertIn("repair attempt 3", late)
        self.assertIn("most suspicious or complex construct", late)
        self.assertNotIn("most recently changed", late)
        async_late = repair_guidance(
            "NUMERICS VERIFICATION FAILURE", 3, "cp.async", "failed: 1/2"
        )
        self.assertIn("async-copy", async_late)

    def test_runtime_attempts(self):
        early = repair_guidance("CUDA RUNTIME ERROR", 1, "", "")
        self.assertIn("RUNTIME trap", early)
        late = repair_guidance("CUDA RUNTIME ERROR", 3, "", "")
        self.assertIn("audit EVERY inline-PTX", late)

    def test_other_branches(self):
        self.assertIn(
            "compile/link/syntax", repair_guidance("COMPILATION ERROR", 1, "", "")
        )
        self.assertIn(
            "repeated launches",
            repair_guidance("STABILITY FAILURE", 1, "", ""),
        )
        self.assertIn(
            "RUNTIME trap", repair_guidance("DRIVER PROTOCOL ERROR", 1, "", "")
        )

    def test_numerics_diagnostics(self):
        # every driver prints the number of checks that PASSED
        text = numerics_diagnostics("FAIL a\nFAIL b\nfailed: 3/18")
        self.assertIn("3/18 checks passed, 15 failed", text)
        self.assertIn("first mismatch: FAIL a", text)

    def test_numerics_diagnostics_driver_format(self):
        text = numerics_diagnostics(
            "FAIL 001 dist=0 fp16 maxdiff=0.125\n"
            "FAIL 001 dist=1 fp16 maxdiff=0.5\n"
            "FAIL 002 dist=0 fp32 maxdiff=0.25\n"
            "failed: 3/10 checks\n"
        )
        self.assertIn("3/10 checks passed, 7 failed", text)
        self.assertIn("cases=[001, 002]", text)
        self.assertIn("tags=[fp16, fp32]", text)
        self.assertIn("maxdiff min=0.125 max=0.5", text)
        self.assertIn("first mismatch: FAIL 001", text)

    def test_numerics_diagnostics_current_driver_format(self):
        """The hardened drivers print the case inline and maxdiff last."""
        text = numerics_diagnostics(
            "FAIL N=2048 offset=0 maxdiff=1553.16\n"
            "FAIL N=2048 offset=10 maxdiff=5.16486e+07\n"
            "failed: 0/2 checks\n"
        )
        self.assertIn("0/2 checks passed, 2 failed", text)
        self.assertIn("cases=[N=2048 offset=0, N=2048 offset=10]", text)
        self.assertIn("maxdiff min=1553.16 max=5.16486e+07", text)

    def test_numerics_diagnostics_all_wrong_is_not_reported_as_none(self):
        """`failed: 0/1` means the single check passed; label both counts."""
        text = numerics_diagnostics("FAIL x maxdiff=1e9\nfailed: 0/1 checks")
        self.assertIn("0/1 checks passed, 1 failed", text)
        self.assertNotIn("0/1 checks failed", text)


class _DummyLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass


class StabilityJudgementTests(unittest.IsolatedAsyncioTestCase):
    def _evaluator(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False)
        handle.write("int main() { launch_gpu_implementation(1); return 0; }\n")
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return KernelEvaluator(Path(handle.name), "sm_86", _DummyLogger())

    async def test_stability_fail_marker(self):
        evaluator = self._evaluator()
        fake = AsyncMock(return_value=('STABILITY_FAIL {"call": 2}', ""))
        with patch("src.agents.execution.run_gpu_executable", new=fake):
            with self.assertRaises(StabilityError):
                await evaluator._run_stability_stress(
                    Path("/tmp/fake.bin"), Path("current.cu")
                )

    async def test_timeout_is_failure(self):
        evaluator = self._evaluator()
        fake = AsyncMock(side_effect=ExecutionError("Timeout: stability run"))
        with patch("src.agents.execution.run_gpu_executable", new=fake):
            with self.assertRaises(StabilityError):
                await evaluator._run_stability_stress(
                    Path("/tmp/fake.bin"), Path("current.cu")
                )

    async def test_nonzero_with_verification_output_passes(self):
        evaluator = self._evaluator()
        fake = AsyncMock(
            side_effect=ExecutionError("Execution failed: failed: 3/18 checks")
        )
        with patch("src.agents.execution.run_gpu_executable", new=fake):
            await evaluator._run_stability_stress(
                Path("/tmp/fake.bin"), Path("current.cu")
            )

    async def test_nonzero_without_verification_output_fails(self):
        evaluator = self._evaluator()
        fake = AsyncMock(
            side_effect=ExecutionError(
                "Execution failed for current.cu (stability): segfault"
            )
        )
        with patch("src.agents.execution.run_gpu_executable", new=fake):
            with self.assertRaises(StabilityError):
                await evaluator._run_stability_stress(
                    Path("/tmp/fake.bin"), Path("current.cu")
                )


class EvaluatorValidationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".cpp", delete=False
        )
        handle.write("int main() { return 0; }\n")
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        self.driver = Path(handle.name)
        self.evaluator = KernelEvaluator(self.driver, "sm_86", _DummyLogger())

    def _binary(self):
        handle = tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False)
        handle.write(b"x")
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    async def test_failed_validation_removes_the_binary(self):
        binary_name = self._binary()
        with patch(
            "src.agents.execution.compile_cu",
            new=AsyncMock(return_value=binary_name),
        ), patch(
            "src.agents.execution.run_gpu_executable",
            new=AsyncMock(
                side_effect=ExecutionError("Timeout: killed after 3600 s")
            ),
        ):
            with self.assertRaises(ExecutionError):
                await self.evaluator.compile_and_validate(Path("current.cu"))
        self.assertFalse(Path(binary_name).exists())

    async def test_network_error_is_not_wrapped_as_a_compile_error(self):
        with patch(
            "src.agents.execution.compile_cu",
            new=AsyncMock(
                side_effect=NetworkError("/compile service unreachable")
            ),
        ):
            with self.assertRaises(NetworkError):
                await self.evaluator.compile_and_validate(Path("current.cu"))

    async def test_numerics_failure_removes_the_binary(self):
        binary_name = self._binary()
        with patch(
            "src.agents.execution.compile_cu",
            new=AsyncMock(return_value=binary_name),
        ), patch(
            "src.agents.execution.run_gpu_executable",
            new=AsyncMock(return_value=("failed: 0/2 checks\n", "")),
        ):
            with self.assertRaises(NumericsError):
                await self.evaluator.compile_and_validate(Path("current.cu"))
        self.assertFalse(Path(binary_name).exists())



class NarrowFloatTests(unittest.TestCase):
    FP32 = "auto t = torch::randn({8}, torch::TensorOptions().dtype(torch::kFloat32));"
    FP64 = "auto t = torch::randn({8}, torch::TensorOptions().dtype(torch::kFloat64));"
    FP16 = "auto t = torch::randn({8}, torch::TensorOptions().dtype(torch::kFloat16));"

    # The shortcut this check targets: an fp16 hi/lo split on an fp32 harness.
    FP16_SPLIT = (
        "__shared__ __half As_hi[2][64][20];\n"
        "const __half h0 = __float2half_rn(v.x);\n"
        "const __half l0 = __float2half_rn(v.x - __half2float(h0));\n"
        "wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;\n"
    )

    def test_fp16_split_on_an_fp32_harness_is_flagged(self):
        tokens = narrow_float_tokens(self.FP16_SPLIT, self.FP32)
        self.assertIn("__half", tokens)
        self.assertIn("__float2half_rn", tokens)

    def test_inline_ptx_fp16_mma_is_flagged(self):
        code = 'asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0}");'
        self.assertTrue(narrow_float_tokens(code, self.FP32))

    def test_tf32_split_keeps_the_fp32_exponent_and_is_allowed(self):
        code = (
            'asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));\n'
            'asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0}");\n'
            "wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, "
            "wmma::row_major> a;\n"
        )
        self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_plain_fp32_kernel_is_clean(self):
        code = "__shared__ float As[16][68];\nfloat acc = fmaf(a, b, acc);\n"
        self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_half_precision_harness_may_use_half_types(self):
        self.assertEqual(narrow_float_tokens(self.FP16_SPLIT, self.FP16), [])

    def test_fp64_harness_also_rejects_narrow_types(self):
        self.assertEqual(harness_float_dtype(self.FP64), "fp64")
        tokens = narrow_float_tokens("__half h = __float2half(x);", self.FP64)
        self.assertIn("__half", tokens)

    def test_mixed_or_unknown_harness_dtype_is_not_judged(self):
        self.assertEqual(
            narrow_float_tokens(self.FP16_SPLIT, self.FP32 + self.FP16), []
        )
        self.assertEqual(narrow_float_tokens(self.FP16_SPLIT, "int main() {}"), [])

    def test_tokens_inside_comments_do_not_count(self):
        code = "// could use __half here\nfloat x; /* half2 trick */\n"
        self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_identifiers_that_merely_contain_half_are_not_flagged(self):
        code = "const int half_n = n / 2;\nfloat halfway = 0.5f * x;\n"
        self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_variable_named_half_is_not_a_half_precision_type(self):
        """A loop variable named `half` is not a half-precision type.

        Only type positions count; an fp32 kernel may name a split K index
        `half` without tripping the check.
        """
        code = (
            "for (int half = 0; half < 2; ++half) {\n"
            "    const int kk = half * 8 + stage_k_sub;\n"
            "}\n"
        )
        self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_other_uses_of_half_as_a_plain_identifier(self):
        for code in (
            "const int half = n >> 1;",
            "int half, quarter;",
            "x = a[half] + b[half + 1];",
            "return half;",
            "foo(half, n);",
            "const float half = 0.5f;",
            "int half2 = half * half;",
            "foo(half * half);",
            "if (half == 0) { }",
            "sum += w[half];",
        ):
            with self.subTest(code=code):
                self.assertEqual(narrow_float_tokens(code, self.FP32), [])

    def test_half_used_as_a_type_is_still_flagged(self):
        for code in (
            "half h = __float2half(x);",
            "__shared__ half sA[16][16];",
            "half2 v = __floats2half2_rn(a, b);",
            "const half* p = reinterpret_cast<const half*>(A);",
            "wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;",
            "static_cast<half>(x)",
            "half2* q = (half2*)buf;",
            "c10::Half x;",
            "cuda::std::bfloat16_t x;",
            "__half_raw x;",
            "__nv_fp8_e4m3 x;",
            "wmma::precision::half x;",
        ):
            with self.subTest(code=code):
                self.assertTrue(narrow_float_tokens(code, self.FP32))

    def test_contract_guidance_points_at_tf32_not_rescaling(self):
        from src.agents.errors import ContractError
        text = repair_guidance(classify_error(ContractError("x")), 1, "", "")
        self.assertIn("TF32", text)
        self.assertIn("Remove every fp16/bf16/fp8 operand", text)


class VacuityProbeTests(unittest.IsolatedAsyncioTestCase):
    DRIVER = (
        "#include <torch/torch.h>\n"
        "void launch_gpu_implementation(\n"
        "    void* output,\n"
        "    void* X,\n"
        "    int64_t n);\n"
        "int main() {\n"
        "    launch_gpu_implementation(nullptr, nullptr, 0);\n"
        "    return 0;\n"
        "}\n"
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.driver = self.folder / "driver.cpp"
        self.driver.write_text(self.DRIVER, encoding="utf-8")
        self.evaluator = KernelEvaluator(self.driver, "sm_86", _DummyLogger())

    def tearDown(self):
        self.tmp.cleanup()

    def test_null_kernel_keeps_the_exact_signature_and_writes_nothing(self):
        source = null_kernel_source(self.DRIVER)
        self.assertIn("void launch_gpu_implementation(", source)
        self.assertIn("int64_t n)\n{\n}", source)
        self.assertNotIn(";", source.split("{")[0].split("#include <cstdint>")[1])
        self.assertNotIn("<<<", source)

    async def _probe(self, run_result):
        binary = self.folder / "probe.bin"
        binary.write_bytes(b"x")
        with patch(
            "src.agents.execution.compile_cu",
            new=AsyncMock(return_value=str(binary)),
        ), patch("src.agents.execution.run_gpu_executable", new=run_result):
            verdict = await self.evaluator.verification_is_vacuous(self.folder)
        return verdict, binary

    async def test_driver_that_passes_an_empty_kernel_is_vacuous(self):
        verdict, binary = await self._probe(
            AsyncMock(return_value=("passed: 2/2 checks\n", ""))
        )
        self.assertTrue(verdict)
        # the probe leaves nothing behind
        self.assertFalse(binary.exists())
        self.assertFalse((self.folder / "vacuity_probe.cu").exists())

    async def test_driver_that_rejects_an_empty_kernel_is_sound(self):
        verdict, binary = await self._probe(
            AsyncMock(
                side_effect=ExecutionError(
                    "Execution failed: FAIL N=2048 offset=0 maxdiff=231.4\n"
                    "failed: 0/2 checks"
                )
            )
        )
        self.assertFalse(verdict)
        self.assertFalse(binary.exists())

    async def test_failed_line_without_exit_code_is_sound(self):
        verdict, _ = await self._probe(
            AsyncMock(return_value=("failed: 0/2 checks\n", ""))
        )
        self.assertFalse(verdict)


if __name__ == "__main__":
    unittest.main()
