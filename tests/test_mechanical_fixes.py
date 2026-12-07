import tempfile
import unittest
from pathlib import Path

from src.agents.errors import LintError, NetworkError
from src.agents.mechanical_fixes import (
    apply_mechanical_fixes,
    count_undefined_identifiers,
    lint_with_mechanical_fixes,
)

_REPORT_MBARRIER = (
    'cuda_model.cu(3): error: identifier "mbarrier_t" is undefined\n'
    "1 error detected in the compilation of \"cuda_model.cu\"."
)


class MechanicalFixTests(unittest.TestCase):
    def test_counts_only_undefined_identifiers(self):
        report = (
            'cuda_model.cu(1): error: identifier "a" is undefined\n'
            'cuda_model.cu(2): error: identifier "b" is undefined\n'
            'cuda_model.cu(3): error: expected a ";"\n'
        )
        self.assertEqual(count_undefined_identifiers(report), 2)

    def test_r2_duplicated_cast_keyword(self):
        report = 'cuda_model.cu(1): error: identifier "static_cast_cast" is undefined'
        code = "float y = static_cast_cast<float>(x);\n"
        fixed, rules = apply_mechanical_fixes(code, report)
        self.assertEqual(fixed, "float y = static_cast<float>(x);\n")
        self.assertTrue(any(rule.startswith("R2:") for rule in rules))

    def test_r3_mbarrier_prefix_and_include(self):
        code = "__global__ void k() { mbarrier_t bar; }\n"
        fixed, rules = apply_mechanical_fixes(code, _REPORT_MBARRIER)
        self.assertIn("__mbarrier_t bar", fixed)
        self.assertIn("#include <cuda_pipeline.h>", fixed)
        self.assertTrue(any(rule.startswith("R3:") for rule in rules))
        self.assertTrue(any(rule.startswith("H:") for rule in rules))

    def test_r1_tensor_map_near_miss(self):
        report = (
            'cuda_model.cu(1): error: identifier '
            '"CU_TENSOR_MAP_DATA_TYPE_FLOAT_32" is undefined'
        )
        code = "CU_TENSOR_MAP_DATA_TYPE_FLOAT_32 t;\n"
        fixed, rules = apply_mechanical_fixes(code, report)
        self.assertIn("CU_TENSOR_MAP_DATA_TYPE_FLOAT32 t;", fixed)
        self.assertIn("#include <cuda.h>", fixed)
        self.assertTrue(any(rule.startswith("R1:") for rule in rules))

    def test_h_does_not_duplicate_an_existing_include(self):
        report = (
            'cuda_model.cu(1): error: identifier "__mbarrier_t" is undefined'
        )
        code = "#include <cuda_pipeline.h>\n__mbarrier_t bar;\n"
        fixed, rules = apply_mechanical_fixes(code, report)
        self.assertEqual(fixed, code)
        self.assertEqual(rules, [])

    def test_unknown_symbol_is_not_rewritten(self):
        report = (
            'cuda_model.cu(1): error: identifier "my_local_typo" is undefined'
        )
        code = "my_local_typo value;\n"
        fixed, rules = apply_mechanical_fixes(code, report)
        self.assertEqual(fixed, code)
        self.assertEqual(rules, [])

    def test_renames_only_symbols_reported_undefined(self):
        report = (
            'cuda_model.cu(1): error: identifier "mbarrier_t" is undefined'
        )
        code = "mbarrier_t b1;\nmbarrier_t b2;\n"
        fixed, _ = apply_mechanical_fixes(code, report)
        self.assertEqual(fixed.count("__mbarrier_t"), 2)


class _FakeLint:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls = 0
        self.paths = []

    async def __call__(self, driver, path, sm, *, timeout=120, job_name=""):
        self.calls += 1
        self.paths.append(Path(path).read_text())
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect


class LintWithMechanicalFixesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.driver = Path("driver.cpp")
        self.path = self.folder / "current.cu"
        self.path.write_text("mbarrier_t bar;\n")

    async def test_clean_lint_passes_without_repairs(self):
        lint = _FakeLint([None])
        outcome = await lint_with_mechanical_fixes(
            driver_path=self.driver,
            path=self.path,
            code=self.path.read_text(),
            gpu_sm="sm_86",
            job_name="j",
            folder=self.folder,
            lint=lint,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.fixes, [])
        self.assertEqual(lint.calls, 1)

    async def test_fix_is_kept_when_lint_then_passes(self):
        lint = _FakeLint([LintError(_REPORT_MBARRIER), None])
        outcome = await lint_with_mechanical_fixes(
            driver_path=self.driver,
            path=self.path,
            code=self.path.read_text(),
            gpu_sm="sm_86",
            job_name="j",
            folder=self.folder,
            lint=lint,
        )
        self.assertTrue(outcome.passed)
        self.assertIn("__mbarrier_t", outcome.code)
        self.assertIn("#include <cuda_pipeline.h>", outcome.code)
        self.assertEqual(outcome.path.read_text(), outcome.code)
        self.assertEqual(lint.calls, 2)

    async def test_fix_is_rolled_back_without_improvement(self):
        lint = _FakeLint(
            [LintError(_REPORT_MBARRIER), LintError(_REPORT_MBARRIER)]
        )
        original = self.path.read_text()
        outcome = await lint_with_mechanical_fixes(
            driver_path=self.driver,
            path=self.path,
            code=original,
            gpu_sm="sm_86",
            job_name="j",
            folder=self.folder,
            lint=lint,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.code, original)
        self.assertEqual(outcome.path.read_text(), original)
        self.assertEqual(lint.calls, 2)

    async def test_unfixable_lint_passes_through_without_retry(self):
        report = (
            'cuda_model.cu(1): error: identifier "mystery" is undefined'
        )
        lint = _FakeLint([LintError(report)])
        outcome = await lint_with_mechanical_fixes(
            driver_path=self.driver,
            path=self.path,
            code="mystery value;\n",
            gpu_sm="sm_86",
            job_name="j",
            folder=self.folder,
            lint=lint,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(lint.calls, 1)

    async def test_network_error_propagates(self):
        lint = _FakeLint([NetworkError("unreachable", reason="connection")])
        with self.assertRaises(NetworkError):
            await lint_with_mechanical_fixes(
                driver_path=self.driver,
                path=self.path,
                code=self.path.read_text(),
                gpu_sm="sm_86",
                job_name="j",
                folder=self.folder,
                lint=lint,
            )
