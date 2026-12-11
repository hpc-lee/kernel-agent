import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.agents.knowledge import KnowledgeBase
from src.agents.prompts import (
    CUTLASS_RULES,
    POLICIES,
    _short_strategy_excerpt,
    build_bottleneck_prompt,
    build_generation_prompt,
    build_launcher_prompt,
    build_reformat_prompt,
    build_repair_prompt,
    build_technique_prompt,
    extract_harness_contract,
    render_history,
    render_history_line,
)

CODE = 'extern "C" void launch_gpu_implementation(float* x, int n) {}\n'
DRIVER = "void launch_gpu_implementation(float* x, int n);\n"
GPU = "A40 / sm_86"
NCU = "Kernel: k\nDuration: 1.0 ms"
EVIDENCE = "- Route: kernel\n- e2e: 2.0 ms"
LAUNCHER_EVIDENCE = (
    "- Route: launcher\n"
    "- e2e: 1.0 ms\n"
    "- kernel: 0.2 ms\n"
    "- non-kernel: 0.8 ms (80.0% of e2e)"
)
GOLDEN_DIR = Path(__file__).parent / "golden"

DRIVER_RICH = """
#include <torch/torch.h>
void launch_gpu_implementation(void* output, void* A, void* B, int64_t N);
int main() {
    torch::Dtype dtype = torch::kFloat16;
    int64_t N = 2048;
    auto A = torch::randn({N, N}, torch::TensorOptions().dtype(dtype));
    auto B = torch::randn({N, N}, torch::TensorOptions().dtype(dtype));
    auto ref = torch::matmul(A, B);
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), N);
    bool passed = torch::allclose(out, ref, 1e-1, 1e-1);
    std::cout << "passed" << std::endl;
    return 0;
}
"""


class HarnessContractTests(unittest.TestCase):
    def test_extracts_only_contract_fields(self):
        contract = extract_harness_contract(DRIVER_RICH)
        self.assertIn("Entry:", contract)
        self.assertIn("kFloat16", contract)
        self.assertIn("N = 2048", contract)
        self.assertIn("torch::matmul", contract)
        self.assertIn("allclose", contract)
        self.assertIn("Kernel launches per timed call: 1", contract)
        self.assertNotIn("#include", contract)
        self.assertNotIn("int main", contract)
        self.assertNotIn("std::cout", contract)
        self.assertNotIn("randn", contract)


class HarnessContractRealisticTests(unittest.TestCase):
    DRIVER = """
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
const int n_offsets =
    static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
torch::Tensor input(int64_t n, float offset) {
    return torch::randn({n}, torch::TensorOptions().dtype(torch::kFloat32)) + offset;
}
bool verify(int64_t n, float offset) {
    auto A = input(n, offset);
    auto B = input(n, offset);
    auto ref = torch::matmul(A, B);
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), n);
    return torch::allclose(out, ref, kTol, kTol);
}
double bench(int64_t n) {
    auto A = input(n, 0.0f);
    auto out = torch::zeros_like(A);
    for (int i = 0; i < kTrials; ++i) {
        launch_gpu_implementation(out.data_ptr(), A.data_ptr(), A.data_ptr(), n);
    }
    return 1.0;
}
"""
    ENTRY = "void launch_gpu_implementation(void* o, void* a, void* b, int64_t n);"

    def test_inputs_are_not_outputs_and_scaffolding_constants_are_dropped(self):
        contract = extract_harness_contract(self.ENTRY + self.DRIVER)
        input_section = contract.split("- Input construction", 1)[1].split(
            "\n- ", 1
        )[0]
        self.assertIn("auto A = input", input_section)
        self.assertIn("auto B = input", input_section)
        self.assertNotIn("auto ref", input_section)
        self.assertNotIn("auto out", input_section)
        # n_offsets appears in no tensor shape or entry parameter.
        self.assertNotIn("n_offsets", contract)
        self.assertIn("constexpr int kWarmup = 5;", contract)
        self.assertIn("Kernel launches per timed call: 1", contract)

    def test_conv_transpose_contract_keeps_weights_shapes_and_tolerance(self):
        driver = """
constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr int64_t kB = 4;
constexpr int64_t kCin = 32;
constexpr int64_t kD = 32;
constexpr int64_t kH = 64;
constexpr int64_t kW = 128;
constexpr int64_t kCout = 32;
const int64_t n_offsets = 2;
bool verify(float offset) {
    auto X = input({kB, kCin, kD, kH, kW}, offset);
    auto Wt = kb_randn({kCin, kCout / 4, 3, 3, 3}, kOpts) * kWeightScale;
    auto ref = torch::conv_transpose3d(X, Wt, torch::Tensor(), at::IntArrayRef({2, 2, 2}), at::IntArrayRef({1, 1, 1}), at::IntArrayRef({0, 0, 0}), 4, at::IntArrayRef({1, 1, 1}));
    auto out = torch::empty_like(ref);
    launch_gpu_implementation(out.data_ptr(), X.data_ptr(), Wt.data_ptr(), kB, kCin, kD, kH, kW, kCout);
    return torch::allclose(out, ref, kTol, kTol);
}
double bench() {
    auto X = input({kB, kCin, kD, kH, kW}, 0.0f);
    return 1.0;
}
"""
        entry = (
            "void launch_gpu_implementation(void* out, void* X, void* Wt, "
            "int64_t B, int64_t Cin, int64_t D, int64_t H, int64_t W, "
            "int64_t Cout);"
        )
        contract = extract_harness_contract(entry + driver)
        input_section = contract.split("- Input construction", 1)[1].split(
            "\n- ", 1
        )[0]
        self.assertIn("auto Wt = kb_randn", input_section)
        self.assertIn(
            "torch::conv_transpose3d(X, Wt, torch::Tensor(), "
            "at::IntArrayRef({2, 2, 2}), at::IntArrayRef({1, 1, 1}), "
            "at::IntArrayRef({0, 0, 0}), 4, at::IntArrayRef({1, 1, 1}))",
            contract,
        )
        self.assertIn("constexpr float kTol = 1e-2f;", contract)
        for token in ("kCout = 32", "kD = 32", "kH = 64", "kW = 128"):
            self.assertIn(token, contract)
        self.assertNotIn("n_offsets", contract)

    def test_selection_prompts_carry_a_reasoning_budget(self):
        kb = KnowledgeBase.load()
        technique = build_technique_prompt(
            kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code="code",
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=EVIDENCE,
        )
        self.assertIn("This is a selection task", technique.text)
        diagnosis = build_bottleneck_prompt(
            kb,
            code="code",
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        self.assertIn("This is a selection task", diagnosis.text)


class PromptBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    @staticmethod
    def names(prompt):
        return [section.name for section in prompt.sections]

    def test_bottleneck_role_tracks_detail_availability(self):
        def role(ncu_summary):
            prompt = build_bottleneck_prompt(
                self.kb,
                code=CODE,
                driver_code=DRIVER,
                gpu_info=GPU,
                ncu_summary=ncu_summary,
                evidence=EVIDENCE,
            )
            return next(
                section.text
                for section in prompt.sections
                if section.name == "ROLE"
            )

        with_detail = role(NCU)
        without_detail = role("")
        self.assertIn(
            "a detailed NCU profile of the most time-consuming kernel is "
            "always provided",
            with_detail,
        )
        self.assertIn(
            "no detailed profile is attached; diagnose from the duration "
            "split and the code",
            without_detail,
        )
        self.assertNotIn("always provided", without_detail)

    def test_bottleneck_sections(self):
        prompt = build_bottleneck_prompt(
            self.kb,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        names = self.names(prompt)
        for required in (
            "ROLE",
            "STEP 1 — READ THE CODE FIRST",
            "STEP 2 — IF THE CODE IS CLEAN, DIAGNOSE WITH NCU",
            "OPERATOR TYPE",
            "NCU PROFILE",
            "STRONG SIGNATURES",
            "CURRENT KERNEL CODE",
            "TEST HARNESS CONTRACT",
            "TARGET GPU",
            "AVAILABLE BOTTLENECK CATEGORIES",
            "RESPONSE FORMAT",
        ):
            self.assertIn(required, names)
        self.assertNotIn("HISTORICAL STATISTICS ANCHOR", names)
        self.assertNotIn("Historical anchor", prompt.text)
        self.assertNotIn("OPERATOR-TYPE DIAGNOSIS MIX", prompt.text)
        self.assertIn("DRAM saturation", prompt.text)
        self.assertIn(
            "IF DRAM >= 82% (85 for reduction/scan) THEN "
            "memory_bandwidth_saturated.",
            prompt.text,
        )
        self.assertNotIn("recall", prompt.text)
        self.assertIn("historical company experiments on H100", prompt.text)
        self.assertIn("weighing their two parts differently", prompt.text)
        self.assertIn("transfers across GPUs", prompt.text)
        self.assertIn("direction usually carries over", prompt.text)
        self.assertNotIn("H800", prompt.text)
        self.assertNotIn("[deterministic]", prompt.text)
        self.assertNotIn("four-low", prompt.text)
        self.assertNotIn("barrier stall", prompt.text)
        self.assertNotIn("KERNEL_OPTIMAL", prompt.text)
        self.assertIn("TARGET_KERNEL", prompt.text)
        self.assertIn("Use exactly these keys", prompt.text)
        self.assertEqual(prompt.char_count, len(prompt.text))

    def test_short_strategy_excerpt_keeps_full_applicable(self):
        applicable = "\n".join(
            f"- condition {i}: " + "x" * 100 for i in range(10)
        )
        doc = SimpleNamespace(
            sections={
                "Overview": "- Target architecture: all",
                "Applicable Scenarios": applicable,
            }
        )
        text = _short_strategy_excerpt(doc)
        self.assertIn(applicable, text)
        self.assertNotIn("...", text)

    def test_bottleneck_target_selection_for_two_profiles(self):
        prompt = build_bottleneck_prompt(
            self.kb,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary="profile one\nprofile two",
            evidence=EVIDENCE,
            ncu_kernels=("k1", "k2"),
        )
        names = self.names(prompt)
        self.assertIn("TARGET SELECTION", names)
        self.assertIn("Do NOT merge or average", prompt.text)
        self.assertIn("TARGET_KERNEL", prompt.text)
        self.assertIn("k1, k2", prompt.text)

    def test_launcher_has_no_ncu(self):
        prompt = build_launcher_prompt(
            self.kb,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=LAUNCHER_EVIDENCE,
        )
        names = self.names(prompt)
        self.assertNotIn("NCU PROFILE", names)
        self.assertNotIn("NCU", prompt.text)
        self.assertIn("MEASURED TIME SPLIT", names)
        self.assertIn("non-kernel share > 20%", prompt.text)
        self.assertIn("CATEGORY A — TRANSFER_BANDWIDTH_LIMITED", names)
        self.assertIn("CATEGORY B — API_OVERHEAD_DOMINANT", names)
        self.assertIn("NO LAUNCHER BOTTLENECK", names)
        self.assertIn("HOST LAUNCH PATH", names)
        self.assertIn("no_launcher_bottleneck", prompt.text)
        self.assertIn("driver is fixed", prompt.text)
        self.assertIn("Use exactly these keys", prompt.text)

    def test_launcher_omits_kernel_body_and_other_gpu_sections(self):
        code = (
            "__global__ void k() { int kernel_marker = 1; }\n"
            'extern "C" void launch_gpu_implementation(float* x, int n) {\n'
            "    k<<<1, 1>>>();\n"
            "}\n"
        )
        gpu_doc = (
            "# GPU\n\n"
            "## Overview\n- Architecture: Ampere\n\n"
            "## Key Specifications\n- PCIe Gen4 x16\n\n"
            "## Performance\n- TFLOPS table\n\n"
            "## Architecture Limits\n- smem limits\n\n"
            "## SM Architecture Details\n- per-SM detail\n\n"
            "## Hardware Notes\n- NVLink bridge\n"
        )
        prompt = build_launcher_prompt(
            self.kb,
            code=code,
            driver_code=DRIVER,
            gpu_info=gpu_doc,
            evidence=LAUNCHER_EVIDENCE,
        )
        self.assertIn("launch_gpu_implementation", prompt.text)
        self.assertIn("k<<<1, 1>>>", prompt.text)
        self.assertNotIn("kernel_marker", prompt.text)
        self.assertIn("## Overview", prompt.text)
        self.assertIn("## Key Specifications", prompt.text)
        self.assertIn("## Hardware Notes", prompt.text)
        self.assertNotIn("## Performance", prompt.text)
        self.assertNotIn("## Architecture Limits", prompt.text)
        self.assertNotIn("## SM Architecture Details", prompt.text)

    def test_technique_has_no_pitfalls(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        names = self.names(prompt)
        self.assertNotIn("MEASURED SYNERGY", names)
        self.assertNotIn("POSITION GUIDANCE", names)
        self.assertIn("AVAILABLE OPTIMIZATIONS", names)
        self.assertIn("COMBINED OPTIMIZATIONS", names)
        self.assertNotIn("RELEVANT CODE PITFALLS", names)
        self.assertNotIn("NEVER-TRIED PREFERENCE", names)
        self.assertIn("PROPOSED_STRATEGY", prompt.text)
        self.assertIn("SELECTED_OPTIMIZATION", prompt.text)
        self.assertIn("Selection priority", prompt.text)
        self.assertIn("Use exactly these keys", prompt.text)
        self.assertNotIn("Cross-bottleneck strategies are valid", prompt.text)

    def test_technique_injects_the_family_playbook(self):
        base = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="scan",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        playbook = self.kb.playbook("scan")
        with_playbook = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="scan",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
            playbook=playbook.text,
        )
        self.assertIn("OPERATOR FAMILY PLAYBOOK", self.names(with_playbook))
        self.assertNotIn("OPERATOR FAMILY PLAYBOOK", self.names(base))
        self.assertIn("Prefix scans", with_playbook.text)
        self.assertLess(
            len(with_playbook.text) - len(base.text), 3000
        )

    def test_technique_injects_failure_notes(self):
        base = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        with_notes = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
            failure_notes="- step 4: COMPILATION ERROR: bad thing",
        )
        self.assertNotIn("PAST ATTEMPT FAILURES ON THIS OPERATOR", self.names(base))
        names = self.names(with_notes)
        self.assertIn("PAST ATTEMPT FAILURES ON THIS OPERATOR", names)
        self.assertIn("not a verdict on the idea", with_notes.text)
        self.assertIn("COMPILATION ERROR: bad thing", with_notes.text)
        # The section sits between the menus and the selection rules.
        self.assertLess(
            names.index("COMBINED OPTIMIZATIONS"),
            names.index("PAST ATTEMPT FAILURES ON THIS OPERATOR"),
        )
        self.assertLess(
            names.index("PAST ATTEMPT FAILURES ON THIS OPERATOR"),
            names.index("PICK ONLY FROM MENUS"),
        )

    def test_technique_priority_uses_implementation_not_failure_wording(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        self.assertIn("PREFER A NEVER-IMPLEMENTED ENTRY", prompt.text)
        self.assertIn(
            "failed to compile or failed numerics is NOT a reason", prompt.text
        )
        self.assertNotIn("NEVER-TRIED", prompt.text)
        self.assertNotIn("failed twice", prompt.text)
        self.assertNotIn("already failed twice", prompt.text)

    def test_render_history_line_reports_cross_version_record(self):
        history = {
            "x": {
                "attempts": 2,
                "commits": 1,
                "best_speedup": 1.05,
                "best_step": 4,
                "last_speedup": 0.98,
                "last_kind": "no_commit",
            }
        }
        self.assertEqual(
            render_history_line(history, "x"),
            "x: best 1.050x (step 4) over 2 attempts, 1 commits, "
            "last 0.980x; not tried on this code version",
        )
        self.assertEqual(
            render_history_line({}, "x"),
            "x: no measurement yet; not tried on this code version",
        )

    def test_render_history_is_one_line_per_menu_technique(self):
        history = {
            "a": {
                "attempts": 2,
                "commits": 1,
                "best_speedup": 1.1,
                "best_step": 3,
                "last_speedup": 1.02,
                "last_kind": "committed",
            },
            "b": {
                "attempts": 1,
                "commits": 0,
                "best_speedup": None,
                "best_step": None,
                "last_speedup": None,
                "last_kind": "compile",
            },
            "not_in_menu": {
                "attempts": 9,
                "commits": 9,
                "best_speedup": 9.0,
                "best_step": 9,
                "last_speedup": 9.0,
                "last_kind": "committed",
            },
        }
        text = render_history(history, ["a", "b", "c"], {"a"})
        self.assertIn(
            "a: best 1.100x (step 3) over 2 attempts, 1 commits, "
            "last 1.020x",
            text,
        )
        self.assertIn("b: no measurement yet", text)
        self.assertIn("c: no measurement yet", text)
        self.assertNotIn("not_in_menu", text)
        self.assertIn("tried on this code version", text)
        self.assertIn("not tried on this code version", text)

    def test_render_history_caps_rows_and_folds_the_rest(self):
        history = {
            name: {
                "attempts": 1,
                "commits": 0,
                "best_speedup": None,
                "best_step": None,
                "last_speedup": None,
                "last_kind": "compile",
            }
            for name in [f"t{i}" for i in range(14)]
        }
        lines = render_history(
            history, [f"t{i}" for i in range(14)]
        ).splitlines()
        self.assertEqual(len(lines), 13)
        self.assertIn("t11:", lines[11])
        self.assertEqual(lines[-1], "+2 more")

    def test_technique_keeps_previous_strategy_selectable(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=EVIDENCE,
            previous_technique="algorithmic_changes",
        )
        self.assertIn("PREVIOUS STRATEGY", self.names(prompt))
        self.assertIn(
            "re-selecting `algorithmic_changes` is allowed", prompt.text
        )
        self.assertNotIn("Do NOT select it again", prompt.text)
        self.assertIn("  - algorithmic_changes:", prompt.text)

    def test_prompt_lists_usage_stats_and_allows_reselection(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            operator_type="gemm",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=EVIDENCE,
            previous_technique="algorithmic_changes",
            history={
                "algorithmic_changes": {
                    "attempts": 2,
                    "commits": 1,
                    "best_speedup": 1.12,
                    "best_step": 2,
                    "last_speedup": 1.02,
                    "last_kind": "committed",
                },
                "fused_operations": {
                    "attempts": 1,
                    "commits": 0,
                    "best_speedup": None,
                    "best_step": None,
                    "last_speedup": None,
                    "last_kind": "compile",
                },
            },
            tried_on_version={"algorithmic_changes"},
        )
        self.assertIn("SELECTION POLICY", self.names(prompt))
        self.assertIn(
            "algorithmic_changes: best 1.120x (step 2) over 2 attempts, "
            "1 commits, last 1.020x",
            prompt.text,
        )
        self.assertIn("fused_operations: no measurement yet", prompt.text)
        self.assertIn("tried on this code version", prompt.text)
        self.assertIn("not tried on this code version", prompt.text)
        self.assertIn(
            "re-selecting `algorithmic_changes` is allowed", prompt.text
        )
        self.assertNotIn("Do NOT select it again", prompt.text)

    def test_launcher_technique_has_combinations_but_no_kernel_stats(self):
        prompt = build_technique_prompt(
            self.kb,
            bottleneck="api_overhead_dominant",
            operator_type="elementwise",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            evidence=EVIDENCE,
        )
        names = self.names(prompt)
        self.assertIn("AVAILABLE OPTIMIZATIONS", names)
        self.assertIn("Route: launcher", prompt.text)
        self.assertNotIn("MEASURED SYNERGY", names)
        self.assertNotIn("POSITION GUIDANCE", names)
        self.assertIn("COMBINED OPTIMIZATIONS", names)
        self.assertIn("api_overhead_stack", prompt.text)
        self.assertNotIn("gemm_softmax_fusion", prompt.text)
        self.assertIn("You MUST select exactly ONE", prompt.text)

    def test_generation_injects_only_matched_cheating(self):
        injected = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        names = self.names(injected)
        self.assertIn("ANTI-CHEAT", names)
        self.assertIn("LIBRARY BAN", names)
        self.assertIn("torch::/at::", injected.text)
        self.assertIn("cuBLAS", injected.text)
        self.assertIn("vendor library", injected.text)
        self.assertIn("C2.", injected.text)
        self.assertIn("C4.", injected.text)
        self.assertIn("C9.", injected.text)
        self.assertIn("C12.", injected.text)
        self.assertNotIn("C1.", injected.text)
        self.assertIn("Do NOT include torch/ATen headers", injected.text)
        self.assertNotIn("RELEVANT CODE PITFALLS", names)

        narrow = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertIn("ANTI-CHEAT", self.names(narrow))
        self.assertIn("C2.", narrow.text)
        self.assertNotIn("C4.", narrow.text)
        self.assertNotIn("C9.", narrow.text)

    def test_generation_demands_full_value_range_for_every_strategy(self):
        """The range rule is a correctness contract, not an audit finding.

        It must reach every strategy, including ones whose anti-cheat mapping
        is narrow: tensor_core_utilization can still overflow an fp16 hi/lo
        GEMM on large inputs.
        """
        for technique in ("tensor_core_utilization", "vectorized_memory_access"):
            with self.subTest(technique=technique):
                prompt = build_generation_prompt(
                    self.kb,
                    bottleneck="compute_throughput_saturated",
                    route="kernel",
                    evidence=EVIDENCE,
                    technique_name=technique,
                    generation_excerpt="Apply it.",
                    code=CODE,
                    driver_code=DRIVER,
                    gpu_info=GPU,
                    ncu_summary=NCU,
                )
                self.assertIn("FULL value range", prompt.text)
                self.assertIn("Do not infer an input range", prompt.text)
                self.assertIn("fp16/fp8 have a narrower exponent", prompt.text)
                self.assertIn("3xTF32", prompt.text)
                self.assertIn("Keep the harness dtype", prompt.text)

    def test_generation_carries_reasons_and_commit_rule(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            diagnosis_reason="DRAM at 88% of peak",
            selection_reason="scalar loads dominate",
            commit_rule="commits only if at least 1.05x FASTER",
        )
        self.assertIn("Why this bottleneck: DRAM at 88% of peak", prompt.text)
        self.assertIn("Why this technique: scalar loads dominate", prompt.text)
        self.assertIn("COMMIT RULE", self.names(prompt))
        self.assertIn("1.05x FASTER", prompt.text)

    def test_generation_prompt_carries_previous_attempts(self):
        context = (
            "best so far: 1.200x at step 3 (version V2)\n"
            "attempts: 3, commits: 1"
        )
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            attempt_context=context,
        )
        names = self.names(prompt)
        self.assertIn("PREVIOUS ATTEMPTS WITH THIS TECHNIQUE", names)
        self.assertIn(context, prompt.text)
        self.assertLess(
            names.index("APPLY THIS TECHNIQUE"),
            names.index("PREVIOUS ATTEMPTS WITH THIS TECHNIQUE"),
        )

        without = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertNotIn(
            "PREVIOUS ATTEMPTS WITH THIS TECHNIQUE", self.names(without)
        )

    def test_generation_prompt_requires_comment_quality(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertIn("COMMENT QUALITY", self.names(prompt))
        self.assertIn("restates the next line", prompt.text)
        self.assertIn("non-obvious", prompt.text)

    def test_repair_prompt_rejects_stale_comments(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: bad thing",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
        )
        self.assertIn("stale comment", prompt.text)

    def test_generation_prompt_carries_the_last_attempt_diff(self):
        diff = (
            "last attempt: step 2, 1.010x, no_commit\n"
            "@@ -1,3 +1,3 @@\n-line2\n+CHANGED"
        )
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            attempt_diff=diff,
        )
        names = self.names(prompt)
        self.assertIn("PREVIOUS ATTEMPT ON THIS TECHNIQUE", names)
        self.assertIn(diff, prompt.text)
        self.assertIn("byte-identical code to that attempt", prompt.text)
        self.assertLess(
            names.index("APPLY THIS TECHNIQUE"),
            names.index("PREVIOUS ATTEMPT ON THIS TECHNIQUE"),
        )

        without = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertNotIn(
            "PREVIOUS ATTEMPT ON THIS TECHNIQUE", self.names(without)
        )

    def test_commit_rule_text_matches_the_gate_the_agent_applies(self):
        """The prompt must state the configured gate with the operator in code.

        agent.run() commits on ``speedup > threshold``; "at least" would
        promise a commit at exactly the threshold.
        """
        from unittest.mock import patch

        from src.agents.prompts import commit_rule_text
        from src.config import config

        text = commit_rule_text()
        self.assertIn(
            f"more than {config.COMMIT_SPEEDUP_THRESHOLD:g}x FASTER", text
        )
        self.assertNotIn("at least", text)
        with patch.object(config, "COMMIT_SPEEDUP_THRESHOLD", 1.1):
            self.assertIn("more than 1.1x FASTER", commit_rule_text())

    def test_generation_modification_scope(self):
        kernel_prompt = build_generation_prompt(
            self.kb,
            bottleneck="memory_bandwidth_saturated",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="vectorized_memory_access",
            generation_excerpt="Vectorize the loads.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            target_kernel="k2",
        )
        self.assertIn("MODIFICATION SCOPE", self.names(kernel_prompt))
        self.assertIn("kernel `k2`", kernel_prompt.text)
        self.assertIn("Keep other kernels", kernel_prompt.text)

        launcher_prompt = build_generation_prompt(
            self.kb,
            bottleneck="api_overhead_dominant",
            route="launcher",
            evidence=EVIDENCE,
            technique_name="cuda_graphs",
            generation_excerpt="Capture the launch sequence.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        self.assertIn("launcher / host-side call path", launcher_prompt.text)
        self.assertIn("Do NOT optimize kernel internals", launcher_prompt.text)

    def test_bottleneck_profiler_digest_section_is_conditional(self):
        base = dict(
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
            evidence=EVIDENCE,
        )
        without = build_bottleneck_prompt(self.kb, **base)
        self.assertNotIn("PROFILER DIGEST", self.names(without))
        with_digest = build_bottleneck_prompt(
            self.kb, **base, profiler_digest="lane check text"
        )
        self.assertIn("PROFILER DIGEST", self.names(with_digest))
        self.assertIn("lane check text", with_digest.text)

    def test_reformat_preserves_previous_attempt_and_context(self):
        prompt = build_reformat_prompt(
            code=CODE,
            previous_response="intended code without a fence",
            technique_name="vectorized_memory_access",
            target_kernel="k2",
            driver_code=DRIVER_RICH,
        )
        names = self.names(prompt)
        self.assertIn("PREVIOUS RESPONSE", names)
        self.assertIn("TECHNIQUE", names)
        self.assertIn("TARGET KERNEL", names)
        self.assertIn("HARNESS CONTRACT", names)
        self.assertIn("CURRENT KERNEL", names)
        self.assertIn("intended code without a fence", prompt.text)
        self.assertIn("Preserve the optimization", prompt.text)
        self.assertIn("kFloat16", prompt.text)
        self.assertIn("byte-for-byte", prompt.text)

    def test_repair_modification_scope_and_gpu_trim(self):
        gpu_doc = (
            "## Overview\n- Architecture: Ampere\n\n"
            "## Key Specifications\n- Memory: 48 GB\n\n"
            "## Performance\n- TFLOPS table\n\n"
            "## Architecture Limits\n- Shared memory: 100 KB\n\n"
            "## SM Architecture Details\n- 128 FP32 cores\n\n"
            "## Hardware Notes\n- NVLink bridge\n"
        )
        kernel_prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="cuda_model.cu:10:5: error: bad thing",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=gpu_doc,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
            error_kind="compile",
            route="kernel",
            target_kernel="k2",
        )
        self.assertIn("REPAIR SCOPE", self.names(kernel_prompt))
        self.assertIn("kernel `k2`", kernel_prompt.text)
        self.assertIn("Fix the defect", kernel_prompt.text)
        self.assertIn("## Overview", kernel_prompt.text)
        self.assertIn("## Architecture Limits", kernel_prompt.text)
        self.assertIn("## SM Architecture Details", kernel_prompt.text)
        self.assertNotIn("## Performance", kernel_prompt.text)
        self.assertNotIn("## Key Specifications", kernel_prompt.text)

        launcher_prompt = build_repair_prompt(
            error_type="CUDA RUNTIME ERROR",
            error_report="CUDA error: invalid argument",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Check launch geometry.",
            error_kind="runtime",
            route="launcher",
        )
        self.assertIn("launcher / host-side call path", launcher_prompt.text)

        init_prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: bad",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the seed.",
        )
        self.assertIn("current init.cu", init_prompt.text)

    def test_repair_has_no_strategy_ncu_or_history(self):
        error = "error: expression must have a constant value"
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report=error,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
            error_kind="compile",
            pitfalls=self.kb.match_pitfall(error),
        )
        names = self.names(prompt)
        self.assertIn("ERROR KIND", names)
        self.assertIn("compile", prompt.text)
        self.assertIn("CANDIDATE CODE PITFALLS", names)
        self.assertIn("failure kind `compile`", prompt.text)
        self.assertIn("verify before applying", prompt.text)
        self.assertIn("Pitfall 1", prompt.text)
        self.assertIn("torch::/at::", prompt.text)
        self.assertNotIn("NCU PROFILE", names)
        self.assertNotIn("HISTORY", names)
        self.assertNotIn("ANTI-CHEAT", names)
        self.assertNotIn("OPTIMIZATION STRATEGY", prompt.text)
        self.assertIn("Do NOT include torch/ATen headers", prompt.text)
        self.assertEqual(prompt.char_count, len(prompt.text))

    def test_repair_injects_declarations_and_failure_patterns(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report='no instance of overloaded function "cute::gemm"',
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
            error_kind="compile",
            api_declarations=(
                "- gemm: gemm(int a, int b);  "
                "[cute/algorithm/gemm.hpp:12]"
            ),
            failure_patterns="[1] gemm partition hierarchy",
        )
        self.assertIn("API DECLARATIONS", self.names(prompt))
        self.assertIn("gemm(int a, int b)", prompt.text)
        self.assertIn("KNOWN FAILURE PATTERN", self.names(prompt))
        self.assertIn("gemm partition hierarchy", prompt.text)

    def test_diagnose_stage_asks_for_no_code(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report='no instance of overloaded function "cute::gemm"',
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
            error_kind="compile",
            api_declarations="- gemm: gemm(int a, int b);",
            failure_patterns="[1] gemm partition hierarchy",
            stage="diagnose",
        )
        self.assertEqual(prompt.name, "diagnose")
        self.assertIn("STEP:", prompt.text)
        self.assertIn("CAUSE:", prompt.text)
        self.assertIn("LINE:", prompt.text)
        self.assertIn("Do not return code", prompt.text)
        self.assertNotIn("Return the corrected init.cu code", prompt.text)
        self.assertNotIn("REPAIR CONTRACT", self.names(prompt))
        self.assertNotIn("CANDIDATE CODE PITFALLS", self.names(prompt))

    def test_repair_injects_fragment_api_and_cfg_note(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: bad thing",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
            error_kind="compile",
            fragment_api="KA FRAGMENT API",
        )
        self.assertIn("FRAGMENT API", self.names(prompt))
        self.assertIn("KA FRAGMENT API", prompt.text)
        self.assertIn(
            "change only the Cfg parameters", prompt.text
        )
        self.assertIn(
            "Do not rewrite the fragment with hand-written CuTe calls",
            prompt.text,
        )

    def test_repair_and_diagnose_omit_every_technique_name(self):
        names = set(self.kb._strategy_docs)
        names.update(c.name for c in self.kb.all_combinations())
        error = "cuda_model.cu:10:5: error: bad thing"
        common = dict(
            error_type="COMPILATION ERROR",
            error_report=error,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix the error.",
            error_kind="compile",
            api_declarations="- gemm: gemm(int a, int b);",
            failure_patterns="[1] gemm partition hierarchy",
            fragment_api="KA FRAGMENT API",
        )
        for stage in ("diagnose", "repair"):
            prompt = build_repair_prompt(**common, stage=stage)
            for name in names:
                self.assertNotIn(name, prompt.text, f"{stage}: {name}")

    def test_repair_numerics_explains_driver_format(self):
        prompt = build_repair_prompt(
            error_type="NUMERICS VERIFICATION FAILURE",
            error_report="FAIL 001 dist=0 fp16 maxdiff=0.125",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Check precision and indexing.",
            error_kind="numerics",
        )
        self.assertIn("DRIVER OUTPUT FORMAT", self.names(prompt))
        self.assertIn("ERROR KIND", self.names(prompt))
        self.assertIn("FAIL <case> maxdiff=<x>", prompt.text)
        self.assertIn("failed: <passed>/<total> checks", prompt.text)
        self.assertIn("count of checks that PASSED", prompt.text)

    def test_repair_compile_has_no_driver_format(self):
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report="error: bad thing",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
        )
        self.assertNotIn("DRIVER OUTPUT FORMAT", self.names(prompt))

    def test_policy_table(self):
        self.assertFalse(POLICIES["generation"].include_pitfalls)
        self.assertTrue(POLICIES["generation"].include_cheating)
        self.assertFalse(POLICIES["repair"].include_cheating)
        self.assertTrue(POLICIES["repair"].include_pitfalls)
        self.assertTrue(POLICIES["repair"].include_repair_contract)
        self.assertFalse(POLICIES["bottleneck_launcher"].include_ncu)
        self.assertFalse(POLICIES["technique"].include_pitfalls)


    def test_generation_includes_the_cute_api_card(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="Use wgmma.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt_diff="- old\n+ new",
            cute_card="- make_tensor: make_tensor(Iterator const& ptr)",
        )
        names = self.names(prompt)
        self.assertIn("CUTE API CARD", names)
        self.assertLess(
            names.index("APPLY THIS TECHNIQUE"),
            names.index("CUTE API CARD"),
        )
        self.assertLess(
            names.index("CUTE API CARD"),
            names.index("PREVIOUS ATTEMPT ON THIS TECHNIQUE"),
        )
        section = next(
            section
            for section in prompt.sections
            if section.name == "CUTE API CARD"
        )
        self.assertEqual(
            section.text,
            "- make_tensor: make_tensor(Iterator const& ptr)",
        )
        self.assertNotIn(
            "These are the exact declarations", section.text
        )

    def _budget_prompt(self, card="", example="", excerpt="Use wgmma."):
        return build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt=excerpt,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            cute_card=card,
            cute_example=example,
            cute_example_provenance=(
                "examples/x.cu:1-2" if example else ""
            ),
        )

    def test_generation_budget_trims_card_then_anchor_then_document(self):
        card_dropped = self._budget_prompt(
            card="C" * 20000, example="E" * 100
        )
        names = [section.name for section in card_dropped.sections]
        self.assertNotIn("CUTE API CARD", names)
        self.assertTrue(
            any(name.startswith("REFERENCE USAGE") for name in names)
        )
        self.assertLessEqual(card_dropped.char_count, 24000)

        both_dropped = self._budget_prompt(
            card="C" * 20000, example="E" * 20000
        )
        names = [section.name for section in both_dropped.sections]
        self.assertNotIn("CUTE API CARD", names)
        self.assertFalse(
            any(name.startswith("REFERENCE USAGE") for name in names)
        )
        self.assertLessEqual(both_dropped.char_count, 24000)

        clipped = self._budget_prompt(
            card="C" * 20000,
            example="E" * 20000,
            excerpt="D" * 40000,
        )
        names = [section.name for section in clipped.sections]
        self.assertNotIn("CUTE API CARD", names)
        self.assertFalse(
            any(name.startswith("REFERENCE USAGE") for name in names)
        )
        self.assertIn("... (truncated) ...", clipped.text)
        self.assertLessEqual(clipped.char_count, 24000)

    def test_generation_injects_fragment_api_and_contract(self):
        common = dict(
            kb=self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="Use wgmma.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        prompt = build_generation_prompt(
            **common, fragment_api="KA API TEXT"
        )
        names = self.names(prompt)
        self.assertIn("FRAGMENT API", names)
        self.assertIn("FRAGMENT CONTRACT", names)
        self.assertIn("KA API TEXT", prompt.text)
        self.assertIn(
            "Do NOT write CuTe calls yourself", prompt.text
        )
        self.assertIn("ka::launch<ka::Cfg<...>>", prompt.text)
        without = build_generation_prompt(**common)
        self.assertNotIn("FRAGMENT API", self.names(without))

    def test_generation_injects_reference_usage_with_provenance(self):
        common = dict(
            kb=self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="Use wgmma.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        prompt = build_generation_prompt(
            **common,
            cute_example="__global__ void k() {}",
            cute_example_provenance=(
                "examples/cute/tutorial/x.cu:3-8"
            ),
        )
        names = self.names(prompt)
        reference = (
            "REFERENCE USAGE (installed CUTLASS, "
            "examples/cute/tutorial/x.cu:3-8)"
        )
        self.assertIn(reference, names)
        self.assertLess(
            names.index("APPLY THIS TECHNIQUE"), names.index(reference)
        )
        section = next(
            section
            for section in prompt.sections
            if section.name == reference
        )
        self.assertIn("do not copy it verbatim", section.text)
        self.assertIn("__global__ void k() {}", section.text)
        without = build_generation_prompt(**common)
        self.assertNotIn(
            "REFERENCE USAGE", " ".join(self.names(without))
        )

    def test_example_warning_exempts_the_cute_call_sequence(self):
        common = dict(
            kb=self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="## Code Example\ncute::gemm(...)",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        with_card = build_generation_prompt(
            **common,
            cute_card=(
                "Target SM: sm_86. Only declarations valid for this target "
                "are listed.\n"
                "These are the exact declarations available in the installed "
                "CUTLASS/CuTe; use these names and signatures.\n"
                "- gemm: gemm(...)"
            ),
        )
        warning = next(
            section.text
            for section in with_card.sections
            if section.name == "EXAMPLE WARNING"
        )
        self.assertIn(
            "The CuTe call sequence in the mapping table is the exception: "
            "that structure is what you are meant to reuse",
            warning,
        )
        card = next(
            section.text
            for section in with_card.sections
            if section.name == "CUTE API CARD"
        )
        self.assertIn(
            "If you follow the CuTe mapping, treat the PTX fragment in the "
            "technique document as semantics only",
            card,
        )

        without_card = build_generation_prompt(**common)
        without_warning = next(
            section.text
            for section in without_card.sections
            if section.name == "EXAMPLE WARNING"
        )
        self.assertNotIn(
            "The CuTe call sequence in the mapping table is the exception",
            without_warning,
        )

    def test_probe_failure_text_does_not_trigger_the_card_notes(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="## Code Example\ncute::gemm(...)",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            cute_card=(
                "CuTe mainloop probe failed on sm_90a with the installed "
                "CUTLASS: boom. CuTe cards are disabled for this run."
            ),
        )
        self.assertNotIn(
            "The CuTe call sequence in the mapping table is the exception",
            prompt.text,
        )
        self.assertNotIn("If you follow the CuTe mapping", prompt.text)
        card = next(
            section.text
            for section in prompt.sections
            if section.name == "CUTE API CARD"
        )
        self.assertTrue(card.startswith("CuTe mainloop probe failed"))

    def test_cutlass_rules_do_not_name_an_architecture(self):
        self.assertNotIn("SM90_", CUTLASS_RULES)

    def test_generation_without_a_cute_card_omits_the_section(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="wgmma_async",
            generation_excerpt="Use wgmma.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
        )
        self.assertNotIn("CUTE API CARD", self.names(prompt))


class PromptGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.load()

    def _assert_golden(self, name, prompt):
        path = GOLDEN_DIR / name
        if os.environ.get("UPDATE_GOLDEN") == "1":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(prompt.text, encoding="utf-8")
        self.assertTrue(path.exists(), f"missing golden file: {path}")
        self.assertEqual(prompt.text, path.read_text(encoding="utf-8"))

    def test_generation_with_cheating(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self._assert_golden("generation_with_cheating.txt", prompt)
        # C7: the vendor ban lives in LIBRARY BAN only, not twice.
        self.assertEqual(prompt.text.count("Do NOT call cuBLAS"), 1)

    def test_generation_contract_bans_shortcut_computations(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertIn("expected-value constants", prompt.text)
        self.assertIn("sampling/subsampling of reduction inputs", prompt.text)
        self.assertIn("outside the timed window", prompt.text)

    def test_generation_scopes_measured_examples_to_their_hardware(self):
        prompt = build_generation_prompt(
            self.kb,
            bottleneck="high_level_inefficiency",
            route="kernel",
            evidence=EVIDENCE,
            technique_name="algorithmic_changes",
            generation_excerpt="Apply the algorithmic change.",
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            ncu_summary=NCU,
        )
        self.assertIn("MEASURED-EXAMPLE SCOPE", prompt.text)
        self.assertIn("often a different GPU", prompt.text)
        self.assertIn("the mechanism and direction usually do", prompt.text)
        self.assertIn("do not discard a technique", prompt.text)

    def test_repair_with_pitfall(self):
        error = "error: expression must have a constant value"
        prompt = build_repair_prompt(
            error_type="COMPILATION ERROR",
            error_report=error,
            code=CODE,
            driver_code=DRIVER,
            gpu_info=GPU,
            attempt=1,
            defect_guidance="Fix only the concrete error lines.",
            error_kind="compile",
            pitfalls=self.kb.match_pitfall(error),
        )
        self._assert_golden("repair_with_pitfall.txt", prompt)


if __name__ == "__main__":
    unittest.main()
