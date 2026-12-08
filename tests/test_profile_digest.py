import unittest

from src.agents import profile_digest as digest_module
from src.agents.profile_digest import (
    CONFLICT_RATIO_LIMIT,
    LOW_OCCUPANCY_PCT,
    _number,
    digest_profile,
)


def ncu_summary(
    *,
    tensor=None,
    fma=None,
    compute=None,
    memory=None,
    dram=None,
    occupancy=None,
    waves=None,
    instructions=None,
    coalescing=None,
    bank=None,
    spill=None,
    stall=None,
):
    """Build a profiling.py-style NCU summary with the requested metrics."""
    lines = ["Kernel: k"]
    for label, value, unit in (
        ("Compute (SM) throughput", compute, "%"),
        ("Memory throughput (SOL)", memory, "%"),
        ("DRAM throughput", dram, "%"),
        ("Achieved Occupancy", occupancy, "%"),
        ("Waves per SM", waves, ""),
        ("Warp instructions executed", instructions, ""),
        ("Tensor core utilization", tensor, "%"),
        ("FMA (FP32) pipe utilization", fma, "%"),
        ("Global load coalescing (sectors/request)", coalescing, "sector"),
        ("Shared memory bank conflicts", bank, ""),
        ("Local memory load sectors (register spills)", spill, "sector"),
    ):
        if value is not None:
            lines.append(f"  {label}: {value} {unit}".rstrip())
    if stall is not None:
        lines.append(
            f"  Stall: long scoreboard (memory latency): {stall} %"
        )
    return "\n".join(lines)


CLEAR = dict(
    compute=50.0,
    memory=40.0,
    dram=35.0,
    occupancy=60.0,
    waves=8.0,
    coalescing=4.0,
    bank=0,
    spill=0,
)

VERDICT_TOKENS = ("SATURATED", "NOT SETTLED", "ceiling", "verdict")


def candidates_section(rendered: str) -> str:
    return rendered.split("removal candidates", 1)[-1].lower()


class ProfileDigestTests(unittest.TestCase):
    def test_render_is_a_digest_not_a_verdict(self):
        # Anti-regression: the old saturation/ceiling verdict language is
        # gone for every kind of profile.
        for summary, dtype, operator in (
            (ncu_summary(tensor=0.0, fma=92.0, stall=30.0, **CLEAR),
             "fp32", "gemm"),
            (ncu_summary(tensor=92.0, fma=10.0, stall=20.0, **CLEAR),
             "fp16", "gemm"),
            (ncu_summary(compute=30.0, memory=91.0, dram=91.0,
                         occupancy=60.0, waves=8.0, bank=0, spill=0),
             "fp32", "elementwise"),
            ("", "fp16", "gemm"),
        ):
            rendered = digest_profile(summary, dtype, operator).render()
            self.assertIn("Profiler digest (deterministic):", rendered)
            for token in VERDICT_TOKENS:
                self.assertNotIn(token, rendered)
            self.assertNotIn("ceiling threshold", rendered)

    def test_render_sections_and_values(self):
        rendered = digest_profile(
            ncu_summary(
                tensor=92.0,
                fma=10.0,
                stall=20.0,
                instructions=1_000_000,
                **CLEAR,
            ),
            "fp16",
            "gemm",
        ).render()
        self.assertIn("- dtype=fp16, operator=gemm", rendered)
        self.assertIn("lane:", rendered)
        self.assertIn(
            "compute(SM) 50.0%, memory(SOL) 40.0%, DRAM 35.0%, "
            "occupancy 60.0%, waves/SM 8",
            rendered,
        )
        self.assertIn(
            "tensor core 92.0%, FMA(FP32) 10.0%, "
            "shared bank conflicts 0.0000/warp-inst",
            rendered,
        )
        self.assertIn(
            "top stall: Stall: long scoreboard (memory latency) 20.0%",
            rendered,
        )
        self.assertIn("removal candidates: none", rendered)

    def test_fp32_gemm_tensor_idle_mentions_tf32(self):
        rendered = digest_profile(
            ncu_summary(tensor=0.0, fma=92.0, stall=30.0, **CLEAR),
            "fp32",
            "gemm",
        ).render()
        self.assertIn("tensor pipe idle at 0.0%", rendered)
        self.assertIn("lane change", rendered)
        self.assertIn("TF32", rendered)
        self.assertNotIn("tf32_lane_available", rendered)

    def test_non_tensor_dram_profile_candidates_have_no_tensor_wording(self):
        digest = digest_profile(
            ncu_summary(
                compute=30.0,
                memory=91.0,
                dram=91.0,
                occupancy=10.0,
                waves=8.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        rendered = digest.render()
        self.assertIn("not tensor-core math", rendered)
        self.assertIn("occupancy 10.0% below 25%", rendered)
        self.assertNotIn("tensor", candidates_section(rendered))

    def test_removable_items_are_listed(self):
        digest = digest_profile(
            ncu_summary(
                tensor=90.0,
                fma=10.0,
                compute=50.0,
                memory=40.0,
                dram=35.0,
                occupancy=10.0,
                waves=0.5,
                coalescing=8.0,
                bank=512,
                spill=64,
            ),
            "bf16",
            "conv",
        )
        joined = " ".join(digest.removal_candidates)
        self.assertIn(f"below {LOW_OCCUPANCY_PCT:g}%", joined)
        self.assertIn("tail effect: 0.5 waves/SM", joined)
        self.assertIn("register spills", joined)
        # Coalescing is not judged; bank conflicts are skipped because the
        # tensor pipe (90.0%) binds, not shared memory.
        self.assertNotIn("uncoalesced", joined)
        self.assertNotIn("shared memory bank conflicts", joined)

    def test_unparseable_metrics_do_not_raise(self):
        for summary in (
            "",
            "Kernel: k\nno usable metrics here",
            "Kernel: k\nN/A: N/A",
        ):
            rendered = digest_profile(summary, "fp16", "gemm").render()
            self.assertIn("Profiler digest (deterministic):", rendered)
            self.assertIn("removal candidates: none", rendered)

    def test_nan_metrics_are_ignored(self):
        summary = (
            "Kernel: k\n"
            "  Compute (SM) throughput: nan %\n"
            "  Memory throughput (SOL): nan %\n"
            "  Achieved Occupancy: nan %\n"
            "  Shared memory bank conflicts: nan\n"
        )
        rendered = digest_profile(summary, "fp32", "elementwise").render()
        self.assertIn("removal candidates: none", rendered)
        self.assertNotIn("nan", rendered)

    def test_missing_occupancy_drops_the_hint(self):
        summary = ncu_summary(
            tensor=95.0,
            fma=10.0,
            compute=50.0,
            memory=40.0,
            dram=35.0,
            waves=8.0,
            coalescing=4.0,
            bank=0,
            spill=0,
        )  # occupancy missing
        rendered = digest_profile(summary, "fp16", "gemm").render()
        self.assertNotIn("occupancy", rendered)
        self.assertIn("removal candidates: none", rendered)

    def test_number_accepts_unit_suffixes(self):
        self.assertEqual(_number("4 sector"), 4.0)
        self.assertEqual(_number("0 sector"), 0.0)
        self.assertEqual(_number("5,139,098 cycle"), 5139098.0)
        self.assertEqual(_number("45.2 %"), 45.2)
        self.assertEqual(_number("N/A"), None)
        self.assertEqual(_number(""), None)

    def test_verdict_scoring_constants_and_helpers_are_gone(self):
        for name in (
            "CEILING_PCT",
            "DRAM_CEILING_PCT",
            "SaturationVerdict",
            "check_saturation",
            "IDEAL_SECTORS_PER_REQUEST",
            "COALESCING_TOLERANCE",
            "_get_prefix",
        ):
            self.assertFalse(hasattr(digest_module, name), name)
        self.assertEqual(digest_module.LOW_OCCUPANCY_PCT, 25.0)
        self.assertEqual(digest_module.CONFLICT_RATIO_LIMIT, 0.01)

    def test_fp16_idle_tensor_pipe_is_reported_as_a_fact(self):
        digest = digest_profile(
            ncu_summary(
                tensor=0.0,
                fma=10.0,
                compute=90.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                bank=0,
                spill=0,
            ),
            "fp16",
            "gemm",
        )
        self.assertIn(
            "tensor core pipe is the legal pipeline for fp16 gemm "
            "(utilization 0.0%)",
            digest.lane_text,
        )
        self.assertNotIn("tensor", " ".join(digest.removal_candidates).lower())

    def test_fp32_idle_lane_reports_the_dram_binding_resource(self):
        digest = digest_profile(
            ncu_summary(
                tensor=0.0,
                compute=20.0,
                memory=92.0,
                dram=80.0,
                occupancy=75.0,
                waves=2.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "gemm",
        )
        rendered = digest.render()
        self.assertIn("TF32", rendered)
        self.assertIn("DRAM bandwidth is the binding resource", rendered)
        self.assertIn("not the tensor pipe", rendered)

    def test_bank_conflicts_normalized_away_on_a_large_kernel(self):
        # 244k conflicts over 1.16e9 warp instructions is 0.0002/instruction.
        digest = digest_profile(
            ncu_summary(
                compute=60.0,
                memory=90.0,
                dram=50.0,
                occupancy=60.0,
                waves=8.0,
                instructions=1_158_348_800,
                bank=244_163,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        rendered = digest.render()
        self.assertIn("shared bank conflicts 0.0002/warp-inst", rendered)
        self.assertNotIn(
            "shared memory bank conflicts", candidates_section(rendered)
        )

    def test_bank_conflicts_listed_on_a_small_kernel(self):
        # 1,000 conflicts over 10,000 instructions is 0.1/instruction.
        digest = digest_profile(
            ncu_summary(
                compute=60.0,
                memory=90.0,
                dram=50.0,
                occupancy=60.0,
                waves=8.0,
                instructions=10_000,
                bank=1_000,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        joined = " ".join(digest.removal_candidates)
        self.assertIn("shared memory bank conflicts", joined)
        self.assertIn("0.1000/warp-inst", joined)

    def test_bank_conflicts_ignored_when_dram_binds(self):
        # The rate is above the limit, but shared memory is not the limiter.
        digest = digest_profile(
            ncu_summary(
                compute=20.0,
                memory=92.0,
                dram=80.0,
                occupancy=75.0,
                waves=2.0,
                instructions=1_158_348_800,
                bank=20_000_000,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        self.assertNotIn(
            "shared memory bank conflicts",
            " ".join(digest.removal_candidates),
        )

    def test_bank_conflicts_listed_without_an_instruction_count(self):
        digest = digest_profile(
            ncu_summary(
                compute=60.0,
                memory=90.0,
                dram=50.0,
                occupancy=60.0,
                waves=8.0,
                bank=1_000,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        joined = " ".join(digest.removal_candidates)
        self.assertIn("shared memory bank conflicts", joined)
        self.assertIn("instruction count missing", joined)

    def test_non_tensor_operator_lane_does_not_apply(self):
        rendered = digest_profile(
            ncu_summary(
                compute=30.0,
                memory=88.0,
                dram=80.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "elementwise",
        ).render()
        self.assertIn("not tensor-core math", rendered)


if __name__ == "__main__":
    unittest.main()
