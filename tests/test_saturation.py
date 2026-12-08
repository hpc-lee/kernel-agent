import unittest

from src.agents import saturation as saturation_module
from src.agents.saturation import (
    CEILING_PCT,
    DRAM_CEILING_PCT,
    _number,
    check_saturation,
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


class SaturationTests(unittest.TestCase):
    def test_fp32_gemm_tensor_idle_is_a_lane_change(self):
        verdict = check_saturation(
            ncu_summary(tensor=0.0, fma=92.0, stall=30.0, **CLEAR),
            "fp32",
            "gemm",
        )
        self.assertFalse(verdict.saturated)
        self.assertTrue(
            any(b.startswith("tf32_lane_available") for b in verdict.blockers),
            verdict.blockers,
        )
        rendered = verdict.render()
        self.assertIn("lane change", rendered)
        self.assertIn("tf32_lane_available", rendered)
        self.assertIn("NOT SETTLED", rendered)

    def test_fp16_gemm_at_the_ceiling_is_saturated(self):
        verdict = check_saturation(
            ncu_summary(tensor=92.0, fma=10.0, stall=20.0, **CLEAR),
            "fp16",
            "gemm",
        )
        self.assertTrue(verdict.saturated)
        self.assertEqual(verdict.blockers, ())
        self.assertNotIn(
            "shared_memory_bank_conflicts", " ".join(verdict.blockers)
        )
        self.assertEqual(verdict.ceiling_pct, CEILING_PCT)
        self.assertEqual(verdict.ceiling_name, "compute")
        rendered = verdict.render()
        self.assertIn("tensor core pipe", rendered)
        self.assertIn("SATURATED", rendered)
        self.assertIn("85% compute", rendered)
        self.assertIn("top stall", rendered)

    def test_removable_blockers_keep_a_ceiling_kernel_unsettled(self):
        verdict = check_saturation(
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
        self.assertFalse(verdict.saturated)
        joined = " ".join(verdict.blockers)
        for token in (
            "low_occupancy",
            "tail_effect",
            "register_spills",
        ):
            self.assertIn(token, joined)
        # Coalescing is intentionally not judged here (optimum depends on
        # access width; NCU ADVICE reports it directly).
        self.assertNotIn("uncoalesced", joined)
        # Bank conflicts are judged only when shared/L1 binds; this profile
        # binds the tensor pipe.
        self.assertNotIn("shared_memory_bank_conflicts", joined)

    def test_unparseable_metrics_do_not_raise_and_are_not_settled(self):
        for summary in (
            "",
            "Kernel: k\nno usable metrics here",
            "Kernel: k\nN/A: N/A",
        ):
            verdict = check_saturation(summary, "fp16", "gemm")
            self.assertFalse(verdict.saturated)
            self.assertTrue(
                any(
                    b.startswith("insufficient_ncu_metrics")
                    for b in verdict.blockers
                ),
                verdict.blockers,
            )
            self.assertIn("insufficient_ncu_metrics", verdict.render())

    def test_missing_blocker_metric_is_insufficient_not_saturated(self):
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
        verdict = check_saturation(summary, "fp16", "gemm")
        self.assertFalse(verdict.saturated)
        self.assertTrue(
            any(
                b.startswith("insufficient_ncu_metrics")
                and "Achieved Occupancy" in b
                for b in verdict.blockers
            ),
            verdict.blockers,
        )

    def test_threshold_boundary(self):
        at = check_saturation(
            ncu_summary(tensor=CEILING_PCT, fma=10.0, **CLEAR),
            "fp16",
            "gemm",
        )
        below = check_saturation(
            ncu_summary(tensor=CEILING_PCT - 0.1, fma=10.0, **CLEAR),
            "fp16",
            "gemm",
        )
        self.assertTrue(at.saturated)
        self.assertFalse(below.saturated)

    def test_dram_bound_profile_uses_the_78_ceiling(self):
        # 80% is below the compute ceiling (85) but at/above the DRAM
        # ceiling (78); DRAM is the binding pipe, so this is saturated.
        verdict = check_saturation(
            ncu_summary(
                compute=50.0,
                memory=80.0,
                dram=80.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        self.assertTrue(verdict.saturated)
        self.assertEqual(verdict.ceiling_pct, DRAM_CEILING_PCT)
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertIn("78% DRAM", verdict.render())
        self.assertIn("78% DRAM ceiling", verdict.reason)

    def test_compute_bound_profile_uses_the_85_ceiling(self):
        # 82% clears the old 80 bar but is below the 85 compute ceiling.
        verdict = check_saturation(
            ncu_summary(
                compute=82.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        self.assertFalse(verdict.saturated)
        self.assertEqual(verdict.ceiling_pct, CEILING_PCT)
        self.assertEqual(verdict.ceiling_name, "compute")
        self.assertIn("85% compute ceiling", verdict.render())
        self.assertIn("85% compute ceiling", verdict.reason)

    def test_dram_at_77_is_below_the_dram_ceiling(self):
        verdict = check_saturation(
            ncu_summary(
                compute=50.0,
                memory=77.0,
                dram=77.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        self.assertFalse(verdict.saturated)
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertIn("78% DRAM ceiling", verdict.render())

    def test_fp16_gemm_dram_bound_with_idle_tensor_settles(self):
        # Tensor ops now consider the bandwidth readings too: an idle tensor
        # pipe must not hide that DRAM is the binding resource.  Memory SOL
        # (92%) stays above DRAM; the calibrated 78% ceiling applies to the
        # DRAM reading itself.
        verdict = check_saturation(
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
            "fp16",
            "gemm",
        )
        self.assertTrue(verdict.saturated)
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertEqual(verdict.legal_pct, 80.0)
        self.assertFalse(
            any(
                blocker.startswith("tf32_lane_available")
                for blocker in verdict.blockers
            )
        )
        self.assertIn("DRAM bandwidth is the binding resource", verdict.render())
        self.assertIn("not the tensor pipe", verdict.render())
        self.assertIn("80.0% (ceiling threshold 78% DRAM)", verdict.render())

    def test_fp16_gemm_dram_at_77_does_not_settle(self):
        # Same profile as above, DRAM one point lower: 77% < the 78% ceiling.
        verdict = check_saturation(
            ncu_summary(
                tensor=0.0,
                compute=20.0,
                memory=92.0,
                dram=77.0,
                occupancy=75.0,
                waves=2.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp16",
            "gemm",
        )
        self.assertFalse(verdict.saturated)
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertEqual(verdict.legal_pct, 77.0)

    def test_fp32_gemm_tensor_lane_blocker_beats_saturation(self):
        # The tf32 lane change remains available even when the compute pipe
        # reads 90%, so this must not settle.
        verdict = check_saturation(
            ncu_summary(
                tensor=0.0,
                compute=90.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp32",
            "gemm",
        )
        self.assertFalse(verdict.saturated)
        self.assertTrue(
            any(
                blocker.startswith("tf32_lane_available")
                for blocker in verdict.blockers
            ),
            verdict.blockers,
        )

    def test_fp16_gemm_compute_bound_at_86_settles(self):
        verdict = check_saturation(
            ncu_summary(
                tensor=86.0,
                compute=20.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp16",
            "gemm",
        )
        self.assertTrue(verdict.saturated)
        self.assertEqual(verdict.ceiling_name, "compute")

    def test_number_accepts_unit_suffixes(self):
        self.assertEqual(_number("4 sector"), 4.0)
        self.assertEqual(_number("0 sector"), 0.0)
        self.assertEqual(_number("5,139,098 cycle"), 5139098.0)
        self.assertEqual(_number("45.2 %"), 45.2)
        self.assertEqual(_number("N/A"), None)
        self.assertEqual(_number(""), None)

    def test_coalescing_is_not_judged_and_constants_are_gone(self):
        verdict = check_saturation(
            ncu_summary(
                tensor=90.0,
                fma=10.0,
                compute=50.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=16.0,  # perfect float4 according to the replay
                bank=0,
                spill=0,
            ),
            "fp16",
            "gemm",
        )
        self.assertTrue(verdict.saturated)
        self.assertNotIn("uncoalesced", " ".join(verdict.blockers))
        self.assertFalse(
            hasattr(saturation_module, "IDEAL_SECTORS_PER_REQUEST")
        )
        self.assertFalse(hasattr(saturation_module, "COALESCING_TOLERANCE"))
        self.assertFalse(hasattr(saturation_module, "_get_prefix"))

    def test_fp16_idle_tensor_pipe_is_a_blocker(self):
        # tensor == 0 is checked for fp16 too; the legal tensor path is unused.
        verdict = check_saturation(
            ncu_summary(
                tensor=0.0,
                compute=90.0,
                memory=40.0,
                dram=35.0,
                occupancy=60.0,
                waves=8.0,
                coalescing=4.0,
                bank=0,
                spill=0,
            ),
            "fp16",
            "gemm",
        )
        self.assertFalse(verdict.saturated)
        self.assertTrue(
            any(
                blocker.startswith("tensor_pipe_idle")
                for blocker in verdict.blockers
            ),
            verdict.blockers,
        )

    def test_fp32_idle_lane_does_not_veto_when_dram_binds(self):
        # DRAM binds; the idle TF32 lane is explained, not treated as a veto.
        verdict = check_saturation(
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
        self.assertTrue(verdict.saturated)
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertFalse(
            any(
                blocker.startswith("tf32_lane_available")
                for blocker in verdict.blockers
            )
        )
        self.assertIn("DRAM bandwidth is the binding resource", verdict.render())

    def test_bank_conflicts_normalized_away_on_a_large_kernel(self):
        # 244k conflicts over 1.16e9 warp instructions is 0.0002/instruction.
        verdict = check_saturation(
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
        self.assertTrue(verdict.saturated)
        self.assertNotIn(
            "shared_memory_bank_conflicts", " ".join(verdict.blockers)
        )

    def test_bank_conflicts_fatal_on_a_small_kernel(self):
        # 1,000 conflicts over 10,000 instructions is 0.1/instruction.
        verdict = check_saturation(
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
        self.assertFalse(verdict.saturated)
        self.assertIn(
            "shared_memory_bank_conflicts",
            " ".join(verdict.blockers),
        )
        self.assertIn(
            "0.1000 per warp instruction", " ".join(verdict.blockers)
        )

    def test_bank_conflicts_ignored_when_dram_binds(self):
        verdict = check_saturation(
            ncu_summary(
                compute=20.0,
                memory=92.0,
                dram=80.0,
                occupancy=75.0,
                waves=2.0,
                instructions=1_158_348_800,
                bank=244_163,
                spill=0,
            ),
            "fp32",
            "elementwise",
        )
        self.assertEqual(verdict.ceiling_name, "DRAM")
        self.assertNotIn(
            "shared_memory_bank_conflicts", " ".join(verdict.blockers)
        )
        self.assertTrue(verdict.saturated)

    def test_bank_conflicts_block_without_an_instruction_count(self):
        verdict = check_saturation(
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
        self.assertFalse(verdict.saturated)
        self.assertIn(
            "shared_memory_bank_conflicts",
            " ".join(verdict.blockers),
        )

    def test_non_tensor_operator_uses_the_memory_or_compute_ceiling(self):
        verdict = check_saturation(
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
        )
        self.assertTrue(verdict.saturated)
        self.assertIn("not tensor-core math", verdict.render())


if __name__ == "__main__":
    unittest.main()
