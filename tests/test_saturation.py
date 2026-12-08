import unittest

from src.agents.saturation import (
    CEILING_PCT,
    DRAM_CEILING_PCT,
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
        ("Tensor core utilization", tensor, "%"),
        ("FMA (FP32) pipe utilization", fma, "%"),
        ("Global load coalescing (sectors/request)", coalescing, ""),
        ("Shared memory bank conflicts", bank, ""),
        ("Local memory load sectors (register spills)", spill, ""),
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
            "uncoalesced_global_loads",
            "shared_memory_bank_conflicts",
            "register_spills",
        ):
            self.assertIn(token, joined)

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
