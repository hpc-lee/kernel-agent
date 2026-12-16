import json
import tempfile
import unittest
from pathlib import Path

from src.agents import mechanism


SASS = """Kernel: k
/*0000*/                   LDGSTS.E.BYPASS.128 R4, [R2.64] ;
/*0008*/                   HMMA.1688.F32.TF32 R4, R5, R6 ;
/*0010*/                   LDG.E.128 R8, [R10.64] ;
/*0018*/                   LDS R2, [R4] ;
/*0020*/                   HFMA2 R0, -RZ, RZ, 0 ;
/*0028*/                   HFMA2 R2, R3, R4, R5 ;
"""


class MechanismTests(unittest.TestCase):
    def test_map_v3_loads_and_validates(self):
        payload = mechanism.load_map()
        self.assertEqual(payload["version"], 3)
        self.assertGreaterEqual(len(payload["techniques"]), 90)
        witness = mechanism.expected_features("sm80_gemm_cpasync_multistage")
        self.assertIn("all", witness)
        self.assertEqual(
            mechanism.expected_features("spill_elimination")["count"][0][
                "opcode"
            ],
            "LDL",
        )
        self.assertIsNone(
            mechanism.expected_features("algorithmic_changes")
        )

    def test_invalid_map_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.json"
            path.write_text(
                json.dumps({"version": 3, "features": ["nope"], "techniques": {}})
            )
            with self.assertRaises(ValueError):
                mechanism.load_map(path)
            path.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "features": ["mma"],
                        "techniques": {"x": {"any": ["unknown"]}},
                    }
                )
            )
            with self.assertRaises(ValueError):
                mechanism.load_map(path)

    def test_detect_from_sass_features_and_witnesses(self):
        report = mechanism.detect_from_sass(SASS)
        self.assertTrue(report.features["cp_async"])
        self.assertTrue(report.features["mma"])
        self.assertTrue(report.features["vec4"])
        self.assertTrue(report.features["shared_memory"])
        self.assertTrue(report.features["half2_math"])
        all_witness = {"all": [{"feature": "cp_async"}, {"feature": "mma"}]}
        self.assertTrue(
            mechanism.detect_from_sass(SASS, all_witness).loaded
        )
        any_witness = {"any": ["texture", "vec4"]}
        self.assertTrue(mechanism.detect_from_sass(SASS, any_witness).loaded)
        missing = {"any": ["texture"]}
        self.assertFalse(mechanism.detect_from_sass(SASS, missing).loaded)
        self.assertIsNone(mechanism.detect_from_sass(SASS).loaded)

    def test_half2_zero_initialization_is_ignored(self):
        only_zero = "/*0000*/ HFMA2 R0, -RZ, RZ, 0 ;\n"
        report = mechanism.detect_from_sass(only_zero)
        self.assertFalse(report.features["half2_math"])
        count = mechanism.total_and_feature_counts(only_zero)[1]["half2_math"]
        self.assertEqual(count, 0)

    def test_count_witness(self):
        no_spill = "/*0000*/ LDG.E R4, [R2.64] ;\n/*0008*/ FADD R4, R4, R5 ;\n"
        witness = {
            "count": [
                {"opcode": "LDL", "direction": "down", "ratio": 0.0}
            ]
        }
        self.assertTrue(
            mechanism.detect_from_sass(no_spill, witness).loaded
        )
        with_spill = "/*0000*/ LDL R4, [R2.64] ;\n/*0008*/ FADD R4, R4, R5 ;\n"
        self.assertFalse(
            mechanism.detect_from_sass(with_spill, witness).loaded
        )
        counts, total = mechanism.opcode_counts_of(no_spill)
        self.assertEqual(total, 2)
        self.assertEqual(counts["LDG"], 1)

    def test_source_confirmation(self):
        # SASS says mma but source has none -> the SASS feature is not confirmed.
        report = mechanism.detect_from_sass(
            SASS, {"any": ["mma"]}, source_code="__global__ void k(){}"
        )
        self.assertFalse(report.features["mma"])
        self.assertFalse(report.loaded)
        confirmed = mechanism.detect_from_sass(
            SASS,
            {"any": ["mma"]},
            source_code='asm("mma.sync.aligned.m16n8k8");',
        )
        self.assertTrue(confirmed.features["mma"])
        self.assertTrue(confirmed.loaded)
        self.assertTrue(
            mechanism.source_features('asm("cp.async.cg.shared.global");')[
                "cp_async"
            ]
        )

    def test_detect_without_sass_is_unknown(self):
        report = mechanism.detect(
            "/tmp/never.bin", {"any": ["mma"]}, dump=lambda _: None
        )
        self.assertFalse(report.sass_ok)
        self.assertIsNone(report.loaded)
        report = mechanism.detect(
            "/tmp/fake.bin", {"any": ["mma"]}, dump=lambda _: SASS
        )
        self.assertTrue(report.loaded)


    def test_count_witness_compares_with_the_baseline_counts(self):
        witness = {
            "count": [
                {"opcode": "LDGSTS", "direction": "up", "ratio": 0.5}
            ]
        }
        base_counts, base_total = {"LDGSTS": 1}, 100
        up = (
            "/*0000*/ LDGSTS.E.128 R0, [R1] ;\n"
            "/*0008*/ LDGSTS.E.128 R2, [R3] ;\n"
            "/*0010*/ FADD R4, R5, R6 ;\n"
            + "/*0018*/ FADD R4, R5, R6 ;\n" * 97
        )
        report = mechanism.detect_from_sass(
            up,
            witness,
            baseline_counts=base_counts,
            baseline_total=base_total,
        )
        self.assertTrue(report.loaded)  # 2% >= 1% * 1.5
        flat = (
            "/*0000*/ LDGSTS.E.128 R0, [R1] ;\n"
            + "/*0008*/ FADD R4, R5, R6 ;\n" * 99
        )
        self.assertFalse(
            mechanism.detect_from_sass(
                flat,
                witness,
                baseline_counts=base_counts,
                baseline_total=base_total,
            ).loaded
        )
        down = {
            "count": [
                {"opcode": "LDL", "direction": "down", "ratio": 0.5}
            ]
        }
        base = {"LDL": 10}
        cleaned = "/*0000*/ FADD R4, R5, R6 ;\n" * 100
        self.assertTrue(
            mechanism.detect_from_sass(
                cleaned,
                down,
                baseline_counts=base,
                baseline_total=100,
            ).loaded
        )

    def test_half2_requires_source_confirmation(self):
        sass = "/*0000*/ HFMA2 R2, R3, R4, R5 ;\n"
        unconfirmed = mechanism.detect_from_sass(
            sass, {"any": ["half2_math"]}, source_code="__global__ void k(){}"
        )
        self.assertFalse(unconfirmed.features["half2_math"])
        confirmed = mechanism.detect_from_sass(
            sass,
            {"any": ["half2_math"]},
            source_code="__half2 h; __hfma2(h, h, h);",
        )
        self.assertTrue(confirmed.features["half2_math"])
        self.assertTrue(confirmed.loaded)
        zero = mechanism.detect_from_sass(
            "/*0000*/ HFMA2 R0, RZ, -RZ, RZ ;\n",
            {"any": ["half2_math"]},
            source_code="__half2 h;",
        )
        self.assertFalse(zero.features["half2_math"])


if __name__ == "__main__":
    unittest.main()
