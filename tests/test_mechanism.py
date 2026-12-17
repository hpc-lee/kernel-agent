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
/*0030*/                   LDL R1, [R2.64] ;
"""


class MechanismTests(unittest.TestCase):
    def test_map_loads_with_ka_fix_shape(self):
        payload = mechanism.load_map()
        self.assertEqual(payload["version"], 3)
        self.assertEqual(len(payload["features"]), 25)
        self.assertEqual(len(payload["techniques"]), 77)
        self.assertEqual(
            mechanism.witness_specs("ampere_3xtf32_gemm"), {"all": ["mma"]}
        )
        self.assertEqual(
            mechanism.expected_features("ampere_3xtf32_gemm"), ("mma",)
        )
        self.assertIsNone(mechanism.witness_specs("algorithmic_changes"))
        self.assertEqual(
            mechanism.expected_features("algorithmic_changes"), ()
        )
        report = mechanism.MechanismReport(False, {}, (), None)
        self.assertEqual(
            set(report.to_dict()),
            {"sass_ok", "features", "expected", "delivered"},
        )

    def test_expected_features_unions_combination_members(self):
        members = {
            "not_in_map": ("cp_async_pipelining", "mma_sync_instructions")
        }
        self.assertEqual(
            mechanism.expected_features(
                "not_in_map", members=lambda name: members.get(name, ())
            ),
            ("cp_async", "mma"),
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
                        "techniques": {"x": {"all": ["unknown"]}},
                    }
                )
            )
            with self.assertRaises(ValueError):
                mechanism.load_map(path)
            for bad in (
                {"all": [{"opcode": "LDL", "direction": "down", "ratio": 0.5}]},
                {"all": [{"opcode": "LDL", "direction": "decrease", "ratio": 0}]},
                {"all": [{"opcode": "LDL", "direction": "decrease", "ratio": 10}]},
            ):
                path.write_text(
                    json.dumps(
                        {
                            "version": 3,
                            "features": ["mma"],
                            "techniques": {"x": bad},
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    mechanism.load_map(path)

    def test_detect_from_sass_features_and_v3_witnesses(self):
        report = mechanism.detect_from_sass(SASS)
        for name in ("cp_async", "mma", "vec4", "shared_memory", "half2_math"):
            self.assertTrue(report.features[name], name)
        specs = {"all": ["mma"]}
        # str witness requires the base feature dict: not present in base -> True
        self.assertTrue(
            mechanism.detect_from_sass(
                SASS, ("mma",), base_features={}, expected_specs=specs
            ).delivered
        )
        self.assertFalse(
            mechanism.detect_from_sass(
                SASS,
                ("mma",),
                base_features={"mma": True},
                expected_specs=specs,
            ).delivered
        )
        self.assertIsNone(
            mechanism.detect_from_sass(
                SASS, ("mma",), base_features=None, expected_specs=specs
            ).delivered
        )
        # all must hold; any needs at least one true
        both = {"all": ["mma"], "any": ["texture", "cp_async"]}
        self.assertTrue(
            mechanism.detect_from_sass(
                SASS, ("mma",), base_features={}, expected_specs=both
            ).delivered
        )
        missing_any = {"all": ["mma"], "any": ["texture"]}
        self.assertFalse(
            mechanism.detect_from_sass(
                SASS, ("mma",), base_features={}, expected_specs=missing_any
            ).delivered
        )

    def test_v2_fallback_semantics(self):
        self.assertIsNone(
            mechanism.detect_from_sass(SASS, ()).delivered
        )
        self.assertIsNone(
            mechanism.detect_from_sass(SASS, ("mma",), base_features=None).delivered
        )
        self.assertTrue(
            mechanism.detect_from_sass(
                SASS,
                ("mma", "texture"),
                base_features={"mma": False, "texture": False},
            ).delivered
        )
        self.assertFalse(
            mechanism.detect_from_sass(
                SASS, ("mma",), base_features={"mma": True}
            ).delivered
        )
        self.assertIsNone(
            mechanism.detect_from_sass(
                SASS, ("not_a_feature",), base_features={}
            ).delivered
        )

    def test_count_witness_holds_and_presence(self):
        features = {"mma": True}
        counts = {"LDG": 4, "LDL": 4}
        base_counts = {"LDG": 10, "LDL": 10}
        hold = mechanism._witness_holds
        self.assertTrue(
            hold(
                {"opcode": "LDL", "direction": "decrease", "ratio": 0.5},
                features,
                counts,
                {},
                base_counts,
            )
        )
        self.assertFalse(
            hold(
                {"opcode": "LDL", "direction": "decrease", "ratio": 0.3},
                features,
                counts,
                {},
                base_counts,
            )
        )
        self.assertIsNone(
            hold(
                {"opcode": "LDL", "direction": "decrease", "ratio": 0.5},
                features,
                counts,
                {},
                {"LDL": 0},
            )
        )
        self.assertTrue(
            hold(
                {"opcode": "FFMA", "direction": "increase", "ratio": 0.5},
                features,
                {"FFMA": 20},
                {},
                {"FFMA": 10},
            )
        )
        self.assertFalse(
            hold(
                {"opcode": "FFMA", "direction": "increase", "ratio": 0.5},
                features,
                {"FFMA": 15},
                {},
                {"FFMA": 10},
            )
        )
        # presence: increase means present; decrease needs base_counts > 0
        self.assertTrue(
            mechanism.presence_from_specs(
                {"all": [{"opcode": "FFMA", "direction": "increase", "ratio": 0.5}]},
                features,
                counts={"FFMA": 1},
            )
        )
        self.assertTrue(
            mechanism.presence_from_specs(
                {"all": [{"opcode": "LDL", "direction": "decrease", "ratio": 0.5}]},
                features,
                counts=counts,
                base_counts=base_counts,
            )
        )
        self.assertIsNone(
            mechanism.presence_from_specs(
                {"all": [{"opcode": "LDL", "direction": "decrease", "ratio": 0.5}]},
                features,
                counts=counts,
                base_counts=None,
            )
        )
        self.assertFalse(
            mechanism.presence_from_specs({"any": ["texture"]}, features)
        )
        self.assertTrue(
            mechanism.presence_from_specs({"any": ["mma"]}, features)
        )

    def test_half2_zero_initialization_is_ignored(self):
        only_zero = "/*0000*/ HFMA2 R0, -RZ, RZ, 0 ;\n"
        report = mechanism.detect_from_sass(only_zero)
        self.assertFalse(report.features["half2_math"])
        self.assertFalse(
            mechanism.detect_from_sass(
                "/*0000*/ HFMA2 R0, RZ, -RZ, RZ ;\n"
            ).features["half2_math"]
        )
        self.assertTrue(
            mechanism.detect_from_sass(
                "/*0000*/ HFMA2 R2, R3, R4, R5 ;\n"
            ).features["half2_math"]
        )

    def test_source_confirmation_and_patterns(self):
        features = {"half2_math": True, "mma": True}
        confirmed = mechanism.confirm_features(
            features, {"half2_math": False, "mma": False}
        )
        self.assertFalse(confirmed["half2_math"])
        self.assertTrue(confirmed["mma"])
        self.assertTrue(
            mechanism.confirm_features(
                features, {"half2_math": True}
            )["half2_math"]
        )
        # comments are stripped before source matching
        self.assertFalse(
            mechanism.source_features("// __shared__ float4 x;")[
                "shared_memory"
            ]
        )
        self.assertTrue(
            mechanism.source_features(
                "__half2 h; asm(\"cp.async.cg.shared.global\");"
            )["half2_math"]
        )

    def test_opcode_counts_and_totals(self):
        counts = mechanism._opcode_counts(SASS)
        self.assertGreaterEqual(counts["LDG"], 1)
        self.assertEqual(counts["LDL"], 1)
        self.assertEqual(counts["HMMA"], 1)
        totals = mechanism.total_and_feature_counts(counts)
        self.assertEqual(totals["sass:total"], sum(counts.values()))
        for key in ("sass:LDG", "sass:LDL", "sass:LDS"):
            self.assertIn(key, totals)
        for key in ("sass:STG", "sass:STL", "sass:STS", "sass:BRA"):
            self.assertNotIn(key, totals)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.bin"
            path.write_bytes(b"x")
            self.assertEqual(
                mechanism.opcode_counts_of(path, dump=lambda _: SASS)["LDL"],
                1,
            )
            self.assertEqual(mechanism.opcode_counts_of(path, dump=lambda _: None), {})

    def test_detect_without_sass_is_unknown(self):
        report = mechanism.detect(
            "/tmp/never.bin", ("mma",), dump=lambda _: None
        )
        self.assertFalse(report.sass_ok)
        self.assertIsNone(report.delivered)
        self.assertEqual(report.expected, ("mma",))
        self.assertEqual(set(report.features), set(mechanism.FEATURES))
        report = mechanism.detect(
            "/tmp/fake.bin",
            ("mma",),
            dump=lambda _: SASS,
            base_features={},
            expected_specs={"all": ["mma"]},
        )
        self.assertTrue(report.delivered)


if __name__ == "__main__":
    unittest.main()
