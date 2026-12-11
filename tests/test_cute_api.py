import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_api


def entry(name, family, arch="generic", signature=None):
    return {
        "name": name,
        "signature": signature or f"{name}(...)",
        "header": "cute/test.hpp",
        "arch": arch,
        "family": family,
    }


class CuteCardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "api_cards.json"
        self.patch = patch.object(
            cute_api, "DEFAULT_CARDS_PATH", self.path
        )
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def write(self, entries):
        self.path.write_text(
            json.dumps(
                {
                    "version": "3.5.1",
                    "generated_from": "/x/include",
                    "entries": entries,
                }
            ),
            encoding="utf-8",
        )

    def test_arch_filter_hides_incompatible_atoms(self):
        self.write(
            [
                entry("SM80_ATOM", "mma_atom", "sm80"),
                entry("SM90_ATOM", "mma_atom", "sm90"),
                entry("SM100_ATOM", "mma_atom", "sm100"),
                entry("partition_A", "partition"),
            ]
        )
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertIn("SM80_ATOM", card)
        self.assertNotIn("SM90_", card)
        self.assertNotIn("SM100_", card)
        self.assertIn("partition_A", card)

    def test_hopper_card_uses_only_sm90_atoms(self):
        self.write(
            [
                entry("SM80_ATOM", "mma_atom", "sm80"),
                entry("SM90_ATOM", "mma_atom", "sm90"),
                entry("SM100_ATOM", "mma_atom", "sm100"),
            ]
        )
        card = cute_api.card_for("sm_90a", ["wgmma_async"])
        self.assertIn("SM90_ATOM", card)
        self.assertNotIn("SM80_ATOM", card)
        self.assertNotIn("SM100_ATOM", card)

    def test_unrelated_technique_returns_empty(self):
        self.write([entry("make_tensor", "core")])
        self.assertEqual(
            cute_api.card_for("sm_86", ["algorithmic_changes"]), ""
        )

    def test_card_is_capped_at_45_lines(self):
        self.write([entry(f"clear{i}", "algorithm") for i in range(60)])
        card = cute_api.card_for(
            "sm_86", ["shared_memory_tiled_swizzle"]
        )
        self.assertEqual(len(card.splitlines()), 45)

    def test_char_cap_stops_the_card(self):
        self.write(
            [
                entry(f"clear{i}", "algorithm", signature="x" * 500)
                for i in range(20)
            ]
        )
        card = cute_api.card_for(
            "sm_86", ["shared_memory_tiled_swizzle"]
        )
        self.assertLessEqual(len(card), 6000)
        self.assertTrue(card)

    def test_missing_file_returns_empty(self):
        self.assertFalse(self.path.exists())
        self.assertEqual(cute_api.card_for("sm_86", ["wgmma_async"]), "")

    def test_malformed_file_returns_empty(self):
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(cute_api.card_for("sm_86", ["wgmma_async"]), "")

    def test_algorithms_render_before_core(self):
        self.write(
            [
                entry("make_tensor", "core"),
                entry("gemm", "algorithm"),
            ]
        )
        card = cute_api.card_for(
            "sm_86", ["shared_memory_tiled_swizzle"]
        )
        lines = card.splitlines()
        self.assertTrue(lines[0].startswith("- gemm:"))
        self.assertTrue(lines[1].startswith("- make_tensor:"))


class CommittedCuteCardTests(unittest.TestCase):
    """The checked-in 3.5.1 card actually serves the two tested targets."""

    def test_ampere_card_contains_sm80_atoms_only(self):
        card = cute_api.card_for("sm_86", ["wgmma_async"])
        self.assertIn("SM80_16x8x8_F32TF32TF32F32_TN", card)
        self.assertNotIn("SM90_", card)
        self.assertNotIn("SM100_", card)

    def test_hopper_card_contains_sm90_atoms(self):
        card = cute_api.card_for("sm_90a", ["wgmma_async"])
        self.assertIn("SM90_64x128x8_F32TF32TF32_SS_TN", card)
        self.assertNotIn("SM80_16x8x8", card)
