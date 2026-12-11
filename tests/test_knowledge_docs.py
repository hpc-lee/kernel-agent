import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT = REPO_ROOT / "knowledge_base"
CARDS_PATH = KB_ROOT / "cute" / "api_cards.json"

# Declarations verified against CUTLASS 3.5.1 headers that the generated card
# does not contain (or that are class/trait names rather than free functions).
VERIFIED_NAMES = {
    "SM80_16x8x8_F32TF32TF32F32_TN",
    "SM80_16x8x16_F32F16F16F32_TN",
    "SM80_CP_ASYNC_CACHEALWAYS",
    "SM80_CP_ASYNC_CACHEGLOBAL",
    "SM90_64x128x8_F32TF32TF32_SS_TN",
    "SM90_64x128x16_F32F16F16_SS",
    "SM90_TMA_LOAD",
    "SM90_TMA_LOAD_MULTICAST",
    "SM90_TMA_STORE",
    "make_tma_atom",
    "make_tma_copy",
    "tma_partition",
    "cluster_sync",
    "cp_async_wait",
    "PipelineTmaAsync",
    "make_tiled_copy",
}

SCOPED_DOCS = {
    "strategies/tma_async_copy.md",
    "strategies/wgmma_async.md",
    "strategies/warp_specialization.md",
    "strategies/tma_swizzle_bank_conflicts.md",
    "strategies/cp_async_pipelining.md",
    "strategies/async_pipeline_sync_reduction.md",
    "strategies/mma_sync_instructions.md",
    "strategies/tcgen05_blackwell.md",
    "strategies/cluster_geometry_tuning.md",
    "strategies/thread_block_cluster.md",
    "combinations/sm90_gemm_tma_warpspecialized.md",
    "combinations/sm90_gemm_cpasync_warpspecialized.md",
    "combinations/sm100_gemm_tcgen05_mainline.md",
    "combinations/tma_multicast_swizzle.md",
    "combinations/cluster_coordination.md",
}

MAPPING_HEADING = "\n### CuTe mapping\n"
ATOM = re.compile(r"SM\d+_[A-Za-z0-9_]+")


class KnowledgeDocCuTeMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cards = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
        cls.allowed = {
            entry["name"]
            for entry in cards.get("entries", [])
            if isinstance(entry, dict) and entry.get("name")
        } | VERIFIED_NAMES
        cls.docs = {
            path.relative_to(KB_ROOT).as_posix(): path.read_text(
                encoding="utf-8"
            )
            for directory in ("strategies", "combinations")
            for path in sorted((KB_ROOT / directory).glob("*.md"))
            if path.name.lower() != "readme.md"
        }

    def mapping_bounds(self, text):
        """(mapping start, next top-level heading) or None if absent."""
        start = text.find(MAPPING_HEADING)
        if start < 0:
            return None
        body = text[start + len(MAPPING_HEADING) :]
        next_heading = re.search(r"^## ", body, re.M)
        end = start + len(MAPPING_HEADING) + (
            next_heading.start() if next_heading else len(body)
        )
        return start, end

    def test_scoped_documents_carry_a_mapping(self):
        missing = sorted(
            name
            for name in SCOPED_DOCS
            if self.mapping_bounds(self.docs.get(name, "")) is None
        )
        self.assertEqual(missing, [])

    def test_mapping_sits_under_implementation_notes(self):
        checked = 0
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            checked += 1
            impl = text.find("\n## Implementation Notes\n")
            self.assertGreaterEqual(
                impl, 0, f"{name}: mapping without Implementation Notes"
            )
            body_start = impl + len("\n## Implementation Notes\n")
            next_heading = re.search(r"^## ", text[body_start:], re.M)
            self.assertIsNotNone(
                next_heading, f"{name}: no heading after Implementation Notes"
            )
            next_start = body_start + next_heading.start()
            self.assertLess(impl, bounds[0], name)
            self.assertLess(bounds[0], next_start, name)
            self.assertLess(bounds[0], bounds[1], name)
        self.assertEqual(checked, len(SCOPED_DOCS))

    def test_mapping_atom_names_are_registered(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]]
            for atom in ATOM.findall(mapping):
                self.assertIn(atom, self.allowed, f"{name}: {atom}")

    def test_mapping_text_has_no_blackwell_or_ada_atom_names(self):
        # Pre-existing Code Examples may cite Blackwell atoms; the newly
        # added mapping text must not, because CUTLASS 3.5.1 lacks them.
        forbidden = re.compile(r"SM(?:100|120)_[A-Za-z0-9_]+")
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            self.assertEqual(
                forbidden.findall(text[bounds[0] : bounds[1]]),
                [],
                f"{name}: forbidden atom name in the CuTe mapping",
            )
