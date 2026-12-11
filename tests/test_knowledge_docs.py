import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT = REPO_ROOT / "knowledge_base"
VERIFIED_ATOMS_PATH = Path(__file__).with_name("verified_cute_atoms.txt")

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
        cls.verified = {
            line.strip()
            for line in VERIFIED_ATOMS_PATH.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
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

    def test_mapping_atom_names_are_verified(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]]
            for atom in ATOM.findall(mapping):
                self.assertIn(atom, self.verified, f"{name}: {atom}")
