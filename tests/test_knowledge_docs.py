import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT = REPO_ROOT / "knowledge_base"
VERIFIED_ATOMS_PATH = Path(__file__).with_name("verified_cute_atoms.txt")
TEMPLATED_ATOMS_PATH = Path(__file__).with_name("templated_cute_atoms.txt")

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
# Non-template atoms that are legal as bare names in a table cell.
BARE_TABLE_ATOMS = {
    "SM80_16x8x8_F32TF32TF32F32_TN",
    "SM80_16x8x16_F32F16F16F32_TN",
    "SM90_TMA_LOAD",
    "SM90_TMA_LOAD_MULTICAST",
    "SM90_TMA_STORE",
    "SM100_TMA_2SM_LOAD",
    "SM100_UTCCP_4x32dp128bit",
    "SM100_UTCCP_4x32dp128bit_2cta",
}
ARCH_FAMILIES = (
    (re.compile(r"sm_8\d", re.I), "sm_8x"),
    (re.compile(r"sm_9\d", re.I), "sm_9x"),
    (re.compile(r"sm_10\d", re.I), "sm_10x"),
    (re.compile(r"sm_12\d", re.I), "sm_12x"),
)
GPU_MODELS = re.compile(
    r"\b(?:A40|A100|H100|H200|H800|B100|B200|B300|L40S?|RTX)\b",
    re.I,
)
# SM90 atoms without a _TN/_NT suffix (F16/BF16/F8) have no default
# GMMA::Major template arguments.  SM100/SM120 use other template families
# and are deliberately outside this rule.
NO_DEFAULT_MAJOR = re.compile(
    r"^SM90_\d+x\d+x\d+_F\w+_(?:SS|RS)$"
)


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
        cls.templated = []
        for line in TEMPLATED_ATOMS_PATH.read_text(
            encoding="utf-8"
        ).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            atom, form = line.split("|", 1)
            cls.templated.append((atom.strip(), form.strip()))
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

    def test_document_atom_names_are_verified(self):
        for name, text in self.docs.items():
            for atom in ATOM.findall(text):
                self.assertIn(atom, self.verified, f"{name}: {atom}")

    def test_non_suffix_sm90_atoms_carry_explicit_major_axes(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]]
            for match in ATOM.finditer(mapping):
                atom = match.group(0)
                if not NO_DEFAULT_MAJOR.match(atom):
                    continue
                self.assertTrue(
                    mapping[match.end() :].startswith("<GMMA::Major::"),
                    f"{name}: {atom} needs explicit GMMA::Major arguments",
                )

    def test_table_atoms_are_constructible(self):
        for name, text in self.docs.items():
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.lstrip().startswith("|"):
                    continue
                for match in ATOM.finditer(line):
                    atom = match.group(0)
                    if atom in BARE_TABLE_ATOMS:
                        continue
                    following = line[match.end() :].lstrip()[:1]
                    self.assertIn(
                        following,
                        ("{", "<"),
                        f"{name}:{line_number}: {atom} must be a "
                        "constructible expression",
                    )

    def test_templated_atoms_are_instantiated(self):
        patterns = {}
        for name, text in self.docs.items():
            for line_number, line in enumerate(text.splitlines(), 1):
                for atom, form in self.templated:
                    pattern = patterns.get(atom)
                    if pattern is None:
                        pattern = re.compile(
                            rf"\b{re.escape(atom)}\b"
                        )
                        patterns[atom] = pattern
                    for match in pattern.finditer(line):
                        window = line[match.end() : match.end() + 40]
                        self.assertIn(
                            form,
                            window,
                            f"{name}:{line_number}: {atom} must be "
                            f"followed by {form!r}",
                        )

    def test_version_floor_labels_match_the_facts(self):
        for name, text in self.docs.items():
            for line in text.splitlines():
                if "sm_100a" in line:
                    self.assertNotIn(
                        "CUTLASS 4.x", line, f"{name}: {line}"
                    )
                    if "CUTLASS" in line:
                        self.assertIn("3.8+", line, f"{name}: {line}")
                if "sm_120" in line and "CUTLASS" in line:
                    self.assertIn("4.x", line, f"{name}: {line}")

    def test_mapping_spans_multiple_architectures(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]]
            families = {
                label
                for pattern, label in ARCH_FAMILIES
                if pattern.search(mapping)
            }
            self.assertGreaterEqual(
                len(families),
                2,
                f"{name}: expected at least two arch families, got {families}",
            )

    def test_mapping_documents_describe_stages_not_copyable_calls(self):
        forbidden = (
            "gemm(tiled_mma",
            "partition_fragment_A(",
            "partition_fragment_B(",
            "partition_fragment_C(",
            "make_fragment_A(",
            "make_fragment_B(",
            "cp_async_wait<",
            "make_tiled_mma(",
            "make_tma_atom(",
            "make_tiled_copy(",
            "partition_A(",
            "partition_B(",
        )
        for name in sorted(SCOPED_DOCS):
            text = self.docs[name]
            for pattern in forbidden:
                self.assertNotIn(
                    pattern, text, f"{name}: {pattern}"
                )

    def test_mapping_has_a_fallback_bullet(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]].lower()
            self.assertTrue(
                "no tensor-core" in mapping or "no tma" in mapping,
                f"{name}: missing fallback bullet",
            )

    def test_mapping_has_no_gpu_model_names(self):
        for name, text in self.docs.items():
            bounds = self.mapping_bounds(text)
            if bounds is None:
                continue
            mapping = text[bounds[0] : bounds[1]]
            self.assertEqual(
                GPU_MODELS.findall(mapping),
                [],
                f"{name}: GPU model name in the mapping",
            )
