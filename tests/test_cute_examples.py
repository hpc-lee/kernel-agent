import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents import cute_examples, cute_index

EXAMPLE = """\
#include <cute/tensor.hpp>
#include <cstdio>
__global__ void my_kernel(float* a) {
  using namespace cute;
  auto tiled_mma = make_tiled_mma(
      SM90_64x64x16_F16F16F16_SS<GMMA::Major::K, GMMA::Major::K>{});
  auto thr = tiled_mma.get_slice(threadIdx.x);
  auto tA = thr.partition_A(a);
  gemm(tiled_mma, tA, tA, tA);
  printf("noise");
  <<<1, 1>>>;
}
"""


class CuteExampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.include = self.root / "include"
        (self.include / "cute").mkdir(parents=True)
        self.env = patch.dict(
            os.environ, {"CUTLASS_INCLUDE": str(self.include)}
        )
        self.env.start()
        self.cache_patch = patch.object(
            cute_examples, "CACHE_DIR", self.root / "cache"
        )
        self.cache_patch.start()
        cute_index._discover.cache_clear()

    def tearDown(self):
        cute_index._discover.cache_clear()
        self.cache_patch.stop()
        self.env.stop()
        self.tmp.cleanup()

    def write(self, rel, text=EXAMPLE):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_examples_cute_tutorial_is_found(self):
        self.write("examples/cute/tutorial/x.cu")
        text, provenance = cute_examples.reference_for("sm_90a")
        self.assertTrue(text)
        self.assertEqual(
            provenance, "examples/cute/tutorial/x.cu:3-12"
        )
        self.assertIn("make_tiled_mma", text)
        self.assertIn("gemm(", text)
        self.assertNotIn("printf", text)
        self.assertNotIn("<<<", text)
        self.assertLessEqual(len(text.splitlines()), 60)

    def test_different_tile_in_the_same_family_is_accepted(self):
        self.write("examples/cute/tutorial/a.cu")
        text, provenance = cute_examples.reference_for(
            "sm_90a", ["SM90_64x128x8_F32TF32TF32_SS_TN"]
        )
        self.assertTrue(text)
        self.assertEqual(
            provenance, "examples/cute/tutorial/a.cu:3-12"
        )
        self.assertIn("SM90_64x64x16_F16F16F16_SS", text)
        self.assertNotIn("SM90_64x128x8_F32TF32TF32_SS_TN", text)
        self.assertLessEqual(len(text.splitlines()), 60)

    def test_other_architecture_is_rejected(self):
        self.write(
            "examples/cute/tutorial/b.cu",
            EXAMPLE.replace(
                "SM90_64x64x16_F16F16F16_SS"
                "<GMMA::Major::K, GMMA::Major::K>",
                "SM80_16x8x8_F32TF32TF32F32_TN",
            ),
        )
        with patch.object(cute_examples, "logger") as logger:
            text, provenance = cute_examples.reference_for(
                "sm_90a", ["SM90_64x128x8_F32TF32TF32_SS_TN"]
            )
        self.assertEqual((text, provenance), ("", ""))
        logger.info.assert_called_with(
            "no usage reference on this host"
        )

    def test_the_function_holding_the_same_family_atom_wins(self):
        self.write(
            "examples/cute/tutorial/d.cu",
            "#include <cute/tensor.hpp>\n"
            "__global__ void first(float* a) {\n"
            "  using namespace cute;\n"
            "  auto atom = SM90_64x64x16_F16F16F16_SS"
            "<GMMA::Major::K, GMMA::Major::K>{};\n"
            "  gemm(atom, a, a, a);\n"
            "}\n"
            "__global__ void second(float* a) {\n"
            "  a[0] = 0.0f;\n"
            "}\n",
        )
        text, provenance = cute_examples.reference_for(
            "sm_90a", ["SM90_64x128x8_F32TF32TF32_SS_TN"]
        )
        self.assertTrue(text)
        self.assertEqual(
            provenance, "examples/cute/tutorial/d.cu:2-6"
        )
        self.assertIn("first", text)
        self.assertNotIn("second", text)

    def test_test_unit_cute_is_also_scanned(self):
        self.write("test/unit/cute/y.cu")
        text, provenance = cute_examples.reference_for("sm_90a")
        self.assertTrue(text)
        self.assertTrue(
            provenance.startswith("test/unit/cute/y.cu:")
        )

    def test_empty_tree_returns_empty_and_logs(self):
        with patch.object(cute_examples, "logger") as logger:
            text, provenance = cute_examples.reference_for("sm_90a")
        self.assertEqual((text, provenance), ("", ""))
        logger.info.assert_called_with(
            "no usage reference on this host"
        )

    def test_no_same_generation_example_returns_empty(self):
        self.write("examples/cute/tutorial/x.cu")
        with patch.object(cute_examples, "logger") as logger:
            text, provenance = cute_examples.reference_for("sm_103a")
        self.assertEqual((text, provenance), ("", ""))
        logger.info.assert_called_with(
            "no usage reference on this host"
        )

    def test_render_is_deterministic_across_a_cache_clear(self):
        self.write("examples/cute/tutorial/x.cu")
        first = cute_examples.reference_for("sm_90a")
        shutil.rmtree(self.root / "cache")
        second = cute_examples.reference_for("sm_90a")
        self.assertEqual(first, second)


    def test_key_calls_survive_a_long_kernel(self):
        lines = [
            "#include <cute/tensor.hpp>",
            "#include <cstdio>",
            "__global__ void big(float* a) {",
        ]
        lines += [f"  float x{i} = a[{i}];" for i in range(20)]
        lines.append(
            "  auto tiled_mma = make_tiled_mma("
            "SM90_64x64x16_F16F16F16_SS"
            "<GMMA::Major::K, GMMA::Major::K>{});"
        )
        lines += [f"  x{i} = x{i} + 1.0f;" for i in range(150)]
        lines.append("  gemm(tiled_mma, a, a, a);")
        lines += ["  a[0] = x0;", "}"]
        self.write(
            "examples/cute/tutorial/e.cu", "\n".join(lines)
        )
        fragment, provenance = cute_examples.reference_for("sm_90a")
        self.assertTrue(fragment)
        self.assertTrue(provenance)
        self.assertIn("gemm(", fragment)
        self.assertIn("make_tiled_mma", fragment)
        self.assertIn("// ...", fragment)
        self.assertLessEqual(len(fragment.splitlines()), 60)
        self.assertNotIn("#include <cstdio>", fragment)
        self.assertIn("#include <cute/tensor.hpp>", fragment)

    def test_copy_only_example_still_returns(self):
        self.write(
            "examples/cute/tutorial/f.cu",
            "#include <cute/tensor.hpp>\n"
            "__global__ void copy_only(float* a) {\n"
            "  auto atom = SM90_TMA_LOAD{};\n"
            "  copy(atom, a, a);\n"
            "}\n",
        )
        fragment, provenance = cute_examples.reference_for("sm_90a")
        self.assertTrue(fragment)
        self.assertTrue(provenance)
        self.assertIn("copy(", fragment)
        self.assertLessEqual(len(fragment.splitlines()), 60)

    def test_only_cute_headers_are_kept(self):
        self.write("examples/cute/tutorial/g.cu")
        fragment, _ = cute_examples.reference_for("sm_90a")
        self.assertIn("#include <cute/tensor.hpp>", fragment)
        self.assertNotIn("#include <cstdio>", fragment)

    def test_pre_window_fragment_cache_is_ignored(self):
        self.write("examples/cute/tutorial/x.cu")
        _, key = cute_examples._load_index(self.root)
        old_digest = hashlib.sha1(
            f"{key}|90|sm_90a|".encode("utf-8")
        ).hexdigest()[:16]
        cache = (
            self.root
            / "cache"
            / key
            / f"fragment_{old_digest}.json"
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(
                {"text": "STALE", "provenance": "old"}
            ),
            encoding="utf-8",
        )
        text, provenance = cute_examples.reference_for("sm_90a")
        self.assertNotEqual(text, "STALE")
        self.assertIn("gemm(", text)
        self.assertNotEqual(provenance, "old")

    def test_file_cap_warns_and_keeps_the_path_order(self):
        for name in ("a.cu", "b.cu", "c.cu"):
            self.write(f"examples/cute/tutorial/{name}")
        with patch.object(cute_examples, "_MAX_FILES", 2), \
                patch.object(cute_examples, "logger") as logger:
            entries, _ = cute_examples._load_index(self.root)
        self.assertEqual(len(entries), 2)
        logger.warning.assert_called()


if __name__ == "__main__":
    unittest.main()
