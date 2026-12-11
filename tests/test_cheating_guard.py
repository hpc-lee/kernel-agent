import unittest

from src.agents import cheating_guard


class CheatingGuardTests(unittest.TestCase):
    def test_cutlass_symbol_is_c14(self):
        reason = cheating_guard.check("cutlass::half_t x;")
        self.assertIsNotNone(reason)
        self.assertIn("C14", reason)

    def test_cute_symbol_is_c14(self):
        reason = cheating_guard.check("auto t = cute::make_tensor(p, l);")
        self.assertIsNotNone(reason)
        self.assertIn("C14", reason)

    def test_cute_include_is_c14(self):
        reason = cheating_guard.check("#include <cute/tensor.hpp>")
        self.assertIsNotNone(reason)
        self.assertIn("C14", reason)

    def test_cutlass_include_is_c14(self):
        reason = cheating_guard.check(
            "#include <cutlass/gemm/device/gemm.h>"
        )
        self.assertIsNotNone(reason)
        self.assertIn("C14", reason)

    def test_plain_cuda_is_clean(self):
        self.assertIsNone(
            cheating_guard.check(
                "__global__ void k(float* x) { x[0] = 1.0f; }\n"
            )
        )

    def test_words_containing_cute_are_not_hits(self):
        self.assertIsNone(
            cheating_guard.check("// execute the kernel\nkernel<<<1, 1>>>();\n")
        )


if __name__ == "__main__":
    unittest.main()
