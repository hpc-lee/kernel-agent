import tempfile
import unittest
from pathlib import Path

from src.agents.errors import ProtocolError
from src.agents.protocol import (
    e2e_geomean,
    find_kernel_launch_header,
    find_kernel_names,
    has_passed,
    parse_bench_lines,
)


class PassedAndBenchTests(unittest.TestCase):
    def test_has_passed(self):
        self.assertTrue(has_passed("noise\npassed\n"))
        self.assertTrue(has_passed("passed: 18 shapes\n"))
        self.assertFalse(has_passed("FAIL x\nfailed: 1/2\n"))

    def test_parse_bench_lines(self):
        stdout = (
            'BENCH_LINE {"key": "s1", "e2e_ms": 1.0}\n'
            'BENCH_LINE {"key": "s2", "e2e_ms": 4.0}\n'
        )
        bench = parse_bench_lines(stdout)
        self.assertEqual(set(bench), {"s1", "s2"})
        self.assertAlmostEqual(e2e_geomean(bench), 2.0)

    def test_invalid_bench_line(self):
        with self.assertRaises(ProtocolError):
            parse_bench_lines('BENCH_LINE {"key": "s1", "e2e_ms": 0}\n')
        with self.assertRaises(ProtocolError):
            parse_bench_lines("no bench records\n")


class KernelNameAndHeaderTests(unittest.TestCase):
    def test_find_kernel_names(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".cu", delete=False
        ) as handle:
            handle.write(
                "__global__ void k1(float* x) {}\n"
                "int main() { k2<<<1, 1>>>(); return 0; }\n"
            )
            path = Path(handle.name)
        try:
            names = set(find_kernel_names(path))
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(names, {"k1", "k2"})

    def test_find_missing_kernel_names(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".cu", delete=False
        ) as handle:
            handle.write("int main() { return 0; }\n")
            path = Path(handle.name)
        try:
            with self.assertRaises(ProtocolError):
                find_kernel_names(path)
        finally:
            path.unlink(missing_ok=True)

    def test_find_launch_header(self):
        header = "void launch_gpu_implementation(float* a, int n);"
        self.assertEqual(find_kernel_launch_header(header), header)

    def test_launch_header_missing_or_multiple(self):
        with self.assertRaises(ProtocolError):
            find_kernel_launch_header("int main() { return 0; }")
        with self.assertRaises(ProtocolError):
            find_kernel_launch_header(
                "void launch_gpu_implementation(int);\n"
                "void launch_gpu_implementation(float);\n"
            )


if __name__ == "__main__":
    unittest.main()
