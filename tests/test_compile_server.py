import unittest

from src.servers.compile import (
    build_lint_command,
    clip_error_output,
    extract_arch_version,
    split_files_for_compilation,
)
from src.servers.gpu import binary_argv


class ExtractArchVersionTests(unittest.TestCase):
    def test_plain_arch(self):
        self.assertEqual(extract_arch_version("sm_86"), "86")
        self.assertEqual(extract_arch_version("sm_120"), "120")

    def test_arch_with_a_suffix(self):
        self.assertEqual(extract_arch_version("sm_90a"), "90a")
        self.assertEqual(extract_arch_version("sm_100a"), "100a")
        self.assertEqual(extract_arch_version("sm_103a"), "103a")
        self.assertEqual(extract_arch_version("sm_120a"), "120a")

    def test_invalid(self):
        for sm in ("90", "sm_40", "sm_90x", "sm_", "sm_90aa"):
            with self.subTest(sm=sm):
                with self.assertRaises(ValueError):
                    extract_arch_version(sm)


class LintCommandTests(unittest.TestCase):
    def test_lint_is_frontend_ptx_only(self):
        cmd = build_lint_command("86")
        self.assertIn("-std=c++17", cmd)
        self.assertIn("-arch=sm_86", cmd)
        self.assertIn("-ptx", cmd)
        self.assertIn("-o lint.ptx", cmd)
        # No full compile: neither an object file nor ptxas.
        self.assertNotIn(" -c ", cmd)
        self.assertNotIn("lint.o", cmd)
        self.assertIn("cuda_model.cu", cmd)


class ClipErrorOutputTests(unittest.TestCase):
    def test_short_text_unchanged(self):
        self.assertEqual(clip_error_output("short error", limit=100), "short error")

    def test_keeps_head_and_tail(self):
        text = "HEAD" + "x" * 1000 + "TAIL"
        clipped = clip_error_output(text, limit=120)
        self.assertTrue(clipped.startswith("HEAD"))
        self.assertTrue(clipped.endswith("TAIL"))
        self.assertIn("truncated", clipped)
        self.assertLessEqual(len(clipped), 140)


class SplitFilesTests(unittest.TestCase):
    DRIVER = (
        "#include <torch/torch.h>\n"
        "void launch_gpu_implementation(void* output, void* A, int64_t N);\n"
    )
    DRIVER_TORCH_DECL = (
        "#include <torch/torch.h>\n"
        "void launch_gpu_implementation(torch::Tensor output, at::Tensor A);\n"
    )

    def test_raw_pointer_entry_keeps_torch_out_of_the_kernel_tu(self):
        main_text, header_text, cuda_text = split_files_for_compilation(
            self.DRIVER, "__global__ void k() {}\n"
        )
        self.assertIn("#include <cstdint>", header_text)
        self.assertNotIn("torch/torch.h", header_text)
        self.assertIn("#include <torch/torch.h>", main_text)
        self.assertIn('#include "cuda_model.cuh"', cuda_text)

    def test_torch_typed_entry_keeps_the_torch_include(self):
        _, header_text, _ = split_files_for_compilation(
            self.DRIVER_TORCH_DECL, "__global__ void k() {}\n"
        )
        self.assertIn("#include <torch/torch.h>", header_text)


class BinaryArgvTests(unittest.TestCase):
    def test_plain_binary_uses_an_argv_list(self):
        self.assertEqual(binary_argv("/tmp/x", []), ["/tmp/x"])
        self.assertEqual(
            binary_argv("/tmp/x", ["--flag", "a b"]),
            ["/tmp/x", "--flag", "a b"],
        )

    def test_prefix_command_stays_a_quoted_shell_string(self):
        command = binary_argv(
            "/tmp/x", ["--flag", "a b"], "NVIDIA_TF32_OVERRIDE=0 ncu"
        )
        self.assertIsInstance(command, str)
        self.assertIn("ncu", command)
        self.assertIn("/tmp/x", command)
        self.assertIn("'a b'", command)


if __name__ == "__main__":
    unittest.main()
