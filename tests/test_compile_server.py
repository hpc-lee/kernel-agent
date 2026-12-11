from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import src.servers.compile as compile_server
from src.agents.cute_index import CuteIndexError
from src.servers.compile import (
    build_cmake_command,
    build_lint_command,
    clip_error_output,
    extract_arch_version,
    lint_include_flags,
    split_files_for_compilation,
)
from src.servers.gpu import binary_argv


class IncludePathTests(unittest.TestCase):
    def setUp(self):
        compile_server._CUTLASS_INCLUDE_WARNED = False

    def test_lint_include_flags_has_repo_and_cutlass(self):
        with patch.object(
            compile_server,
            "discover_include",
            return_value=Path("/tmp/cutlass-include"),
        ):
            flags = lint_include_flags()
        self.assertIn(
            f"-I{compile_server.REPO_INCLUDE}", flags
        )
        self.assertIn("-I/tmp/cutlass-include", flags)

    def test_missing_cutlass_logs_one_warning_and_keeps_repo(self):
        with patch.object(
            compile_server,
            "discover_include",
            side_effect=CuteIndexError("missing"),
        ), patch.object(compile_server.logger, "warning") as warning:
            first = lint_include_flags()
            second = lint_include_flags()
        self.assertIn(
            f"-I{compile_server.REPO_INCLUDE}", first
        )
        self.assertIn(
            f"-I{compile_server.REPO_INCLUDE}", second
        )
        self.assertEqual(warning.call_count, 1)

    def test_build_cmake_command_has_both_defines(self):
        with patch.object(
            compile_server,
            "discover_include",
            return_value=Path("/tmp/cutlass-include"),
        ):
            command = build_cmake_command(
                Path("/tmp/kab"), "86"
            )
        self.assertIn(
            f"-DKA_REPO_INCLUDE={compile_server.REPO_INCLUDE}",
            command,
        )
        self.assertIn(
            "-DCUTLASS_INCLUDE_DIR=/tmp/cutlass-include", command
        )

    def test_cmake_lists_guard_missing_include_dirs(self):
        cmake = (
            Path(__file__).resolve().parents[1]
            / "src/servers/cuda_env/CMakeLists.txt"
        )
        text = cmake.read_text(encoding="utf-8")
        self.assertIn("if(KA_REPO_INCLUDE AND EXISTS", text)
        self.assertIn("if(CUTLASS_INCLUDE_DIR AND EXISTS", text)
        self.assertIn("target_include_directories", text)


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
    def tearDown(self):
        compile_server._DEVICE_SYNTAX_ONLY = None

    def test_lint_falls_back_to_ptx_on_cuda_11(self):
        with patch.object(
            compile_server,
            "nvcc_supports_device_syntax_only",
            return_value=False,
        ):
            cmd = build_lint_command("86")
        self.assertIn("-std=c++17", cmd)
        self.assertIn("-arch=sm_86", cmd)
        self.assertIn("-ptx", cmd)
        self.assertIn("-o lint.ptx", cmd)
        # No full compile: neither an object file nor ptxas.
        self.assertNotIn(" -c ", cmd)
        self.assertNotIn("lint.o", cmd)
        self.assertNotIn("-fdevice-syntax-only", cmd)
        self.assertIn("cuda_model.cu", cmd)

    def test_lint_uses_device_syntax_only_when_supported(self):
        with patch.object(
            compile_server,
            "nvcc_supports_device_syntax_only",
            return_value=True,
        ):
            cmd = build_lint_command("90")
        self.assertIn("-fdevice-syntax-only", cmd)
        self.assertIn(" -c ", cmd)
        self.assertIn("-o lint.o", cmd)
        self.assertIn("-arch=sm_90", cmd)
        self.assertNotIn("-ptx", cmd)

    def test_unknown_option_probe_falls_back_to_ptx(self):
        fake = SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="nvcc fatal   : Unknown option '-fdevice-syntax-only'",
        )
        compile_server._DEVICE_SYNTAX_ONLY = None
        with patch.object(compile_server.subprocess, "run", return_value=fake):
            self.assertFalse(compile_server.nvcc_supports_device_syntax_only())
            cmd = build_lint_command("86")
        self.assertIn("-ptx", cmd)
        self.assertNotIn("-fdevice-syntax-only", cmd)

    def test_supported_probe_uses_device_syntax_only(self):
        fake = SimpleNamespace(returncode=0, stdout="", stderr="")
        compile_server._DEVICE_SYNTAX_ONLY = None
        with patch.object(compile_server.subprocess, "run", return_value=fake):
            self.assertTrue(compile_server.nvcc_supports_device_syntax_only())
            self.assertEqual(
                compile_server.lint_check_mode(), "device-syntax-only"
            )
            cmd = build_lint_command("90")
        self.assertIn("-fdevice-syntax-only -c", cmd)
        self.assertNotIn("-ptx", cmd)

    def test_probe_runs_once_and_is_cached(self):
        fake = SimpleNamespace(returncode=0, stdout="", stderr="")
        compile_server._DEVICE_SYNTAX_ONLY = None
        with patch.object(
            compile_server.subprocess, "run", return_value=fake
        ) as run:
            self.assertTrue(compile_server.nvcc_supports_device_syntax_only())
            self.assertTrue(compile_server.nvcc_supports_device_syntax_only())
        self.assertEqual(run.call_count, 1)

    def test_probe_exception_falls_back_to_ptx(self):
        compile_server._DEVICE_SYNTAX_ONLY = None
        with patch.object(
            compile_server.subprocess,
            "run",
            side_effect=FileNotFoundError("nvcc"),
        ):
            self.assertFalse(compile_server.nvcc_supports_device_syntax_only())
        self.assertEqual(compile_server.lint_check_mode(), "ptx")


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
