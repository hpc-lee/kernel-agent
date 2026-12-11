import argparse
import asyncio
from contextlib import asynccontextmanager
import os
import re
import subprocess
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response
from pathlib import Path
import logging
import shutil
import tempfile
import uuid
import uvicorn
import sysconfig

from .server_logging import get_log_config
from .utils.process_management import safe_kill_process
from ..agents.cute_index import CuteIndexError, discover_include
from ..agents.execution import inject_stability_stress
from ..agents.protocol import find_kernel_launch_header

logger = logging.getLogger("uvicorn")

REPO_INCLUDE = Path(__file__).resolve().parents[2] / "include"
_CUTLASS_INCLUDE_WARNED = False


def _cutlass_include() -> str | None:
    global _CUTLASS_INCLUDE_WARNED
    try:
        return str(discover_include())
    except CuteIndexError as exc:
        if not _CUTLASS_INCLUDE_WARNED:
            logger.warning(
                "CUTLASS headers not found for compile includes: %s", exc
            )
            _CUTLASS_INCLUDE_WARNED = True
        return None

QUEUE = asyncio.Queue()
CUDA_ENV_PATH = Path(__file__).parent / "cuda_env"
ENV_VARS = os.environ.copy()


def get_cmake_prefix_path() -> str:
    # Imported lazily so the agent and its unit tests do not require torch;
    # only a running compile server builds against it.
    from torch.utils import cmake_prefix_path

    return f'"{cmake_prefix_path};{sysconfig.get_path("include")}"'


def extract_arch_version(sm_version: str) -> str:
    """Return the nvcc arch suffix, preserving the Hopper/Blackwell ``a``."""
    match = re.fullmatch(r"sm_(\d+)(a?)", sm_version)
    if not match:
        raise ValueError(f"Invalid sm version format: {sm_version}")
    base, suffix = match.groups()
    if int(base) < 50:
        raise ValueError(f"Invalid sm version: {sm_version}")
    return base + suffix


_MAX_SERVICE_ERROR_CHARS = 64000
# Only a pathological build log approaches this cap; real logs are far
# smaller. It exists so one bad request cannot write gigabytes.
_MAX_VERBATIM_ERROR_CHARS = 4_000_000


def clip_error_output(
    text: str, limit: int = _MAX_SERVICE_ERROR_CHARS
) -> str:
    """Bound service error payloads while keeping both head and tail."""
    if len(text) <= limit:
        return text
    marker = "\n... (truncated) ...\n"
    keep = limit - len(marker)
    if keep <= 0:
        return text[:limit]
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def write_compilation_files(
    work_dir: Path, main_file_text: str, cuda_file_text: str
) -> tuple[Path, Path, Path]:
    main_fp_out = work_dir / "main.cpp"
    header_fp_out = work_dir / "cuda_model.cuh"
    cuda_fp_out = work_dir / "cuda_model.cu"

    main_text, header_text, cuda_text = split_files_for_compilation(
        main_file_text, cuda_file_text
    )

    main_fp_out.write_text(main_text)
    header_fp_out.write_text(header_text)
    cuda_fp_out.write_text(cuda_text)

    return main_fp_out, header_fp_out, cuda_fp_out


def build_cmake_command(
    sm_build_dir: Path,
    arch_version: str,
    build_type: str = "Release",
) -> str:
    flags = [
        f"-DKA_REPO_INCLUDE={REPO_INCLUDE}",
    ]
    cutlass = _cutlass_include()
    if cutlass is not None:
        flags.append(f"-DCUTLASS_INCLUDE_DIR={cutlass}")
    return (
        f"mkdir -p {sm_build_dir} && cd {sm_build_dir} && "
        f"cmake -DCMAKE_PREFIX_PATH={get_cmake_prefix_path()} "
        f"-DCMAKE_BUILD_TYPE={build_type} "
        f'-DGPU_ARCH_VERSION="{arch_version}" '
        + " ".join(flags)
        + " .."
    )


@asynccontextmanager
async def lifespan(app):
    logger.info(
        f"Started compilation server on {args.host}:{args.port} with {args.num_workers} workers"
    )
    # One-time nvcc feature probe, cached for the whole process; doing it at
    # startup keeps the first /lint request from blocking on the subprocess.
    logger.info(f"/lint front-end check mode: {lint_check_mode()}")
    _ = asyncio.create_task(start_workers(args.num_workers, args.compile_debug))
    yield
    free_cuda_envs()


APP = FastAPI(lifespan=lifespan)


def get_cuda_env_root(thread_id: int) -> Path:
    path = ENV_DIR / f"cuda_eval_{thread_id}"
    if not path.exists():
        setup_cuda_envs(path)
    assert path.exists()
    return path


def setup_cuda_envs(directory: Path):
    shutil.copytree(CUDA_ENV_PATH, directory)
    logger.info(f"Set up CUDA environment at {directory}")


def free_cuda_envs():
    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    logger.info("Cleaned up CUDA environment")


def split_files_for_compilation(
    main_file_text: str, cuda_file_text: str
) -> tuple[str, str, str]:
    """Split the driver and kernel sources into two compilable units."""
    header_file_text = ""

    try:
        header_decl = find_kernel_launch_header(main_file_text)
    except Exception as e:
        raise CompilationError(f"Failed to find kernel launch header: {e}")

    main_file_text = main_file_text.replace(header_decl, "")

    # The kernel TU includes this header too. torch/torch.h costs ~45 s of
    # nvcc host compilation per candidate; include it only when the declaration
    # itself uses a torch/at type (generated kernels use raw pointers).
    torch_include = (
        "#include <torch/torch.h>\n"
        if re.search(r"\b(?:torch|at|c10)::", header_decl)
        else ""
    )
    header_file_text = "#include <cstdint>\n" + torch_include + header_decl + "\n"

    main_file_text = f'#include "cuda_model.cuh"\n{main_file_text}'
    cuda_file_text = f'#include "cuda_model.cuh"\n{cuda_file_text}'

    cuda_file_text = cuda_file_text.replace(
        "inline void launch_gpu_implementation", "void launch_gpu_implementation"
    ).replace('extern "C"', "")

    return main_file_text, header_file_text, cuda_file_text


class CompilationError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)


def split_files_for_lint(
    main_file_text: str, cuda_file_text: str
) -> tuple[str, str]:
    """Prepare the kernel TU for a fast nvcc syntax/compile check.

    The lint header intentionally omits torch: kernels operate on raw pointers,
    so a cstdint-only header is enough and keeps lint latency low.
    """
    try:
        header_decl = find_kernel_launch_header(main_file_text)
    except Exception as e:
        raise CompilationError(f"Failed to find kernel launch header: {e}")

    header_text = "#include <cstdint>\n" + header_decl + "\n"
    cuda_text = f'#include "cuda_model.cuh"\n{cuda_file_text}'
    cuda_text = cuda_text.replace(
        "inline void launch_gpu_implementation", "void launch_gpu_implementation"
    ).replace('extern "C"', "")
    return header_text, cuda_text


def lint_include_flags() -> str:
    """Include paths for torch/python plus the repo/CUTLASS headers."""
    paths = []
    abi = None
    try:
        from torch.utils.cpp_extension import include_paths
        import torch

        paths = include_paths() + [sysconfig.get_path("include")]
        abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    except Exception:
        pass
    paths.append(str(REPO_INCLUDE))
    cutlass = _cutlass_include()
    if cutlass is not None:
        paths.append(cutlass)
    flags = " ".join(f"-I{p}" for p in paths)
    if abi is not None:
        flags += f" -D_GLIBCXX_USE_CXX11_ABI={abi}"
    return flags


# Cached result of the one-time nvcc feature probe. CUDA 12 supports the
# purest device front-end check (-fdevice-syntax-only); CUDA 11.8 does not.
_DEVICE_SYNTAX_ONLY: bool | None = None


def _probe_device_syntax_only() -> bool:
    """Run one tiny nvcc compile to see whether the flag is accepted."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe.cu"
            out = Path(tmp) / "probe.o"
            src.write_text("__global__ void probe_kernel() {}\n")
            proc = subprocess.run(
                ["nvcc", "-fdevice-syntax-only", "-c", str(src), "-o", str(out)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                return True
            logger.info(
                "nvcc rejected -fdevice-syntax-only: %s",
                (proc.stderr or proc.stdout or "").strip()[:200],
            )
            return False
    except Exception as exc:  # missing toolkit, timeout, ...
        logger.info("nvcc -fdevice-syntax-only probe failed: %s", exc)
        return False


def nvcc_supports_device_syntax_only() -> bool:
    """Probe once per process and cache the result."""
    global _DEVICE_SYNTAX_ONLY
    if _DEVICE_SYNTAX_ONLY is None:
        _DEVICE_SYNTAX_ONLY = _probe_device_syntax_only()
    return _DEVICE_SYNTAX_ONLY


def lint_check_mode() -> str:
    """Name of the front-end check selected for this process."""
    return (
        "device-syntax-only"
        if nvcc_supports_device_syntax_only()
        else "ptx"
    )


def build_lint_command(arch_version: str) -> str:
    """Front-end-only syntax check: no ptxas, host code not checked.

    CUDA 12 answers ``-fdevice-syntax-only`` (device front end only, the
    purest check). CUDA 11.8 has neither that flag nor ``-fsyntax-only``
    (nvcc reports "Unknown option"), so fall back to ``-ptx``: the front end
    plus PTX generation, still no ptxas, host code discarded. Both modes keep
    the same include flags, arch and diagnostics parsing.
    """
    flags = (
        f"nvcc {lint_include_flags()} -std=c++17 "
        f"-arch=sm_{arch_version}"
    )
    if nvcc_supports_device_syntax_only():
        return f"{flags} -fdevice-syntax-only -c cuda_model.cu -o lint.o"
    return f"{flags} -ptx cuda_model.cu -o lint.ptx"


async def exec_compilation(
    job_name: str,
    main_file_text: str,
    cuda_file_text: str,
    sm_version: str,
    worker_id: int,
    timeout=360,
) -> bytes:
    """Build main.cpp + cuda_model.cu in the worker env and return the binary."""
    work_dir = get_cuda_env_root(worker_id)
    write_compilation_files(work_dir, main_file_text, cuda_file_text)

    arch_version = extract_arch_version(sm_version)

    sm_build_dir = work_dir / f"build_{sm_version}"
    if not sm_build_dir.exists():
        build_type = "Release"
        cmd = build_cmake_command(sm_build_dir, arch_version, build_type)
        logger.info(f"Running cmake command: {cmd}")
        proc = await asyncio.subprocess.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work_dir,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        assert (
            proc.returncode == 0
        ), f"Failed to run cmake config for {work_dir}: stderr:\n{stderr.decode()}"

    proc = await asyncio.create_subprocess_shell(
        "make -j8",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=sm_build_dir,
        start_new_session=True,
        env=ENV_VARS,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode != 0:
            raise CompilationError(
                f"stdout:\n{stdout.decode()}\nstderr:\n{stderr.decode()}"
            )
    except asyncio.TimeoutError:
        await safe_kill_process(proc, logger)
        raise CompilationError(
            f"Timeout: Compilation process timed out after {timeout} seconds"
        )

    binary_path = sm_build_dir / "main"
    if not binary_path.exists():
        raise CompilationError(f"Build succeeded but binary not found: {binary_path}")
    return binary_path.read_bytes()


async def compilation_worker(worker_id: int):
    """Process compile jobs; each job carries source text, not file paths."""
    while True:
        (
            job_name,
            main_file_text,
            cuda_file_text,
            sm_version,
            completion_future,
        ) = await QUEUE.get()
        try:
            logger.info(f"[Worker {worker_id}]: Compiling {job_name}")
            binary = await exec_compilation(
                job_name,
                main_file_text,
                cuda_file_text,
                sm_version,
                worker_id,
            )
            logger.info(
                f"[Worker {worker_id}]: Successfully compiled {job_name} "
                f"({len(binary)} bytes)"
            )
            completion_future.set_result(binary)
        except CompilationError as e:
            logger.info(f"[Worker {worker_id}]: Error compiling {job_name}")
            completion_future.set_exception(e)
        except FileNotFoundError as e:
            logger.error(f"[Worker {worker_id}]: File not found: {e}")
            completion_future.set_exception(e)
        except Exception as e:
            error_msg = f"[Worker {worker_id}]: Unhandled exception compiling {job_name}: {e}"
            logger.error(error_msg, exc_info=True)
            completion_future.set_exception(CompilationError(error_msg))
        finally:
            QUEUE.task_done()


async def _run_nvcc_text(cmd: str, timeout: float = 30) -> str:
    """Run a small nvcc query command and return stdout text."""
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=ENV_VARS,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await safe_kill_process(proc, logger)
        raise RuntimeError(f"timeout after {timeout}s: {cmd}")
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {cmd}\n"
            f"{stderr.decode(errors='replace') or stdout.decode(errors='replace')}"
        )
    return stdout.decode(errors="replace")


@APP.get("/health")
async def health_check():
    return {"status": "healthy", "service": "compile-server"}


@APP.get("/info")
async def service_info():
    """Return nvcc version and supported compute_* architectures."""
    try:
        version = await _run_nvcc_text("nvcc --version")
        arch_text = await _run_nvcc_text("nvcc --list-gpu-arch")
    except Exception as exc:
        logger.error(f"/info nvcc query failed: {exc}")
        return JSONResponse(status_code=500, content={"message": str(exc)})

    archs = [
        line.strip()
        for line in arch_text.splitlines()
        if line.strip().startswith("compute_")
    ]
    return {
        "service": "compile-server",
        "nvcc_version": version.strip().splitlines()[0] if version.strip() else "",
        "archs": archs,
    }


@APP.post("/lint")
async def lint_request(
    main_file: UploadFile = File(..., description="driver source file"),
    cuda_file: UploadFile = File(..., description="kernel source file"),
    sm_version: str = Form(...),
):
    """Fast front-end-only nvcc check (-ptx): no ptxas, no host code."""
    try:
        main_file_text = (await main_file.read()).decode("utf-8")
        cuda_file_text = (await cuda_file.read()).decode("utf-8")
        header_text, cuda_text = split_files_for_lint(main_file_text, cuda_file_text)
        arch_version = extract_arch_version(sm_version)
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={
                "message": str(e),
                "full_message": str(e)[:_MAX_VERBATIM_ERROR_CHARS],
            },
        )

    work_dir = Path(tempfile.mkdtemp(dir=ENV_DIR))
    try:
        (work_dir / "cuda_model.cuh").write_text(header_text)
        (work_dir / "cuda_model.cu").write_text(cuda_text)

        mode = lint_check_mode()
        logger.info(f"/lint front-end check mode: {mode}")
        cmd = build_lint_command(arch_version)
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work_dir,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
        except asyncio.TimeoutError:
            await safe_kill_process(proc, logger)
            return JSONResponse(
                status_code=400,
                content={
                    "message": "lint timeout",
                    "full_message": "lint timeout",
                },
            )

        if proc.returncode != 0:
            raw = stderr.decode() or stdout.decode()
            message = clip_error_output(raw)
            return JSONResponse(
                status_code=400,
                content={
                    "message": message,
                    "full_message": raw[:_MAX_VERBATIM_ERROR_CHARS],
                },
            )
        return {"ok": True}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@APP.post("/compile")
async def process_compilation_request(
    main_file: UploadFile = File(..., description="driver source file"),
    cuda_file: UploadFile = File(..., description="kernel source file"),
    job_name: str = Form(""),
    sm_version: str = Form(...),
    inject_stress: bool = Form(True),
):
    logger.info(
        f"/compile request received: job_name={job_name}, "
        f"main_file={main_file.filename}, cuda_file={cuda_file.filename}, "
        f"sm_version={sm_version}, inject_stress={inject_stress}, "
        f"backlog: {QUEUE.qsize()}"
    )

    try:
        main_file_text = (await main_file.read()).decode("utf-8")
        cuda_file_text = (await cuda_file.read()).decode("utf-8")
    except UnicodeDecodeError as e:
        message = f"Source files must be UTF-8 text: {e}"
        return JSONResponse(
            status_code=400,
            content={
                "message": message,
                "full_message": message[:_MAX_VERBATIM_ERROR_CHARS],
            },
        )

    # The client decides whether this compile is the validation driver
    # (stress wanted) or the NCU driver (one launch per kernel). Do not infer
    # it from the uploaded filename: a renamed file must not change semantics.
    if inject_stress:
        main_file_text, _ = inject_stability_stress(main_file_text)

    completion_future = asyncio.get_running_loop().create_future()
    await QUEUE.put(
        (
            job_name,
            main_file_text,
            cuda_file_text,
            sm_version,
            completion_future,
        )
    )

    try:
        binary = await completion_future
    except CompilationError as e:
        logger.error(f"/compile CompilationError for {job_name}: {e.message}")
        return JSONResponse(
            status_code=400,
            content={
                "message": clip_error_output(e.message),
                "full_message": e.message[:_MAX_VERBATIM_ERROR_CHARS],
            },
        )
    except asyncio.CancelledError:
        logger.warning(f"Compilation {job_name} was cancelled")
        raise
    except Exception as e:
        error_msg = f"Unexpected error during compilation: {e}"
        logger.error(f"/compile unexpected error for {job_name}: {error_msg}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "message": error_msg,
                "full_message": error_msg[:_MAX_VERBATIM_ERROR_CHARS],
            },
        )

    logger.info(f"/compile success: {job_name} -> {len(binary)} bytes")
    return Response(
        content=binary,
        media_type="application/octet-stream",
        headers={"X-Job-Name": job_name or "job"},
    )


async def start_workers(num_workers: int, debug: bool = False):
    workers = [
        asyncio.create_task(compilation_worker(worker_id))
        for worker_id in range(num_workers)
    ]
    try:
        await asyncio.gather(*workers)
    except Exception as e:
        logger.error(f"Worker exception: {e}")
        raise


def run_compilation_server(host: str, port: int):
    log_config = get_log_config()
    uvicorn.run(
        APP, host=host, port=port, log_config=log_config, timeout_graceful_shutdown=0.1
    )


def main():
    run_compilation_server(args.host, args.port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=2001)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--compile-debug", action="store_true")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        help="Path to directory to store artifacts",
        default=Path("/tmp/kernel_agent"),
    )
    args = parser.parse_args()

    ENV_DIR = args.artifacts_dir / str(uuid.uuid4())
    ENV_DIR.mkdir(parents=True, exist_ok=True)

    main()
