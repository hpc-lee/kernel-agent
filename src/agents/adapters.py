"""HTTP clients for the shared compile and GPU services.

This is the external boundary: the only module that posts sources to the
compile service and binaries to the GPU service. Business code depends on
the ``Compiler`` / ``GpuRunner`` protocols, so tests use fakes.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import aiohttp
from loguru import logger

from ..config import config
from ..resources import TCPClient
from .errors import CompileError, ExecutionError, LintError

__all__ = [
    "Compiler",
    "GpuRunner",
    "GpuRunResult",
    "run_gpu_executable",
    "compile_cu",
    "lint_cu",
    "load_gpu_info",
]


@dataclass
class GpuRunResult:
    """stdout/stderr plus the card the shared GPU service actually used.

    Iterating yields ``(stdout, stderr)`` so existing call sites keep working.
    """

    stdout: str
    stderr: str
    device: Optional[str] = None

    def __iter__(self):
        yield self.stdout
        yield self.stderr


@runtime_checkable
class Compiler(Protocol):
    async def lint(self, driver: Path, kernel: Path) -> None: ...

    async def compile(self, driver: Path, kernel: Path) -> Path: ...


@runtime_checkable
class GpuRunner(Protocol):
    async def run(
        self,
        binary: Path,
        *,
        timeout: int,
        env: dict[str, str] | None = None,
    ) -> tuple[str, str]: ...  # may also return GpuRunResult (iterable)


def load_gpu_info(gpu_model: str, form_factor: str = "") -> str:
    """Load the target GPU hardware document, or "" if unavailable."""
    repo_root = Path(__file__).resolve().parents[2]
    name = f"{gpu_model}_{form_factor}" if form_factor else gpu_model
    gpu_path = repo_root / "knowledge_base" / "gpu" / f"{name}.md"
    if gpu_path.exists():
        return gpu_path.read_text(encoding="utf-8")
    return ""


def _binary_info(binary_path):
    """(size, filename) for error messages; survives unreadable files."""
    try:
        return os.path.getsize(binary_path), os.path.basename(binary_path)
    except OSError:
        return "unknown", "unknown"


def _error_message(text: str) -> str:
    try:
        return str(json.loads(text).get("message", text))
    except Exception:
        return text


def _source_form(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    job_name: str,
) -> aiohttp.FormData:
    main_text = Path(main_filepath).read_text()
    cuda_text = Path(cuda_filepath).read_text() if cuda_filepath else ""

    data = aiohttp.FormData()
    data.add_field(
        "main_file",
        main_text,
        filename=Path(main_filepath).name,
        content_type="text/plain",
    )
    data.add_field(
        "cuda_file",
        cuda_text,
        filename=Path(cuda_filepath).name if cuda_filepath else "cuda_model.cu",
        content_type="text/plain",
    )
    data.add_field("sm_version", sm_version)
    data.add_field("job_name", job_name)
    return data


async def _post_sources(
    endpoint: str,
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    timeout: float,
    job_name: str,
    error_cls,
) -> bytes:
    url = f"{config.COMPILE_SERVER_URL}{endpoint}"
    data = _source_form(main_filepath, cuda_filepath, sm_version, job_name)
    logger.info(f"POST {url} (job_name={job_name})")

    try:
        async with TCPClient.get_session().post(
            url, data=data, timeout=timeout
        ) as response:
            body = await response.read()
            if response.status != 200:
                raise error_cls(_error_message(body.decode("utf-8", "replace")))
            return body
    except aiohttp.ClientError as e:
        raise error_cls(f"Error connecting to {endpoint}: {e}")
    except asyncio.TimeoutError as e:
        raise error_cls(f"Timeout: {endpoint} after {timeout} seconds")


async def compile_cu(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    timeout: float = 600,
    job_name: str = "",
) -> str:
    """Upload sources, receive a binary, and return a local temp binary path."""
    binary = await _post_sources(
        "/compile",
        main_filepath,
        cuda_filepath,
        sm_version,
        timeout,
        job_name,
        error_cls=CompileError,
    )
    fd, output_path = tempfile.mkstemp(prefix="kernel_agent_", suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        f.write(binary)
    os.chmod(output_path, 0o755)
    return output_path


async def lint_cu(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    timeout: float = 120,
    job_name: str = "",
) -> None:
    """Run the server-side nvcc syntax check on a candidate kernel."""
    await _post_sources(
        "/lint",
        main_filepath,
        cuda_filepath,
        sm_version,
        timeout,
        job_name,
        error_cls=LintError,
    )


async def _run_gpu_binary(
    binary_path: Path,
    url: str,
    timeout: float,
    job_name: str,
    prefix_command: Optional[str] = None,
    env_vars: Optional[dict] = None,
    attempt: int = 0,
) -> GpuRunResult:
    binary_size, binary_filename = _binary_info(binary_path)
    try:
        with open(binary_path, "rb") as f:
            binary_data = f.read()
    except OSError as e:
        raise ExecutionError(f"Error reading binary file {binary_path}: {e}")

    data = aiohttp.FormData()
    data.add_field(
        "binary",
        binary_data,
        filename=binary_filename,
        content_type="application/octet-stream",
    )
    data.add_field("timeout", str(timeout))
    if prefix_command:
        data.add_field("prefix_command", prefix_command)
    if env_vars:
        data.add_field("env_vars", json.dumps(env_vars))

    logger.info(
        f"POST {url}/gpu/binary - {binary_filename}, {binary_size} bytes, "
        f"prefix_command: {prefix_command}, job_name: {job_name}"
    )

    try:
        async with TCPClient.get_session().post(
            f"{url}/gpu/binary", data=data, timeout=timeout
        ) as response:
            if response.status != 200:
                response_text = await response.text()
                raise ExecutionError(
                    f"GPU execution failed for {job_name}: {response_text}"
                )
            try:
                result = await response.json()
            except Exception as json_error:
                response_text = await response.text()
                raise ExecutionError(
                    f"GPU server returned invalid JSON for {job_name}: "
                    f"{json_error}. Response: {response_text[:500]}"
                )
            if not result.get("success", False):
                message = result.get("message", result.get("detail", "Unknown error"))
                raise ExecutionError(f"Execution failed for {job_name}: {message}")
            return GpuRunResult(
                stdout=result.get("stdout", ""),
                stderr=result.get("stderr", ""),
                device=result.get("device"),
            )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        error_msg = str(e).lower()
        transient = (
            isinstance(e, asyncio.TimeoutError)
            or "can not write request body" in error_msg
            or "connection" in error_msg
        )
        if transient and attempt == 0:
            logger.warning(
                f"Transient GPU server error for {job_name}: {e}. "
                "Retrying once after 1s..."
            )
            await asyncio.sleep(1.0)
            return await _run_gpu_binary(
                binary_path,
                url,
                timeout,
                job_name,
                prefix_command,
                env_vars,
                attempt=1,
            )
        raise ExecutionError(
            f"GPU server error for {job_name} ({binary_filename}, "
            f"{binary_size} bytes, url: {url}/gpu/binary): {e}"
        )


async def run_gpu_executable(
    executable_path: Path,
    timeout: float,
    job_name: str,
    prefix_command: Optional[str] = None,
    env_vars: Optional[dict] = None,
) -> GpuRunResult:
    """Execute a binary on the shared GPU service.

    Returns stdout/stderr and the worker's CUDA_VISIBLE_DEVICES; the result
    still unpacks as ``stdout, stderr`` for legacy call sites.
    """
    return await _run_gpu_binary(
        Path(executable_path),
        config.GPU_SERVER_URL,
        timeout,
        job_name,
        prefix_command=prefix_command,
        env_vars=env_vars,
    )
