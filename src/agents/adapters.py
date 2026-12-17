"""HTTP clients for the shared compile and GPU services.

This is the external boundary: the only module that posts sources to the
compile service and binaries to the GPU service. Business code depends on
the ``Compiler`` / ``GpuRunner`` protocols, so tests use fakes.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import aiohttp
from loguru import logger

from ..config import config
from ..resources import TCPClient
from .errors import CompileError, ExecutionError, LintError, NetworkError

__all__ = [
    "Compiler",
    "GpuRunner",
    "run_gpu_executable",
    "compile_cu",
    "lint_cu",
    "load_gpu_info",
]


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
    ) -> tuple[str, str]: ...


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


def _error_full_message(text: str) -> str:
    """Return the verbatim service error, preferring ``full_message``."""
    try:
        payload = json.loads(text)
    except Exception:
        return text
    if not isinstance(payload, dict):
        return text
    for key in ("full_message", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return text


def _retry_wait(
    delay: float,
    max_delay: float,
    budget: float,
    planned_sleep: float,
) -> float | None:
    """The next backoff wait, or None when this request's budget is spent."""
    wait = min(max(0.0, delay), max(0.0, max_delay))
    remaining = budget - planned_sleep
    if remaining <= 0:
        return None
    return min(wait, remaining)


# A compiler/rule-check report names the offending source location:
# ``cuda_model.cu(12): error:`` (nvcc) or ``main.cpp:12:5: error:`` (g++).
# Link failures instead say ``undefined reference``.
_DIAGNOSTIC_LOCATION = re.compile(
    r"\.(?:cu|cuh|cpp|cc|cxx|h|hpp)(?:\(\d+\)|:\d+)"
)
# ptxas reports against the generated .ptx file as ", line N; error :", not
# ".cu(N): error:"; without this the diagnostic is mistaken for a service
# failure and the candidate is abandoned instead of repaired.
_PTXAS_DIAGNOSTIC = re.compile(
    r"(?:ptxas[^\n]*(?:error|fatal)|,\s*line\s+\d+;\s*error\b)",
    re.I,
)


def _looks_like_code_diagnostic(message: str) -> bool:
    text = message or ""
    return (
        bool(_DIAGNOSTIC_LOCATION.search(text))
        or "undefined reference" in text.lower()
        or bool(_PTXAS_DIAGNOSTIC.search(text))
    )


class _ServiceHTTPError(Exception):
    """A non-200 response that reports infrastructure, not the candidate."""

    def __init__(
        self, status: int, reason: str, message: str, full_message: str = ""
    ):
        self.status = status
        self.reason = reason
        self.full_message = full_message or message
        super().__init__(message)


def _service_failure_reason(status: int, message: str) -> str | None:
    """Return an infrastructure reason for ``status``, or None for code errors.

    Only a positive compiler/rule-check diagnostic may become a repair
    request. Everything else (server 5xx/429/408, request-validation 422,
    and 4xx bodies such as "lint timeout" or a UTF-8 decode failure) means
    the candidate was never judged.
    """
    if status == 408:
        return "service-timeout"
    if status == 429:
        return "service-throttled"
    if 500 <= status < 600:
        return "service-5xx"
    if status == 422:
        return "service-validation"

    lowered = (message or "").lower()
    if "unexpected error" in lowered or "unhandled exception" in lowered:
        return "service-internal"
    if _looks_like_code_diagnostic(message):
        return None
    if "timeout" in lowered or "timed out" in lowered:
        return "service-timeout"
    return "service-request"


def _source_form(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    job_name: str,
    inject_stress: bool = True,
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
    data.add_field("inject_stress", "true" if inject_stress else "false")
    return data


async def _post_once(
    url: str,
    data: aiohttp.FormData,
    timeout: float,
    endpoint: str,
    error_cls,
) -> bytes:
    async with TCPClient.get_session().post(
        url, data=data, timeout=timeout
    ) as response:
        body = await response.read()
        if response.status != 200:
            text = body.decode("utf-8", "replace")
            message = _error_message(text)
            full_message = _error_full_message(text)
            reason = _service_failure_reason(response.status, message)
            if reason is not None:
                raise _ServiceHTTPError(
                    response.status, reason, message, full_message
                )
            # A positive nvcc/rule-check diagnostic: a real code failure.
            # Extraction reads str(exc); clipping is display-only, so the
            # exception must carry the verbatim text.
            full = full_message or message
            error = error_cls(full)
            error.full_message = full
            raise error
        return body


async def _post_sources(
    endpoint: str,
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    timeout: float,
    job_name: str,
    error_cls,
    inject_stress: bool = True,
) -> bytes:
    url = f"{config.COMPILE_SERVER_URL}{endpoint}"
    logger.info(f"POST {url} (job_name={job_name})")

    attempts = config.NETWORK_RETRY_ATTEMPTS
    delay = config.NETWORK_RETRY_BASE_DELAY_S
    planned_sleep = 0.0
    for attempt in range(1, attempts + 1):
        # Rebuild the form each attempt: a failed connection must not leave a
        # half-consumed payload behind for the retry.
        data = _source_form(
            main_filepath,
            cuda_filepath,
            sm_version,
            job_name,
            inject_stress=inject_stress,
        )
        try:
            return await _post_once(url, data, timeout, endpoint, error_cls)
        except _ServiceHTTPError as exc:
            # HTTP 5xx/429/408/422 or a non-diagnostic 4xx: the service did
            # not judge the candidate, so this must never become a repair.
            if attempt >= attempts:
                error = NetworkError(
                    f"{endpoint} service failed after {attempts} attempts "
                    f"(reason={exc.reason}, HTTP {exc.status}: {exc}); "
                    "the candidate was not judged",
                    reason=exc.reason,
                )
                error.full_message = exc.full_message
                raise error from exc
            wait = _retry_wait(
                delay,
                config.NETWORK_RETRY_MAX_DELAY_S,
                config.NETWORK_RETRY_BUDGET_S,
                planned_sleep,
            )
            if wait is None:
                error = NetworkError(
                    f"{endpoint} service failed at attempt {attempt} "
                    f"(reason={exc.reason}, HTTP {exc.status}: {exc}); "
                    f"retry budget {config.NETWORK_RETRY_BUDGET_S:g}s "
                    "exhausted; the candidate was not judged",
                    reason=exc.reason,
                )
                error.full_message = exc.full_message
                raise error from exc
            logger.warning(
                f"{endpoint} service failure (reason={exc.reason}, "
                f"HTTP {exc.status}, attempt {attempt}/{attempts}): {exc}; "
                f"retrying in {wait:g}s"
            )
            await asyncio.sleep(wait)
            planned_sleep += wait
            delay *= 2
        except aiohttp.ClientError as exc:
            # Connection failure / server disconnect: the candidate was never
            # judged, so this must not become a LintError or CompileError.
            if attempt >= attempts:
                error = NetworkError(
                    f"{endpoint} service unreachable after {attempts} attempts "
                    f"(reason=connection, {type(exc).__name__}: {exc}); "
                    "the candidate was not judged",
                    reason="connection",
                )
                error.full_message = str(exc)
                raise error from exc
            wait = _retry_wait(
                delay,
                config.NETWORK_RETRY_MAX_DELAY_S,
                config.NETWORK_RETRY_BUDGET_S,
                planned_sleep,
            )
            if wait is None:
                error = NetworkError(
                    f"{endpoint} connection failed at attempt {attempt} "
                    f"(reason=connection, {type(exc).__name__}: {exc}); "
                    f"retry budget {config.NETWORK_RETRY_BUDGET_S:g}s "
                    "exhausted; the candidate was not judged",
                    reason="connection",
                )
                error.full_message = str(exc)
                raise error from exc
            logger.warning(
                f"{endpoint} connection failed (reason=connection, "
                f"attempt {attempt}/{attempts}): "
                f"{type(exc).__name__}: {exc}; retrying in {wait:g}s"
            )
            await asyncio.sleep(wait)
            planned_sleep += wait
            delay *= 2
        except asyncio.TimeoutError as exc:
            # Do not retry a timed-out request: the server may still be
            # compiling it, and a retry could duplicate a long compile.
            raise NetworkError(
                f"{endpoint} request timed out after {timeout:g}s "
                "(reason=client-timeout); the candidate was not judged",
                reason="client-timeout",
            ) from exc


async def compile_cu(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    sm_version: str,
    timeout: float = 600,
    job_name: str = "",
    *,
    inject_stress: bool = True,
) -> str:
    """Upload sources, receive a binary, and return a local temp binary path.

    ``inject_stress`` is explicit because the server must not infer it from
    the uploaded filename: the validation driver wants the 16x stress block,
    the NCU driver must keep exactly one launch per kernel.
    """
    binary = await _post_sources(
        "/compile",
        main_filepath,
        cuda_filepath,
        sm_version,
        timeout,
        job_name,
        error_cls=CompileError,
        inject_stress=inject_stress,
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
) -> tuple[str, str]:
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
                reason = (
                    _service_failure_reason(response.status, response_text)
                    or "bad-response"
                )
                raise NetworkError(
                    f"GPU server HTTP {response.status} for {job_name} "
                    f"(reason={reason}): {response_text[:300]}; the "
                    "candidate was not judged",
                    reason=reason,
                )
            try:
                result = await response.json()
            except Exception as json_error:
                response_text = await response.text()
                raise NetworkError(
                    f"GPU server returned invalid JSON for {job_name}: "
                    f"{json_error}. Response: {response_text[:500]}",
                    reason="bad-response",
                ) from json_error
            if not result.get("success", False):
                message = result.get("message", result.get("detail", "Unknown error"))
                raise ExecutionError(f"Execution failed for {job_name}: {message}")
            return result.get("stdout", ""), result.get("stderr", "")
    except NetworkError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        error_msg = str(e).lower()
        is_timeout = (
            isinstance(e, asyncio.TimeoutError)
            or "timeout" in error_msg
            or "timed out" in error_msg
        )
        reason = "client-timeout" if is_timeout else "connection"
        transient = (
            is_timeout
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
        # The aiohttp timeout covers the whole request — queueing on the
        # shared GPU service included — so a client timeout means the job
        # was never judged, exactly like a compile-service timeout. The
        # old ExecutionError carried the word "timeout" and the error
        # classifier read it as a HANG, sending an unjudged candidate
        # into the repair loop to fix a hang it does not have.
        raise NetworkError(
            f"GPU server error for {job_name} ({binary_filename}, "
            f"{binary_size} bytes, url: {url}/gpu/binary): {e}",
            reason=reason,
        ) from e


async def run_gpu_executable(
    executable_path: Path,
    timeout: float,
    job_name: str,
    prefix_command: Optional[str] = None,
    env_vars: Optional[dict] = None,
) -> tuple[str, str]:
    """Execute a binary on the shared GPU service; returns (stdout, stderr)."""
    return await _run_gpu_binary(
        Path(executable_path),
        config.GPU_SERVER_URL,
        timeout,
        job_name,
        prefix_command=prefix_command,
        env_vars=env_vars,
    )
