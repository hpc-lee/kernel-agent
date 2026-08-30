import aiohttp
import asyncio
from typing import Optional
from pathlib import Path
import os
import json

from loguru import logger
from .error import FeedbackError
from ...config import config, GPUType
from ...resources import TCPClient

__all__ = ["run_gpu_executable", "compile_cu"]


def _binary_info(binary_path):
    """(size, filename) for error messages; survives unreadable files."""
    try:
        return os.path.getsize(binary_path), os.path.basename(binary_path)
    except OSError:
        return "unknown", "unknown"


async def _run_gpu_binary(
    binary_path,
    url,
    timeout,
    job_name,
    env_vars=None,
    prefix_command=None,
    n_runs=1,
    attempt=0,
):
    """Execute a binary via the new GPU binary upload endpoint."""
    binary_size, binary_filename = _binary_info(binary_path)

    try:
        with open(binary_path, "rb") as f:
            binary_data = f.read()
    except OSError as e:
        raise FeedbackError(f"Error reading binary file {binary_path}: {e}")

    try:
        logger.info(
            f"Uploading binary to {url}/gpu/binary - {binary_filename}, "
            f"{binary_size} bytes, prefix_command: {prefix_command}, "
            f"n_runs: {n_runs}, job_name: {job_name}, attempt: {attempt}"
        )

        # Prepare the form data
        data = aiohttp.FormData()
        data.add_field(
            "binary",
            binary_data,
            filename=binary_filename,
            content_type="application/octet-stream",
        )
        data.add_field("n_runs", str(n_runs))
        data.add_field("timeout", str(timeout))
        if env_vars:
            data.add_field("env_vars", json.dumps(env_vars))
        if prefix_command:
            data.add_field("prefix_command", prefix_command)

        async with TCPClient.get_session().post(
            f"{url}/gpu/binary", data=data, timeout=timeout
        ) as response:
            if response.status != 200:
                response_text = await response.text()
                logger.warning(
                    f"GPU server returned status {response.status}, response: {response_text}"
                )
                raise FeedbackError(
                    f"GPU execution failed for {job_name}: {response_text}"
                )

            try:
                result = await response.json()
            except Exception as json_error:
                # If JSON parsing fails, try to get the text response
                response_text = await response.text()
                raise FeedbackError(
                    f"GPU server returned invalid JSON for {job_name}: {json_error}. Response: {response_text[:500]}"
                )

            success = result.get("success", False)
            if not success:
                error_message = result.get("message", result.get("detail", "Unknown error"))
                raise FeedbackError(
                    f"Execution failed for {job_name}: {error_message}"
                )
            return result.get("stdout", ""), result.get("stderr", "")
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
                f"Retrying once after 1s..."
            )
            await asyncio.sleep(1.0)
            # Retry the entire operation once
            return await _run_gpu_binary(
                binary_path, url, timeout, job_name,
                env_vars, prefix_command, n_runs, attempt=1,
            )
        raise FeedbackError(
            f"GPU server error for {job_name} ({binary_filename}, {binary_size} bytes, "
            f"url: {url}/gpu/binary): {e}"
        )


async def run_gpu_executable(
    executable_path: Path,
    gpu: GPUType,
    timeout: float,
    job_name: str,
    prefix_command: Optional[str] = None,
) -> tuple[str, str]:
    """Execute a binary on the GPU server; returns (stdout, stderr) strings."""
    url = config.GPU_SERVER_URL
    return await _run_gpu_binary(
        executable_path,
        url,
        timeout,
        job_name,
        prefix_command=prefix_command,
    )


async def _compile_cu(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    gpu: GPUType,
    url: str,
    timeout: float,
    job_name: str,
    persistent_artifacts: bool,
):
    try:
        # Ensure paths are absolute for compile server
        main_filepath_abs = main_filepath.resolve()
        cuda_filepath_abs = cuda_filepath.resolve() if cuda_filepath else None
        
        logger.info(f"Compile request - job_name: {job_name}")
        logger.info(f"  main_filepath (original): {main_filepath}")
        logger.info(f"  main_filepath (resolved): {main_filepath_abs}")
        if cuda_filepath:
            logger.info(f"  cuda_filepath (original): {cuda_filepath}")
            logger.info(f"  cuda_filepath (resolved): {cuda_filepath_abs}")
        logger.info(f"  persistent_artifacts: {persistent_artifacts}")
        logger.info(f"  sm_version: {gpu.sm}")
        
        logger.info(f"Submitted {job_name} to {url}/compile")
        async with TCPClient.get_session().get(
            f"{url}/compile",
            params={
                "job_name": job_name,
                "main_file": str(main_filepath_abs),
                "cuda_file": str(cuda_filepath_abs) if cuda_filepath_abs else "",
                "persistent_artifacts": int(persistent_artifacts),
                "sm_version": gpu.sm,
            },
            timeout=timeout,
        ) as response:
            if response.status != 200:
                response_text = await response.text()
                logger.warning(
                    f"Compilation server returned status {response.status}, response: {response_text}"
                )
                raise FeedbackError(
                    f"Failed to compile the file {job_name}: {response_text}"
                )

            result = await response.json()
            if not result["success"]:
                raise FeedbackError(
                    f"Failed to compile the file {job_name}: {result['message']}"
                )
            return result["output_path"]
    except aiohttp.ClientError as e:
        raise FeedbackError(f"Error connecting to compilation server: {e}")
    except asyncio.TimeoutError as e:
        raise FeedbackError(
            f"Timeout: failed to compile {job_name} after {timeout} seconds"
        )


async def compile_cu(
    main_filepath: Path,
    cuda_filepath: Optional[Path],
    gpu: GPUType,
    timeout: float = 120,
    job_name: str = "",
    persistent_artifacts: bool = False,
) -> str:
    """
    Compile a CUDA file via the compilation server.

    Args:
        job_name: Name of the job
        main_file: Path to the main .cu file
        cuda_file: Path to the CUDA .cuh file
        gpu: GPU type to compile the file on
        timeout: Timeout in seconds
        url: URL of the compilation server. If None, the default URL will be used.
        persistent_artifacts: If True, the compilation server will save the CUDA source artifacts in a unique directory, so that they're not overwritten by other threads compiling files in parallel.

    Returns:
        Path to the compiled binary
    """
    return await _compile_cu(
        main_filepath,
        cuda_filepath,
        gpu,
        config.COMPILE_SERVER_URL,
        timeout,
        job_name,
        persistent_artifacts,
    )
