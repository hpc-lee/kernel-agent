import argparse
import asyncio
from contextlib import asynccontextmanager
import os
import psutil
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
import logging
from pydantic import BaseModel
from pathlib import Path
import uvicorn
import json
import re
import shlex
import tempfile
import stat
from typing import Optional

from .server_logging import get_log_config
from .utils import safe_kill_process

env = None

QUEUE = asyncio.Queue()

# Process-wide mutex for profiler tasks (ncu/nsys). One uvicorn process
# runs all gpu_worker tasks, so a module-level asyncio.Lock serializes
# profilers across every worker; non-profiler executions skip it.
PROFILER_LOCK = asyncio.Lock()

logger = logging.getLogger("uvicorn")

# Common temporary directory for all operations
WORKING_DIR = None

# Multi-GPU worker configuration (populated at startup)
GPU_IDS: list[str] | None = None
# Representative GPU inventory for /gpu/info (populated at startup)
GPU_INFO: dict | None = None


def get_temp_dir():
    """Get or create a common temporary directory for all GPU operations"""
    global WORKING_DIR
    if WORKING_DIR is None or not os.path.exists(WORKING_DIR):
        WORKING_DIR = tempfile.mkdtemp(prefix="kernel_agent_gpu_")
    return WORKING_DIR


@asynccontextmanager
async def lifespan(app):
    global logger, env, GPU_IDS

    # Base environment for subprocesses launched by this server.
    # NOTE: per-worker GPU pinning is applied at execution time via env vars.
    env = os.environ.copy()
    env.setdefault("NVIDIA_TF32_OVERRIDE", "0")

    # Which GPUs to use. GPU_IDS="0,1,2" pins specific cards (one worker per
    # card); unset = all GPUs visible on this machine.
    gpu_ids_raw = os.getenv("GPU_IDS", "").strip()
    if gpu_ids_raw:
        GPU_IDS = [s.strip() for s in gpu_ids_raw.split(",") if s.strip()]
    else:
        stdout, _ = await exec_command("nvidia-smi -L")
        num_gpus = len(stdout.strip().splitlines())
        GPU_IDS = [str(i) for i in range(num_gpus)]

    logger.info(
        f"GPU Server worker config: num_workers={len(GPU_IDS)} GPU_IDS={GPU_IDS} "
        f"(override via GPU_IDS env var, e.g. GPU_IDS=\"0,1,2\")"
    )
    await load_gpu_inventory()

    logger.info(f"GPU Server running as user: {os.getuid()}")
    logger.info(f"GPU Server running as user: {os.geteuid()}")

    stdout, stderr = await exec_command("whoami")
    logger.info(f"GPU Server running as user: {stdout}\n{stderr}")

    stdout, stderr = await exec_command("groups")
    logger.info(f"User groups: {stdout}\n{stderr}")
    
    await print_nvidia_smi(logger)

    await check_gpu_processes()
    for wid in range(len(GPU_IDS)):
        _ = asyncio.create_task(gpu_worker(wid))
    yield


APP = FastAPI(lifespan=lifespan)


class GpuCommandResult(BaseModel):
    stdout: str | list[str] = []
    stderr: str | list[str] = []
    success: bool = False
    message: str = None


class GpuCommandError(Exception):
    def __init__(self, error_message: str):
        self.error_message = error_message
        super().__init__(self.error_message)


async def print_nvidia_smi(logger):
    """Print nvidia-smi information"""
    try:
        nvidia_smi_stdout, nvidia_smi_stderr = await exec_command("nvidia-smi")
        logger.info(f"GPU Server Startup - nvidia-smi output:\n{nvidia_smi_stdout}")
        if nvidia_smi_stderr:
            logger.warning(
                f"GPU Server Startup - nvidia-smi stderr:\n{nvidia_smi_stderr}"
            )
    except Exception as nvidia_smi_error:
        logger.warning(
            f"GPU Server Startup - Failed to execute nvidia-smi: {str(nvidia_smi_error)}"
        )


async def check_gpu_processes():
    """Check for any pre-existing processes on NVIDIA GPUs.

    Filters out stale or non-existent PIDs and entries where the process name is
    reported as "[Not Found]" by nvidia-smi, to avoid false positives.
    """
    try:
        stdout, _ = await exec_command(
            "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader"
        )

        active_processes: list[str] = []
        for raw_line in stdout.split("\n"):
            line = raw_line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            if not parts:
                continue

            pid_str = parts[0]
            proc_name = parts[1] if len(parts) > 1 else ""

            # Skip entries with invalid PID format
            try:
                pid = int(pid_str)
            except ValueError:
                continue

            # Ignore stale entries or where process name cannot be resolved
            if proc_name == "[Not Found]" or not psutil.pid_exists(pid):
                continue

            active_processes.append(f"{pid}, {proc_name or '[Unknown]'}")

        if active_processes:
            raise RuntimeError(
                f"Found pre-existing GPU processes:\n{json.dumps(active_processes, indent=2)}"
            )

    except Exception as e:
        if "nvidia-smi: not found" in str(e):
            raise RuntimeError(
                "nvidia-smi not found. Please ensure NVIDIA drivers are installed."
            )
        raise e


async def exec_command(
    cmd: str | list[str],
    timeout=3600,
    env_vars: Optional[dict] = None,
    n_runs: Optional[int] = 1,
) -> tuple[list[str], list[str]] | tuple[str, str]:
    """Execute a shell command (str) or an argv list without a shell."""
    process_env = env.copy() if env else os.environ.copy()
    if env_vars:
        process_env.update(env_vars)

    # Use common temp directory as working directory
    working_dir = get_temp_dir()

    stdout_list = []
    stderr_list = []

    for _ in range(n_runs):
        if isinstance(cmd, (list, tuple)):
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=process_env,
                start_new_session=True,
                cwd=working_dir,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=process_env,
                start_new_session=True,
                cwd=working_dir,
            )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            stdout_list.append(stdout.decode())
            stderr_list.append(stderr.decode())
            if proc.returncode != 0:
                raise GpuCommandError(
                    f"stdout:\n{stdout.decode()}\nstderr:\n{stderr.decode()}"
                )
        except asyncio.TimeoutError:
            logger.error(f"TIMEOUT: {cmd}")
            await safe_kill_process(proc, logger)
            raise GpuCommandError(
                f"Timeout: Execution timed out after {timeout} seconds"
            )

    if n_runs == 1:
        return stdout_list[0], stderr_list[0]
    else:
        return stdout_list, stderr_list


async def load_gpu_inventory():
    """Cache one representative worker GPU for /gpu/info."""
    global GPU_INFO
    try:
        stdout, _ = await exec_command(
            "nvidia-smi --query-gpu=index,name,compute_cap --format=csv,noheader"
        )
    except Exception as exc:
        GPU_INFO = {"error": f"nvidia-smi inventory failed: {exc}"}
        logger.error(GPU_INFO["error"])
        return

    rows = []
    for raw_line in stdout.splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        rows.append(
            {"index": parts[0], "name": parts[1], "compute_cap": parts[2]}
        )
    if not rows:
        GPU_INFO = {"error": "nvidia-smi returned no GPU rows"}
        logger.error(GPU_INFO["error"])
        return

    selected = [row for row in rows if not GPU_IDS or row["index"] in GPU_IDS]
    if not selected:
        GPU_INFO = {"error": f"GPU_IDS {GPU_IDS} not found in nvidia-smi output"}
        logger.error(GPU_INFO["error"])
        return

    names = {row["name"] for row in selected}
    caps = {row["compute_cap"] for row in selected}
    if len(names) != 1 or len(caps) != 1:
        GPU_INFO = {
            "error": f"mixed GPUs: names={sorted(names)}, compute_caps={sorted(caps)}"
        }
        logger.error(GPU_INFO["error"])
        return

    GPU_INFO = {
        "product_name": selected[0]["name"],
        "compute_cap": selected[0]["compute_cap"],
    }
    logger.info(f"GPU inventory: {GPU_INFO}")


def binary_argv(
    binary_path: str,
    args: list[str] | str = (),
    prefix_command: Optional[str] = None,
) -> list[str] | str:
    """Build an argv list (no prefix) or a quoted shell command (prefix).

    ``prefix_command`` carries shell constructs such as the
    ``NVIDIA_TF32_OVERRIDE=0 ncu ...`` wrapper, so that path stays a string;
    plain binary executions no longer pass through a shell.
    """
    arg_list = shlex.split(args) if isinstance(args, str) else list(args)
    if prefix_command:
        return " ".join(
            [prefix_command, shlex.quote(binary_path)]
            + [shlex.quote(arg) for arg in arg_list]
        )
    return [binary_path, *arg_list]


async def exec_binary(
    binary_path: str,
    args: list[str] | str = (),
    timeout=3600,
    env_vars: Optional[dict] = None,
    prefix_command: Optional[str] = None,
    n_runs: Optional[int] = 1,
) -> tuple[list[str], list[str]] | tuple[str, str]:
    """Execute a binary with optional args, env vars, and a prefix command."""
    cmd = binary_argv(binary_path, args, prefix_command)
    return await exec_command(cmd, timeout, env_vars, n_runs)


def is_profiler_prefix(prefix_command: Optional[str]) -> bool:
    """Whether a prefix launches ncu/nsys as a command token."""
    if not prefix_command:
        return False
    return bool(
        re.search(r"(?:^|[\s;|&(])n(?:cu|sys)[ \t]", prefix_command)
    )


async def run_binary_request(
    binary_path: str,
    args: list[str] | str = (),
    *,
    timeout=3600,
    env_vars: Optional[dict] = None,
    prefix_command: Optional[str] = None,
    n_runs: Optional[int] = 1,
) -> tuple[list[str], list[str]] | tuple[str, str]:
    """Run one binary request; profiler prefixes hold the global lock.

    The lock covers only the execution interval (launch/wait/cleanup),
    not request parsing or queueing. Non-profiler tasks never take it.
    """
    async def _run():
        result = await exec_binary(
            binary_path,
            args,
            timeout=timeout,
            env_vars=env_vars,
            prefix_command=prefix_command,
            n_runs=n_runs,
        )
        cleanup_temp_file(binary_path)
        return result

    if not is_profiler_prefix(prefix_command):
        return await _run()
    logger.info(
        f"Profiler task waiting for global profiler lock: prefix={prefix_command}"
    )
    async with PROFILER_LOCK:
        logger.info(
            f"Profiler task acquired global profiler lock: prefix={prefix_command}"
        )
        return await _run()


def save_binary_to_temp(binary_data: bytes, filename: str = "gpu_executable") -> str:
    """Save binary data to a temporary file and make it executable"""
    temp_dir = get_temp_dir()
    # Never derive the path from the client filename: concurrent or retried
    # requests would collide (Errno 26 "Text file busy" on overwrite, or
    # "does not exist" after another worker cleans the shared path).
    safe_name = os.path.basename(filename) if filename else "gpu_executable"
    fd, binary_path = tempfile.mkstemp(prefix=f"{safe_name}_", dir=temp_dir)

    try:
        with os.fdopen(fd, "wb") as f:
            f.write(binary_data)
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        cleanup_temp_file(binary_path)
        raise

    os.chmod(
        binary_path,
        stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH,
    )

    return binary_path


def cleanup_temp_file(binary_path: str):
    """Clean up temporary binary file"""
    try:
        if os.path.exists(binary_path):
            os.remove(binary_path)
    except Exception as e:
        logger.warning(f"Failed to cleanup temporary file: {e}")


async def gpu_worker(worker_id: int) -> GpuCommandResult:
    """Process GPU execution requests from the queue"""
    while True:
        queue_item = await QUEUE.get()
        completion_future = queue_item[-1]  # Future is always the last item

        try:
            if len(queue_item) == 7:
                # path, args, env, prefix, n_runs, timeout, future
                binary_path, args, env_vars, prefix_command, n_runs, timeout, _ = queue_item
            elif len(queue_item) == 6:
                # Legacy tuple without timeout: the default applies.
                binary_path, args, env_vars, prefix_command, n_runs, _ = queue_item
                timeout = 3600
            else:
                raise ValueError(f"Invalid queue item format: {len(queue_item)} items")

            # Pin this worker to a specific GPU by injecting CUDA_VISIBLE_DEVICES.
            # If the caller explicitly passed CUDA_VISIBLE_DEVICES, respect it.
            eff_env_vars = dict(env_vars or {})
            if "CUDA_VISIBLE_DEVICES" not in eff_env_vars:
                gpu_id = str(worker_id)
                if GPU_IDS and worker_id < len(GPU_IDS):
                    gpu_id = str(GPU_IDS[worker_id])
                eff_env_vars["CUDA_VISIBLE_DEVICES"] = gpu_id
            # Ensure TF32 override is stable unless caller requested otherwise.
            eff_env_vars.setdefault("NVIDIA_TF32_OVERRIDE", "0")
            gpu_visible = eff_env_vars.get("CUDA_VISIBLE_DEVICES", "<unset>")
            logger.info(
                f"[Worker {worker_id}]: Assigned GPU CUDA_VISIBLE_DEVICES={gpu_visible} for binary {binary_path}"
            )
            logger.info(
                f"[Worker {worker_id}]: Executing binary {binary_path} with args: {args}, env_vars: {eff_env_vars}, prefix: {prefix_command}, n_runs: {n_runs}, timeout: {timeout}"
            )

            stdout_list, stderr_list = await run_binary_request(
                binary_path,
                args,
                timeout=timeout,
                env_vars=eff_env_vars,
                prefix_command=prefix_command,
                n_runs=n_runs,
            )
            logger.info(
                f"[Worker {worker_id}]: Successfully executed binary on CUDA_VISIBLE_DEVICES={gpu_visible}: {f'{prefix_command} ' if prefix_command else ''}{binary_path} with {n_runs} runs"
            )

            completion_future.set_result(
                GpuCommandResult(success=True, stdout=stdout_list, stderr=stderr_list)
            )

        except GpuCommandError as e:
            binary_path = queue_item[0]
            # Best-effort GPU attribution for failures too
            gpu_visible = None
            try:
                gpu_visible = (env_vars or {}).get("CUDA_VISIBLE_DEVICES")
            except Exception:
                gpu_visible = None
            logger.error(
                f"[Worker {worker_id}]: Error executing binary {binary_path}"
                f"{' on CUDA_VISIBLE_DEVICES=' + str(gpu_visible) if gpu_visible is not None else ''}: {e.error_message}"
            )
            # Clean up on error too
            cleanup_temp_file(binary_path)

            completion_future.set_result(
                GpuCommandResult(success=False, message=e.error_message)
            )
        except Exception as e:
            logger.error(f"[Worker {worker_id}]: Unexpected error: {str(e)}")

            # Clean up binary file if this was a binary execution
            if len(queue_item) >= 4:
                cleanup_temp_file(queue_item[0])

            completion_future.set_result(
                GpuCommandResult(success=False, message=f"Internal error: {str(e)}")
            )
        finally:
            QUEUE.task_done()


@APP.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "gpu-server"}


@APP.get("/gpu/info")
async def gpu_info():
    """Representative worker GPU inventory for client-side preflight."""
    if not GPU_INFO or "product_name" not in GPU_INFO:
        detail = (GPU_INFO or {}).get("error", "GPU inventory unavailable")
        raise HTTPException(status_code=500, detail=detail)
    return {"service": "gpu-server", **GPU_INFO}


@APP.post("/gpu/binary", response_model=GpuCommandResult)
async def execute_gpu_binary(
    binary: UploadFile = File(..., description="Binary executable to run on GPU"),
    args: Optional[str] = Form(
        "",
        description='JSON array of arguments, e.g. ["--flag", "value"]',
    ),
    env_vars: Optional[str] = Form(
        None, description="Environment variables in JSON format"
    ),
    prefix_command: Optional[str] = Form(
        None,
        description="Command to prefix before the binary (e.g., 'ncu', 'nsys profile')",
    ),
    n_runs: Optional[int] = Form(
        1,
        description="Number of times to run the binary",
    ),
    timeout: Optional[float] = Form(
        3600,
        description="Timeout in seconds for command execution",
    ),
):
    """Execute a binary file on the GPU server"""

    logger.info(
        f"/gpu/binary - Binary: {binary.filename}, Args: {args}, Env vars: {env_vars}, Prefix: {prefix_command}, Timeout: {timeout}s, Queue backlog: {QUEUE.qsize()}"
    )

    try:
        binary_data = await binary.read()
        if not binary_data:
            raise HTTPException(status_code=400, detail="Empty binary file provided")

        parsed_args: list[str] = []
        if args:
            try:
                value = json.loads(args)
                if not isinstance(value, list) or not all(
                    isinstance(item, str) for item in value
                ):
                    raise ValueError
                parsed_args = value
            except (json.JSONDecodeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail="args must be a JSON array of strings",
                )

        parsed_env_vars = None
        if env_vars:
            try:
                parsed_env_vars = json.loads(env_vars)
                if not isinstance(parsed_env_vars, dict):
                    raise ValueError("Environment variables must be a JSON object")
            except (json.JSONDecodeError, ValueError) as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid environment variables JSON: {str(e)}",
                )

        binary_path = save_binary_to_temp(
            binary_data, binary.filename or "gpu_executable"
        )

        completion_future = asyncio.Future()

        # Enqueue the full 7-item request tuple.
        await QUEUE.put(
            (
                binary_path,
                parsed_args,
                parsed_env_vars,
                prefix_command,
                n_runs,
                timeout,
                completion_future,
            )
        )

        await completion_future
        return completion_future.result()

    except asyncio.CancelledError:
        logger.info(f"Request for binary {binary.filename} was cancelled")
        raise HTTPException(status_code=500, detail="Request was cancelled")
    except Exception as e:
        logger.error(f"Error processing binary execution request: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


def run_server(host: str, port: int, log_filepath: str = None):
    """
    Run the GPU execution server with REST API

    Args:
        host: Host to bind the server to
        port: Port to bind the server to
        log_filepath: Optional path to log file for uvicorn logging
    """
    log_config = get_log_config(log_filepath=log_filepath)
    uvicorn.run(
        APP, host=host, port=port, log_config=log_config, timeout_graceful_shutdown=0.1
    )


def main(args):
    # Ensure log directory exists if log path is provided
    if args.log_path:
        log_dir = args.log_path.parent
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
    
    run_server(
        args.host,
        args.port,
        log_filepath=str(args.log_path) if args.log_path else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=2002)
    parser.add_argument(
        "--log_path", type=Path, default=Path("/tmp/kernel_agent/gpu_server.log")
    )
    args = parser.parse_args()

    # Define base environment variables for GPU subprocesses.
    # Per-worker CUDA_VISIBLE_DEVICES pinning is applied in gpu_worker().
    env = os.environ.copy()
    env.setdefault("NVIDIA_TF32_OVERRIDE", "0")

    main(args)
