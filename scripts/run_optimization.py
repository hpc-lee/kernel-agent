import argparse
import asyncio
import shutil
import sys
from loguru import logger
from pathlib import Path

# Add parent directory to path so we can import from root
SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

from src.agents.agent import KernelAgent
from src.config import config
from src.resources import TCPClient
from src.servers.management import test_server_connection


def build_entries_from_operator_paths(operator_paths):
    """Build problem entries from repo-relative operator directory paths."""
    entries = []
    for p in operator_paths:
        p = Path(p)
        problem_name = p.name

        init_cu = p / "init.cu"
        driver_cpp = p / "driver.cpp"
        if not init_cu.exists() or not driver_cpp.exists():
            logger.error(
                f"Operator dir {p} is missing init.cu or driver.cpp"
            )
            sys.exit(1)

        entries.append(
            {
                "id": problem_name,
                "init_cu_path": init_cu,
                "driver_cpp_path": driver_cpp,
            }
        )
    return entries


async def process_problem(entry, folder, semaphore):
    """Run the iterative optimization loop for one operator."""
    problem_id = entry["id"]
    job_logger = logger.bind(problem_id=problem_id)
    async with semaphore:
        if folder.exists():
            # Fresh start: drop all previous artifacts of this operator.
            shutil.rmtree(folder)
            job_logger.info(f"Cleared previous artifacts: {folder}")

        agent = KernelAgent(
            agent_name="ncu_optimization",
            base_folder=folder,
            logger=job_logger,
            model=config.MODEL,
            gpu_model=config.GPU_MODEL,
            gpu_sm=config.GPU_SM,
            gpu_form_factor=config.GPU_FORM_FACTOR,
            test_code_path=entry["driver_cpp_path"],
            init_code_path=entry["init_cu_path"],
        )

        # Attach run.log AFTER the (possible) directory wipe + recreate:
        # an earlier add would open the file, rmtree would unlink it, and
        # the operator would lose its log for the whole run.
        job_logger_id = job_logger.add(
            folder / "run.log",
            level=config.LOG_LEVEL,
            backtrace=True,
            diagnose=True,
            format=config.CUSTOM_LOGGER_FORMAT,
            filter=lambda record: record["extra"].get("problem_id") == problem_id,
            mode="w",
        )

        # Start fresh: compile + validate the seed, repair if needed, commit V0.
        try:
            await agent.initialize()
        except Exception as e:
            job_logger.error(f"❌ Initialization failed for {problem_id}: {e}")
            job_logger.remove(job_logger_id)
            return

        job_logger.info(
            f"Starting optimization with {config.NUM_ITERATIONS} iterations"
        )
        best_version_file = await agent.run()

        if best_version_file is not None:
            job_logger.info(f"Optimization completed. Best result: {best_version_file}")
        else:
            job_logger.error("Optimization failed to produce any valid results")

        job_logger.remove(job_logger_id)


async def async_main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-name",
        type=str,
        required=True,
        help="Name of this experiment; results go to output/<model>/<experiment-name>/",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of problems to process in parallel (default: 1)",
    )
    parser.add_argument(
        "operator_paths",
        nargs="+",
        help="Repo-relative operator directories to optimize, "
        "e.g. data/kernelbench-cuda/level1/001_Square_matrix_multiplication",
    )
    args = parser.parse_args()

    entries = build_entries_from_operator_paths(args.operator_paths)

    # set output directory: output/<output-model-name>/<experiment>
    model_name = config.OUTPUT_MODEL_NAME
    OUT_DIR = ROOT_DIR / "output" / model_name / args.experiment_name

    # configure loggers
    log_file = OUT_DIR / "run.log"
    logger.configure(
        handlers=[
            dict(
                sink=sys.stderr,
                format=config.CUSTOM_LOGGER_FORMAT,
                level=config.LOG_LEVEL,
                colorize=True,
                backtrace=True,
                diagnose=True,
            ),
            dict(
                sink=log_file,
                format=config.CUSTOM_LOGGER_FORMAT,
                level=config.LOG_LEVEL,
                colorize=False,
                backtrace=True,
                diagnose=True,
            ),
        ],
        extra=dict(agent_name="main", attempt_id=None, task_id=None),
    )
    logger.info(f"Logging to {log_file}")

    # Servers are started by scripts/run_kernel_agent.sh; the URLs come from
    # the environment (COMPILE_SERVER_URL / GPU_SERVER_URL). Verify that
    # both are configured and healthy before running.
    compile_url = config.COMPILE_SERVER_URL
    gpu_url = config.GPU_SERVER_URL

    if not compile_url:
        logger.error("COMPILE_SERVER_URL is not set.")
        return
    if not gpu_url:
        logger.error("GPU_SERVER_URL is not set.")
        return

    if not test_server_connection(None, compile_url, 10):
        logger.error(f"Shared compile service at {compile_url} is not reachable.")
        return
    if not test_server_connection(None, gpu_url, 10):
        logger.error(f"Shared GPU service at {gpu_url} is not reachable.")
        return

    config.print_config(logger)

    if not config.GPU_MODEL or not config.GPU_SM or not config.GPU_FORM_FACTOR:
        logger.error(
            "GPU_MODEL, GPU_SM, and GPU_FORM_FACTOR must be set in "
            "scripts/run_kernel_agent.sh (e.g. export GPU_MODEL=a40; "
            "export GPU_SM=sm_86; export GPU_FORM_FACTOR=pcie)."
        )
        return

    # Create a semaphore to limit concurrency
    semaphore = asyncio.Semaphore(args.concurrency)

    # Create a list to hold all the tasks
    tasks = []

    logger.info(f"Processing {len(entries)} problems")
    for entry in entries:
        problem_id = entry["id"]
        folder = OUT_DIR / problem_id

        # Create a task for this problem
        task = asyncio.create_task(
            process_problem(entry, folder, semaphore)
        )
        logger.debug(f"Created task for {problem_id}")
        tasks.append(task)

    logger.info(f"Waiting for {len(tasks)} tasks to complete")
    # Wait for all tasks to complete
    if tasks:
        logger.info(f"Processing {len(tasks)} problems")
        await asyncio.gather(*tasks)
    else:
        logger.info("No problems to process")

    await TCPClient.close_session()


def main():
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        logger.error("KeyboardInterrupt detected, exiting...")
    except Exception as e:
        logger.error(f"Unhandled exception: {e}")
        raise e


if __name__ == "__main__":
    main()
