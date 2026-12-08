import argparse
import asyncio
import os
import shutil
import sys
from loguru import logger
from pathlib import Path

# Add parent directory to path so we can import from root
SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

from src.agents.agent import KernelAgent
from src.agents.knowledge import KnowledgeBase
from src.config import config
from src.resources import TCPClient

# Seed validation/repair (initialize) is expensive: keep at most this many
# operators initializing at once, independently of the operator concurrency.
# Default is 5; INIT_CONCURRENCY can override it for special runs.
try:
    INIT_CONCURRENCY = int(os.getenv("INIT_CONCURRENCY", "5"))
except ValueError as exc:
    raise SystemExit("INIT_CONCURRENCY must be an integer") from exc
if INIT_CONCURRENCY < 1:
    raise SystemExit("INIT_CONCURRENCY must be >= 1")


def experiment_conflict(out_dir: Path, overwrite: bool) -> bool:
    """True when a non-empty experiment directory would be replaced.

    Re-running an experiment name used to rmtree every operator folder
    silently, destroying the previous V*/ versions, logs and error samples.
    """
    if overwrite:
        return False
    try:
        return out_dir.exists() and any(out_dir.iterdir())
    except OSError:
        return False


def build_entries_from_operator_paths(operator_paths):
    """Build problem entries from operator directory paths."""
    entries = []
    for p in operator_paths:
        p = Path(p)
        problem_name = p.name

        init_cu = p / "init.cu"
        driver_cpp = p / "driver.cpp"
        ncu_driver_cpp = p / "ncu_driver.cpp"
        if not (
            init_cu.exists()
            and driver_cpp.exists()
            and ncu_driver_cpp.exists()
        ):
            logger.error(
                f"Operator dir {p} must contain init.cu, driver.cpp, "
                "and ncu_driver.cpp"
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


async def process_problem(
    entry, folder, semaphore, init_semaphore, knowledge, resume=False
):
    """Run one operator; return True only when initialize and run complete."""
    problem_id = entry["id"]
    job_logger = logger.bind(problem_id=problem_id)
    job_logger_id = None
    phase = "initialization"

    async with semaphore:
        try:
            use_resume = bool(resume and (folder / "state.json").exists())
            # Only INIT_CONCURRENCY operators may clear/build/initialize at once.
            async with init_semaphore:
                if use_resume:
                    job_logger.info(
                        f"Resuming from {folder / 'state.json'}"
                    )
                elif folder.exists():
                    # Fresh start: drop all previous artifacts of this operator.
                    shutil.rmtree(folder)
                    job_logger.info(f"Cleared previous artifacts: {folder}")

                agent = KernelAgent(
                    agent_name="kernel_agent",
                    base_folder=folder,
                    logger=job_logger,
                    model=config.MODEL,
                    gpu_model=config.GPU_MODEL,
                    gpu_sm=config.GPU_SM,
                    gpu_form_factor=config.GPU_FORM_FACTOR,
                    test_code_path=entry["driver_cpp_path"],
                    init_code_path=entry["init_cu_path"],
                    knowledge=knowledge,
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
                    filter=lambda record: record["extra"].get("problem_id")
                    == problem_id,
                    # A resumed operator appends to its existing run.log; a
                    # fresh run starts over (its folder was just cleared).
                    mode="a" if use_resume else "w",
                )

                # Fresh: compile + validate the seed, repair if needed,
                # commit V0. Resume: restore state.json without re-measuring.
                await agent.initialize(resume=use_resume)

            phase = "optimization"
            job_logger.info(
                f"Starting optimization with {config.NUM_ITERATIONS} max steps"
            )
            await agent.run()
            job_logger.info(
                f"Optimization completed; committed versions are under {folder}"
            )
            return True
        except Exception as e:
            job_logger.error(f"❌ {phase} failed for {problem_id}: {e}")
            return False
        finally:
            if job_logger_id is not None:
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
        "--overwrite",
        action="store_true",
        help="Replace an existing experiment directory (default: refuse)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continue each operator from folder/state.json when present "
        "(default: on). Use --no-resume to start over; the experiment "
        "directory is kept for operators that have a state file.",
    )
    parser.add_argument(
        "operator_paths",
        nargs="+",
        help="Operator directories to optimize; each must contain init.cu, "
        "driver.cpp, and ncu_driver.cpp",
    )
    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")

    entries = build_entries_from_operator_paths(args.operator_paths)

    # set output directory: output/<output-model-name>/<experiment>
    model_name = config.OUTPUT_MODEL_NAME
    OUT_DIR = ROOT_DIR / "output" / model_name / args.experiment_name

    any_state = any(
        (OUT_DIR / entry["id"] / "state.json").exists()
        for entry in entries
    )
    if not (args.resume and any_state) and experiment_conflict(
        OUT_DIR, args.overwrite
    ):
        print(
            f"Error: experiment directory already exists: {OUT_DIR}\n"
            "Refusing to delete its versions, logs and error samples. "
            "Re-run with --overwrite to replace it, --resume to continue "
            "a run that has state.json, or choose a new --experiment-name.",
            file=sys.stderr,
        )
        return 1

    if not args.resume:
        for entry in entries:
            state_path = OUT_DIR / entry["id"] / "state.json"
            if state_path.exists():
                logger.warning(
                    f"Resume state found at {state_path}, but --no-resume "
                    "was given; this operator will start from scratch."
                )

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

    # Shared services are checked by scripts/check_shared_services.py before
    # this script starts. GPU target values are resolved by the same preflight.
    config.print_config(logger)

    if not config.GPU_MODEL or not config.GPU_SM or not config.GPU_FORM_FACTOR:
        logger.error(
            "GPU_MODEL, GPU_SM, and GPU_FORM_FACTOR must be resolved by "
            "scripts/check_shared_services.py (normally via "
            "scripts/run_kernel_agent.sh)."
        )
        return 1

    # Load and validate the knowledge base once; all agents share it.
    knowledge = KnowledgeBase.load()

    # Operator-level concurrency and a separate initialize concurrency.
    semaphore = asyncio.Semaphore(args.concurrency)
    init_semaphore = asyncio.Semaphore(INIT_CONCURRENCY)

    # Create a list to hold all the tasks
    tasks = []

    logger.info(
        f"Processing {len(entries)} problems "
        f"(concurrency={args.concurrency}, init_concurrency={INIT_CONCURRENCY})"
    )
    for entry in entries:
        problem_id = entry["id"]
        folder = OUT_DIR / problem_id

        # Create a task for this problem
        task = asyncio.create_task(
            process_problem(
                entry,
                folder,
                semaphore,
                init_semaphore,
                knowledge,
                resume=args.resume,
            )
        )
        logger.debug(f"Created task for {problem_id}")
        tasks.append(task)

    logger.info(f"Waiting for {len(tasks)} tasks to complete")
    # Wait for all tasks; a single task failure must not abort the others.
    if tasks:
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await TCPClient.close_session()
    else:
        logger.info("No problems to process")
        results = []
        await TCPClient.close_session()

    succeeded = sum(1 for result in results if result is True)
    failures = [result for result in results if result is not True]
    if failures:
        logger.error(
            f"{len(failures)}/{len(results)} operators failed "
            "initialization or optimization"
        )
        for result in failures:
            if isinstance(result, BaseException):
                logger.error(f"operator task exception: {result!r}")
    if results and succeeded == 0:
        logger.error("No operator completed initialization or optimization.")
        return 1
    return 0


def main():
    try:
        exit_code = asyncio.run(async_main())
    except KeyboardInterrupt:
        logger.error("KeyboardInterrupt detected, exiting...")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Unhandled exception: {e}")
        raise e
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
