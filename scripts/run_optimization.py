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
from src.agents.artifacts import now_str
from src.agents.cute_index import CuteIndexError
from src.agents.errors import ServiceUnavailableAbort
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


def prepare_experiment_dir(out_dir: Path, resume: bool, any_state: bool) -> bool:
    """Keep the experiment for resume, or delete it as one unit.

    Deletion is per experiment, not per operator: a fresh start removes the
    whole experiment directory (all operators, logs and versions). Returns
    True when the existing directory is kept for resume.
    """
    resuming = resume and any_state
    if resuming:
        logger.info(f"Resuming existing experiment directory: {out_dir}")
        return True
    if not resume and any_state:
        logger.warning(
            f"RESUME=false is set; clearing the entire experiment "
            f"directory and starting over: {out_dir}"
        )
    if out_dir.exists():
        shutil.rmtree(out_dir)
        logger.info(f"Cleared previous experiment directory: {out_dir}")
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


async def _run_problem_tasks(tasks):
    """Wait for operator tasks; a dead shared service cancels the rest.

    The abort is re-raised after every pending task is cancelled: all
    operators share the same compile/GPU service, so one dead service ends
    the experiment rather than being counted as many operator failures.
    """
    if not tasks:
        return []
    done, pending = await asyncio.wait(
        tasks, return_when=asyncio.FIRST_EXCEPTION
    )
    abort = None
    for task in done:
        if task.cancelled():
            continue
        exc = task.exception()
        if isinstance(exc, (ServiceUnavailableAbort, CuteIndexError)):
            abort = exc
            break
    if abort is not None:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise abort
    if pending:
        more_done, pending = await asyncio.wait(pending)
        done |= more_done
    results = []
    for task in tasks:
        if task.cancelled():
            results.append(None)
        else:
            try:
                results.append(task.result())
            except BaseException as exc:
                results.append(exc)
    return results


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

                # Attach run.log after the wipe/recreate so rmtree cannot unlink it.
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
        except ServiceUnavailableAbort:
            # Not an operator failure: the shared service itself is down.
            raise
        except CuteIndexError:
            # Not an operator failure: the host CUTLASS install is missing.
            raise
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
    resume = config.RESUME
    prepare_experiment_dir(OUT_DIR, resume, any_state)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    print(f"Timezone: {now_str()} (Asia/Shanghai, UTC+08:00)")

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

    semaphore = asyncio.Semaphore(args.concurrency)
    init_semaphore = asyncio.Semaphore(INIT_CONCURRENCY)

    tasks = []

    logger.info(
        f"Processing {len(entries)} problems "
        f"(concurrency={args.concurrency}, init_concurrency={INIT_CONCURRENCY})"
    )
    for entry in entries:
        problem_id = entry["id"]
        folder = OUT_DIR / problem_id

        task = asyncio.create_task(
            process_problem(
                entry,
                folder,
                semaphore,
                init_semaphore,
                knowledge,
                resume=resume,
            )
        )
        logger.debug(f"Created task for {problem_id}")
        tasks.append(task)

    logger.info(f"Waiting for {len(tasks)} tasks to complete")
    # Wait for all tasks; a single operator failure must not abort the others,
    # but a dead shared service cancels the rest and ends the experiment.
    if tasks:
        try:
            results = await _run_problem_tasks(tasks)
        except ServiceUnavailableAbort as exc:
            logger.error(
                "Shared service unavailable; aborting the whole experiment: "
                f"{exc}"
            )
            return 3
        except CuteIndexError as exc:
            logger.error(
                "CUTLASS headers unavailable; aborting the whole experiment: "
                f"{exc}"
            )
            return 3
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
