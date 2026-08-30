"""
Simple iterative CUDA optimization agent.

Pipeline per problem:
1. Compile + run + NCU-profile the baseline kernel (init.cu).
2. Analyze the profiling data and select an optimization strategy from the
   read-only knowledge base.
3. Let the LLM generate an optimized kernel guided by the strategy.
4. Compile + run + validate the candidate (with automatic LLM repair on
   failures), keep the best candidate, and repeat.

There is no reinforcement learning: no replay buffer, no reward, and no
experience write-back into the knowledge base.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional

from ..config import config
from .database import OptimizationDatabase
from .utils import FeedbackError, extract_code_from_response, generate_code_retry
from .profiling import KernelProfiler


def build_optimization_prompt(
    technique_name: str,
    technique_desc: str,
    code: str,
    driver_code: str = "",
    gpu_info: str = "",
) -> str:
    """Build the strategy-guided code generation prompt.

    Carries only what the generation task needs: the selected strategy
    document, the current kernel code, the driver (calling convention) and
    the target GPU hardware. The knowledge base and NCU profiling data are
    NOT injected here - they already served their purpose in the two
    selection stages.
    """

    driver_section = ""
    if driver_code.strip():
        driver_section = f"""
TEST HARNESS (driver.cpp - shows how the kernel is invoked, the input shapes, and the precision):
```cpp
{driver_code}
```
"""

    gpu_section = ""
    if gpu_info.strip():
        gpu_section = f"""
TARGET GPU HARDWARE (the generated code must compile and run on this GPU):
```
{gpu_info}
```
"""

    return f"""OPTIMIZATION TASK:
You are an expert CUDA optimization agent, and you are provided an optimization plan. Your task is to apply the optimization plan to the current kernel. You will be provided with the current kernel source code, the test harness, the target GPU hardware, and the optimization plan.

OPTIMIZATION STRATEGY: {technique_name}

STRATEGY DESCRIPTION:
{technique_desc}

CURRENT KERNEL ANALYSIS:

SOURCE CODE:
```cuda
{code}
```
{driver_section}{gpu_section}IMPORTANT:
- Keep the exact calling convention shown in the test harness (function
  signature and parameters must not change).
- Respond with the complete kernel code in one ```cuda``` code block, no
  extra text.
"""


class SimpleOptimizationAgent:
    """Iterative knowledge-base-guided CUDA optimization agent (no RL)."""

    def __init__(
        self,
        agent_name: str,
        base_folder: Path,
        logger,
        model: str,
        gpu,
        test_code_path: Path,
        init_code_path: Path,
        database: Optional[OptimizationDatabase] = None,
    ):
        self.agent_name = agent_name
        self.base_folder = Path(base_folder)
        # Everything (V0/V1/..., logs) lives directly in the operator folder.
        self.folder = self.base_folder
        self.folder.mkdir(exist_ok=True, parents=True)
        self.agent_logger = logger.bind(agent_name=self.agent_name, folder=str(self.folder))
        self.model = model
        self.gpu = gpu

        # The operator directory contains driver.cpp (validation harness) and
        # init.cu (the initial code to optimize):
        #   - content -> used in LLM prompts
        #   - path    -> used by the compiler (first compile uses the original file)
        self.test_code_path = test_code_path
        self.test_code = test_code_path.read_text()
        self.init_code_path = init_code_path
        self.init_code = init_code_path.read_text()

        # Selection history file: every tried (bottleneck, technique, outcome)
        # is appended here; the database loads it from disk on each selection.
        self._history_path = self.folder / "selection_history.txt"
        self.database = database or OptimizationDatabase(
            history_path=self._history_path, logger=self.agent_logger
        )
        self.profiler = KernelProfiler(self.test_code_path, self.gpu, self.agent_logger)
        self.num_iterations = config.NUM_ITERATIONS

        # Target GPU hardware document (knowledge_base/gpu/<gpu>.md) injected
        # into prompts so the LLM knows the target architecture.
        self.gpu_info: str = self._load_gpu_info(gpu)

        self.initial_cycles: Optional[int] = None

        # Version counter for V0/V1/V2/... (V0 = validated initial code).
        self.version_count: int = 0

        # NCU summary of the current code (refreshed on every accepted
        # improvement).
        self._last_ncu_log: str = ""

        # Step log: every step (initialize as the seed, then each iteration)
        # is appended as one JSON line to folder/optimization_log.jsonl.
        self._event_log_path = self.folder / "optimization_log.jsonl"
        # Step counter: step 0 = initialization, +1 per logged step.
        self.step_count = 0
        # Version log: every committed version (V0/V1/...) as one JSON line.
        self._versions_path = self.folder / "versions.jsonl"

    # ------------------------------------------------------------------
    # Step / version logs
    # ------------------------------------------------------------------
    @staticmethod
    def _now_str() -> str:
        """Current local time as 'YYYY-MM-DD HH:MM:SS'."""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _log_step(
        self,
        bottleneck,
        technique,
        success: bool,
        cycles,
        message: str,
    ):
        """Append one step line (a JSON object): time, step, bottleneck,
        technique, success, cycles (null when failed), and a one-line
        outcome description."""
        entry = {
            "time": self._now_str(),
            "step": self.step_count,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": success,
            "cycles": cycles,
            "message": message,
        }
        self.step_count += 1
        with open(self._event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_version(self, version, bottleneck, technique, cycles, message):
        """Append one committed-version line (a JSON object; same fields as
        a step, plus the version number and the step it was committed at)."""
        entry = {
            "time": self._now_str(),
            "step": self.step_count,
            "version": version,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": True,
            "cycles": cycles,
            "message": message,
        }
        with open(self._versions_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _record_selection(self, entry: str):
        """Append one selection outcome to selection_history.txt."""
        with open(self._history_path, "a", encoding="utf-8") as f:
            f.write(entry + "\n")

    # ------------------------------------------------------------------
    # GPU info / repair helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _load_gpu_info(gpu) -> str:
        """Load the target GPU hardware document, or "" if unavailable."""
        repo_root = Path(__file__).resolve().parents[2]
        gpu_path = repo_root / "knowledge_base" / "gpu" / f"{gpu.value}.md"
        if gpu_path.exists():
            return gpu_path.read_text(encoding="utf-8")
        return ""

    @staticmethod
    def _classify_error(error_msg: str) -> str:
        """Classify a compile/run failure for the repair prompt."""
        msg = error_msg.lower()
        if "numerics" in msg or "verification failed" in msg:
            return "NUMERICS VERIFICATION FAILURE (the kernel compiled and ran, but produced wrong results)"
        return "COMPILATION ERROR (the code failed to compile)"

    @staticmethod
    def _error_one_line(error_msg: str) -> str:
        """One-line outcome description of a failure (category + first line)."""
        first_line = (error_msg.strip().splitlines() or [""])[0][:200]
        lower = error_msg.lower()
        if "numerics verification" in lower:
            return f"numerics verification failed: {first_line}"
        if "execution failed" in lower or "timeout" in lower:
            return f"execution failed: {first_line}"
        return f"compilation failed: {first_line}"

    @staticmethod
    def _from_first_error(output: str) -> str:
        """Keep everything from the first error line to the end of the output.

        Compile progress before the first error is noise; from the first
        error onward (root cause, cascaded errors, make summary) is what the
        LLM needs. If no error line is found, return the output unchanged.
        """
        lines = output.split("\n")
        for i, line in enumerate(lines):
            if "error" in line.lower() or "undefined reference" in line.lower():
                return "\n".join(lines[i:])
        return output

    async def _generate_repair(
        self,
        code: str,
        error_msg: str,
        strategy: str = "",
    ) -> str:
        """One repair round: classified error + failing code -> LLM fixed code."""
        error_type = self._classify_error(error_msg)
        fix_prompt = self._build_fix_prompt(error_msg, code, error_type, strategy)
        fix_response = await generate_code_retry(
            messages=[{"role": "user", "content": fix_prompt}],
            model=self.model,
            logger=self.agent_logger,
            max_retries=2,
        )
        new_code = extract_code_from_response(fix_response.generations[0])
        if new_code is None:
            raise FeedbackError(
                "Error: The code should be contained within ```cuda / ```cu / ```cpp tags."
            )
        return new_code

    # ------------------------------------------------------------------
    # Baseline: compile + validate (hard requirement) then profile
    # ------------------------------------------------------------------
    async def initialize(self):
        """Compile + validate the initial kernel, repair via the LLM if needed,
        profile it, and commit V0.

        Fails hard (RuntimeError) if the initial code cannot be made correct
        within config.INIT_MAX_FIX_ATTEMPTS repairs.
        """
        # 1) Compile + execute + validate. First attempt uses the ORIGINAL
        #    init.cu; repaired code goes to current.cu.
        compile_path = self.init_code_path
        attempt = 0
        while True:
            try:
                binary_path = await self.profiler.compile_and_validate(compile_path)
                break
            except Exception as e:
                error_msg = self._from_first_error(str(e))
                self.agent_logger.warning(
                    f"Initial kernel failed (attempt {attempt}): {error_msg}"
                )
                self._log_step(
                    None, None, False, None, self._error_one_line(error_msg)
                )
                attempt += 1
                if attempt >= config.INIT_MAX_FIX_ATTEMPTS:
                    raise RuntimeError(
                        f"Initial kernel could not be made correct after "
                        f"{config.INIT_MAX_FIX_ATTEMPTS} repair attempts. Last error: {error_msg}"
                    )
                self.init_code = await self._generate_repair(
                    self.init_code, error_msg
                )
                compile_path = self.folder / "current.cu"
                compile_path.write_text(self.init_code)
                self.agent_logger.info(f"Repair attempt {attempt} generated.")

        # 2) NCU profiling: baseline = 1 full run (NCU data + cycles) + 4
        #    cycles-only runs, all 5 samples averaged in one place.
        init_ncu_log, cycles, kernel_names = await self.profiler.profile_details(
            binary_path, compile_path
        )
        cycles, samples = await self.profiler.profile_average_cycles(
            binary_path, compile_path, kernel_names,
            first_cycles=cycles, total_runs=config.INIT_PROFILE_RUNS,
        )
        self.initial_cycles = cycles
        self.best_cycles = cycles
        self._last_ncu_log = init_ncu_log

        # 3) Compile + validation + profiling all succeeded: commit V0 (the
        #    seed) and record the initialize step.
        # current.cu is written BEFORE the V0 commit: resume is only possible
        # once V0 exists (can_resume), so this ordering guarantees that a
        # resumable run always has current.cu (no kill-window between them).
        (self.folder / "current.cu").write_text(self.init_code)
        self.commit_version(
            0, self.init_code, cycles=cycles, message="initialization succeeded (seed)"
        )
        self.version_count = 1  # next accepted iteration becomes V1
        self._log_step(None, None, True, cycles, "initialization succeeded (seed)")
        self.agent_logger.info(f"Initial cycles samples: {samples} -> average {cycles}")

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    def can_resume(self) -> bool:
        """A previous run exists and can be continued."""
        return (self.folder / "V0").exists()

    def _read_versions(self) -> list:
        """All committed-version entries from versions.jsonl."""
        if not self._versions_path.exists():
            return []
        return [
            json.loads(line)
            for line in self._versions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _load_step_count(self) -> int:
        """Step number to continue with (last logged step + 1), or 0."""
        if not self._event_log_path.exists():
            return 0
        last = None
        with open(self._event_log_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if last:
            try:
                return int(json.loads(last)["step"]) + 1
            except (KeyError, ValueError, TypeError):
                pass
        return 0

    async def resume(self):
        """Redo the interrupted step k, with previous.cu as its input code.

        previous.cu holds the code that step k started from (the last
        accepted code). If it is missing (interrupted between initialize and
        the first iteration), fall back to current.cu (the seed).
        """
        previous_cu = self.folder / "previous.cu"
        current_cu = self.folder / "current.cu"
        resume_cu = previous_cu if previous_cu.exists() else current_cu

        vdirs = sorted(
            (p for p in self.folder.glob("V*") if p.is_dir()),
            key=lambda p: int(p.name[1:]),
        )
        self.version_count = int(vdirs[-1].name[1:]) + 1
        self.step_count = self._load_step_count()

        binary_path = await self.profiler.compile_and_validate(resume_cu)
        ncu_log, cycles, _ = await self.profiler.profile_details(
            binary_path, resume_cu
        )

        self.init_code = resume_cu.read_text()
        self.initial_cycles = cycles
        self._last_ncu_log = ncu_log
        resumed_from = self.step_count - 1
        self._log_step(None, None, True, cycles, f"resumed from step {resumed_from}")
        self.agent_logger.info(
            f"Resumed from step {resumed_from}: {cycles} cycles "
            f"(next version: V{self.version_count})"
        )

        # V0 cycles for context (the full journey baseline).
        v0 = next((v for v in self._read_versions() if v.get("version") == "V0"), None)
        if v0:
            self.agent_logger.info(f"Original baseline (V0): {v0.get('cycles')} cycles")

    # ------------------------------------------------------------------
    # Versioning
    # ------------------------------------------------------------------
    def commit_version(
        self,
        version_idx: int,
        code: str,
        cycles: Optional[int] = None,
        bottleneck=None,
        technique=None,
        message: str = "",
    ):
        """Save a correct-and-improved version as V{idx}/init.cu."""
        vdir = self.folder / f"V{version_idx}"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "init.cu").write_text(code)
        self.agent_logger.info(f"Committed V{version_idx} to {vdir}")
        self._log_version(
            f"V{version_idx}", bottleneck, technique, cycles, message
        )

    def _build_fix_prompt(
        self, error_msg: str, code: str, error_type: str, strategy: str = ""
    ) -> str:
        """Build a repair prompt from a compile/run error and the failing code."""
        fix_prompt_parts = [
            "You are an expert CUDA kernel optimization engineer. A kernel you are working on "
            "needs a correction - this is a normal part of the iterative optimization process. "
            "Everything you need to produce the corrected version is provided below.\n\n",
            f"ERROR TYPE: {error_type}\n\n",
            "ERROR REPORT:\n```\n",
            f"{error_msg}\n",
            "```\n\n",
        ]
        if self.test_code.strip():
            fix_prompt_parts.extend([
                "EXECUTION HARNESS (driver.cpp - the exact calling convention, input shapes "
                "and data types your kernel must satisfy):\n```cpp\n",
                self.test_code,
                "\n```\n\n",
            ])
        fix_prompt_parts.extend([
            "CURRENT KERNEL IMPLEMENTATION (the version that needs correction):\n```cuda\n",
            f"{code}\n",
            "```\n\n",
        ])
        if self.gpu_info:
            fix_prompt_parts.extend([
                "TARGET GPU INFO:\n```\n",
                self.gpu_info,
                "\n```\n\n",
            ])
        if strategy:
            fix_prompt_parts.extend([
                "PREVIOUSLY SELECTED OPTIMIZATION STRATEGY (this strategy was chosen for a "
                "reason - keep applying it while fixing):\n",
                f"{strategy}\n\n",
            ])
        fix_prompt_parts.extend(
            [
                "Please provide the corrected, complete init.cu code in one ```cuda``` code block.\n",
                "The code will be compiled and validated automatically - just focus on making it correct.\n",
            ]
        )
        return "".join(fix_prompt_parts)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    async def run(self) -> Path:
        """Run the iterative optimization loop and return the best result file.

        initialize() must have been called first: it guarantees a validated
        V0 with profiled cycles.
        """
        current_code: str = self.init_code
        current_cycles: Optional[int] = self.initial_cycles

        for iteration in range(self.num_iterations):
            self.agent_logger.info(
                f"=== Iteration {iteration + 1}/{self.num_iterations} "
                f"(current cycles: {current_cycles}) ==="
            )

            # 1) NCU profiling data + code + knowledge base -> LLM picks the
            #    bottleneck, then ONE strategy within it.
            try:
                bottleneck, technique_name, technique_desc = await self.database.select_optimization(
                    self._last_ncu_log, current_code, self.test_code,
                    gpu_info=self.gpu_info,
                )
            except Exception as exc:
                self.agent_logger.warning(f"Strategy selection failed: {exc}")
                bottleneck, technique_name, technique_desc = None, None, None

            if technique_name is None or technique_desc is None:
                self.agent_logger.info(
                    "All optimization techniques have been applied; stopping."
                )
                break

            self.agent_logger.info(
                f"Selected bottleneck: {bottleneck}, technique: {technique_name}"
            )

            # 2) Generate, compile, and validate the optimized candidate.
            # previous.cu = the code this step started from (last accepted);
            # current.cu = this step's LLM-generated code.
            (self.folder / "previous.cu").write_text(current_code)
            try:
                optimized_code, new_cycles, new_ncu_log = await self.apply_optimization(
                    current_code, bottleneck, technique_name, technique_desc
                )
            except Exception as e:
                import traceback

                self.agent_logger.error(
                    f"Iteration {iteration} applying '{technique_name}' failed: {e}\n"
                    f"{traceback.format_exc()}"
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    False,
                    None,
                    self._error_one_line(self._from_first_error(str(e))),
                )
                # All repair attempts failed: record the technique as failed.
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, result: failed"
                )
                continue

            # current_cycles is always set here: initialize() guarantees a
            # profiled V0 baseline.
            assert current_cycles is not None
            speedup = current_cycles / new_cycles  # >1 faster, <1 slower

            # Commit only when the improvement clears the configured
            # threshold (COMMIT_THRESHOLD, e.g. 0.9 = at least 10% faster).
            if new_cycles < current_cycles * config.COMMIT_THRESHOLD:
                current_code = optimized_code
                current_cycles = new_cycles
                self._last_ncu_log = new_ncu_log
                # Commit the improved version as V1/V2/...
                self.commit_version(
                    self.version_count,
                    optimized_code,
                    cycles=new_cycles,
                    bottleneck=bottleneck,
                    technique=technique_name,
                    message=f"passed, speedup {speedup:.2f}x",
                )
                self.version_count += 1
                # The accepted code advanced: previous.cu follows it, so an
                # interruption right after this step resumes with the right
                # input for the next step.
                (self.folder / "previous.cu").write_text(optimized_code)
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, "
                    f"result: speedup {speedup:.2f}x (committed)"
                )
                self.agent_logger.info(
                    f"Iteration {iteration}: new best {new_cycles} cycles "
                    f"({speedup:.2f}x vs previous) via {technique_name}"
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    True,
                    new_cycles,
                    f"passed, committed V{self.version_count - 1}, speedup {speedup:.2f}x",
                )
            else:
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, "
                    f"result: speedup {speedup:.2f}x (not committed)"
                )
                self.agent_logger.info(
                    f"Iteration {iteration}: candidate below commit threshold "
                    f"({new_cycles} vs {current_cycles} cycles, {speedup:.2f}x); keeping current code."
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    True,
                    new_cycles,
                    f"passed, no commit, speedup {speedup:.2f}x",
                )

        # ------------------------------------------------------------------
        # Finalize: the best result is simply the last committed version
        # (initialize guarantees V0 exists).
        # ------------------------------------------------------------------
        best_file = self.folder / f"V{self.version_count - 1}" / "init.cu"
        self.agent_logger.info(
            f"Optimization finished. Best result: {best_file} "
            f"({self.initial_cycles} -> {current_cycles} cycles)"
        )
        return best_file

    # ------------------------------------------------------------------
    # Single optimization step
    # ------------------------------------------------------------------
    async def apply_optimization(
        self,
        code: str,
        bottleneck,
        technique_name: str,
        technique_desc: str,
    ) -> Tuple[str, int, str]:
        """Generate one optimized candidate and validate it.

        Every generate/repair + compile attempt is one logged step (not only
        the successful one). Returns (optimized_code, cycles, ncu_log).
        """

        prompt = build_optimization_prompt(
            technique_name,
            technique_desc,
            code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
        )

        self.agent_logger.info(f"Generating optimized code for {technique_name} (LLM)...")
        response = await generate_code_retry(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            logger=self.agent_logger,
            max_retries=3,
        )
        optimized_code = extract_code_from_response(response.generations[0])
        if optimized_code is None:
            # The LLM forgot the code fence: repair it like any other failure
            # (one explicit retry) instead of abandoning the technique.
            self.agent_logger.warning(
                "Generation response had no code block; retrying with a repair prompt"
            )
            optimized_code = await self._generate_repair(
                code,
                "The previous response did not contain a ```cuda``` code block.",
                strategy=f"{technique_name}: {technique_desc}",
            )
        self.agent_logger.info(
            f"LLM generated code: {len(optimized_code)} chars"
        )

        # Compile / run / profile with automatic LLM repair on failure.
        attempt_idx = 0
        new_cycles = 0
        new_ncu_log = ""

        while attempt_idx < config.ITER_MAX_FIX_ATTEMPTS:
            # current.cu always holds this step's LLM-generated code (whether
            # or not it compiles/validates); it doubles as the compile input
            # and as the resume point.
            filepath = self.folder / "current.cu"
            filepath.write_text(optimized_code)

            self.agent_logger.info(
                f"Attempt {attempt_idx}: compiling and validating..."
            )
            try:
                binary_path = await self.profiler.compile_and_validate(filepath)

                # Compile + validation passed: single full NCU run.
                self.agent_logger.info(
                    f"Attempt {attempt_idx}: compile + validation passed, profiling..."
                )
                new_ncu_log, new_cycles, _ = await self.profiler.profile_details(
                    binary_path, filepath
                )
                return optimized_code, new_cycles, new_ncu_log
            except Exception as e:
                error_msg = self._from_first_error(str(e))
                self.agent_logger.warning(
                    f"Attempt {attempt_idx} failed: {error_msg}"
                )
                # Every generate/repair + compile attempt is its own step.
                self._log_step(
                    bottleneck,
                    technique_name,
                    False,
                    None,
                    self._error_one_line(error_msg),
                )

                attempt_idx += 1
                if attempt_idx >= config.ITER_MAX_FIX_ATTEMPTS:
                    raise

                optimized_code = await self._generate_repair(
                    optimized_code,
                    error_msg,
                    strategy=f"{technique_name}: {technique_desc}",
                )

        # Unreachable: the loop either returns or raises.
        raise RuntimeError(f"Failed to apply optimization {technique_name}")

    # ------------------------------------------------------------------
    # NCU profiling (split: compile+validate / full details / cycles-only)
    # ------------------------------------------------------------------
