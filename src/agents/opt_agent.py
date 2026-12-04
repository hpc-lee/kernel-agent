"""
Single-shape iterative CUDA optimization agent.

Per operator:
1. Initialize: compile + validate the seed, repair via the LLM if needed and
   write the corrected code back to init.cu, then commit V0 with the driver's
   e2e measurement.
2. Each iteration: lightweight NCU kernel durations -> launcher/kernel route ->
   LLM picks the bottleneck and one strategy -> LLM generates a candidate ->
   lint (nvcc) + compile + validate + e2e -> commit when speedup > 1.02.

There is no reinforcement learning and no experience write-back.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional

from ..config import config
from .anti_cheat import anti_cheat_section
from .code_pitfalls import pitfalls_for_error, pitfalls_for_technique
from .database import OptimizationDatabase
from .evaluator import KernelEvaluator
from .ncu_profiler import KernelProfiler
from .utils import (
    CompileError,
    ExecutionError,
    FeedbackError,
    LintError,
    NumericsError,
    ProtocolError,
    StabilityError,
    compile_cu,
    extract_code_from_response,
    extract_error_report,
    lint_cu,
    llm_request_retry,
)

# Repair budget, hard-coded and shared by initialization and every iteration step.
MAX_FIX_ATTEMPTS = 10
# Commit only when previous_e2e / candidate_e2e > 1.02 (geometric speedup).
COMMIT_SPEEDUP_THRESHOLD = 1.02
# Non-kernel share above this routes the step to launcher-side optimization.
LAUNCHER_ROUTE_SHARE = 0.20
# Bottleneck categories are loaded from the knowledge base; route membership
# comes from each entry's "route" field (no category names hardcoded here).


def build_optimization_prompt(
    technique_name: str,
    technique_desc: str,
    code: str,
    driver_code: str = "",
    gpu_info: str = "",
    bottleneck: str = "",
    route: str = "",
    evidence: str = "",
    ncu_log: str = "",
) -> str:
    """Build the strategy-guided code generation prompt.

    Carries the diagnosis (bottleneck + route), the measured evidence, the
    strategy document, the current kernel, the top-kernel NCU profile, the
    driver contract, and the target GPU hardware.
    """

    diagnosis_section = ""
    if bottleneck or route or evidence:
        diagnosis_section = f"""
DIAGNOSIS:
- Bottleneck: {bottleneck or "n/a"}
- Route: {route or "n/a"}

MEASURED EVIDENCE:
{evidence or "- (not provided)"}
"""

    ncu_section = ""
    if ncu_log.strip():
        ncu_section = f"""
TOP-KERNEL NCU PROFILE:
```
{ncu_log}
```
"""

    driver_section = ""
    if driver_code.strip():
        driver_section = f"""
TEST HARNESS (driver.cpp - the exact calling convention, input shapes and precision):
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

    pitfall_section = pitfalls_for_technique(technique_name)
    pitfall_section = f"\n{pitfall_section}\n" if pitfall_section else ""

    return f"""OPTIMIZATION TASK:
You are an expert CUDA optimization engineer. Apply exactly the following
optimization strategy to the current kernel. The diagnosis and measured
evidence tell you what to optimize; the strategy document tells you how.

{diagnosis_section}
OPTIMIZATION STRATEGY: {technique_name}

STRATEGY DOCUMENT:
{technique_desc}
{pitfall_section}
CURRENT KERNEL (complete file):
```cuda
{code}
```
{ncu_section}{driver_section}{gpu_section}
HARD CONSTRAINTS:
- Keep the exact launch_gpu_implementation signature and parameter types.
- Return the COMPLETE kernel file in one ```cuda code block, no extra text.
- Do not modify the driver or the test harness.
- Preserve fp32 semantics; do not trade correctness for speed beyond the 1e-2 tolerance.
- Apply only changes motivated by the strategy and measured evidence; keep
  unrelated code intact.

{anti_cheat_section(technique_name)}"""


class SimpleOptimizationAgent:
    """Iterative knowledge-base-guided CUDA optimization agent (no RL)."""

    def __init__(
        self,
        agent_name: str,
        base_folder: Path,
        logger,
        model: str,
        gpu_model: str,
        gpu_sm: str,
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
        self.gpu_model = gpu_model
        self.gpu_sm = gpu_sm

        # The operator directory contains driver.cpp (validation harness) and
        # init.cu (the initial code to optimize):
        #   - content -> used in LLM prompts
        #   - path    -> used by the compiler (first compile uses the original file)
        self.test_code_path = test_code_path
        self.test_code = test_code_path.read_text()
        # Dedicated one-launch driver for NCU (keeps replay cheap); falls back
        # to the validation driver when the operator has no ncu_driver.cpp.
        candidate = test_code_path.parent / "ncu_driver.cpp"
        self.ncu_driver_path = candidate if candidate.exists() else None
        self.init_code_path = init_code_path
        self.init_code = init_code_path.read_text()

        # Selection history file: every tried (bottleneck, technique, outcome)
        # is appended here; the database loads it from disk on each selection.
        self._history_path = self.folder / "selection_history.txt"
        self.database = database or OptimizationDatabase(
            history_path=self._history_path,
            proposal_dir=self.folder,
            logger=self.agent_logger,
        )
        self.evaluator = KernelEvaluator(
            self.test_code_path, self.gpu_sm, self.agent_logger
        )
        self.profiler = KernelProfiler(self.agent_logger)
        self.num_iterations = config.NUM_ITERATIONS

        # Target GPU hardware document (knowledge_base/gpu/<gpu>.md) injected
        # into prompts so the LLM knows the target architecture.
        self.gpu_info: str = self._load_gpu_info(gpu_model)

        self.initial_e2e: Optional[float] = None

        # Version counter for V0/V1/V2/... (V0 = validated initial code).
        self.version_count: int = 0

        # NCU summary of the current code (refreshed on every accepted
        # improvement).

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
        e2e_ms,
        message: str,
        retry: Optional[int] = None,
        retry_max: Optional[int] = None,
    ):
        """Append one step/retry line (a JSON object).

        ``step`` is the strategy iteration; ``retry`` is the repair attempt
        inside that step. Step is advanced by run(), never by logging.
        """
        entry = {
            "time": self._now_str(),
            "step": self.step_count,
            "retry": retry,
            "retry_max": retry_max,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": success,
            "e2e_ms": e2e_ms,
            "message": message,
        }
        with open(self._event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_version(self, version, bottleneck, technique, e2e_ms, message):
        """Append one committed-version line (a JSON object; same fields as
        a step, plus the version number and the step it was committed at)."""
        entry = {
            "time": self._now_str(),
            "step": self.step_count,
            "version": version,
            "bottleneck": bottleneck,
            "technique": technique,
            "success": True,
            "e2e_ms": e2e_ms,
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
    def _load_gpu_info(gpu_model: str) -> str:
        """Load the target GPU hardware document, or "" if unavailable."""
        repo_root = Path(__file__).resolve().parents[2]
        gpu_path = repo_root / "knowledge_base" / "gpu" / f"{gpu_model}.md"
        if gpu_path.exists():
            return gpu_path.read_text(encoding="utf-8")
        return ""

    @staticmethod
    def _classify_error(error) -> str:
        """Classify an exception or message for the repair prompt."""
        msg = str(error).lower()
        hang = (
            "timeout" in msg
            or "timed out" in msg
            or "hang" in msg
            or "deadlock" in msg
        )
        if isinstance(error, LintError):
            return (
                "LINT / SYNTAX ERROR (nvcc rejected the candidate before the "
                "full build)"
            )
        if isinstance(error, CompileError):
            return "COMPILATION ERROR (the candidate failed to compile)"
        if isinstance(error, NumericsError):
            return (
                "NUMERICS VERIFICATION FAILURE (the kernel compiled and ran, "
                "but produced wrong results)"
            )
        if isinstance(error, ExecutionError):
            if hang:
                return (
                    "HANG / TIMEOUT (the kernel compiles and launches but does "
                    "not finish within the execution budget)"
                )
            return (
                "CUDA RUNTIME ERROR (the kernel compiled but failed while "
                "executing)"
            )
        if isinstance(error, ProtocolError):
            return (
                "DRIVER PROTOCOL ERROR (the kernel ran but the driver output "
                "violated the passed/BENCH_LINE contract)"
            )
        if isinstance(error, StabilityError):
            return (
                "STABILITY FAILURE UNDER REPEATED INVOCATION (the kernel passed "
                "its single correctness check but crashed or hung on a later "
                "repeat of the same call - probabilistic fault: race condition, "
                "cluster/barrier misuse, or boundary-dependent illegal memory "
                "access. Fix the synchronization or access pattern; do not just "
                "retry the same code)"
            )

        if "lint failed" in msg:
            return (
                "LINT / SYNTAX ERROR (nvcc rejected the candidate before the "
                "full build)"
            )
        if "numerics" in msg or "verification failed" in msg:
            return (
                "NUMERICS VERIFICATION FAILURE (the kernel compiled and ran, "
                "but produced wrong results)"
            )
        if hang:
            return (
                "HANG / TIMEOUT (the kernel compiles and launches but does "
                "not finish within the execution budget)"
            )
        if (
            "execution failed" in msg
            or "cuda error" in msg
            or "illegal memory" in msg
        ):
            return (
                "CUDA RUNTIME ERROR (the kernel compiled but failed while "
                "executing)"
            )
        return "COMPILATION ERROR (the candidate failed to compile)"

    @staticmethod
    def _numerics_diagnostics(error_msg: str) -> str:
        """Mismatch count + first mismatch location for numerics repairs."""
        match = re.search(r"failed:\s*(\d+)\s*/\s*(\d+)", error_msg or "")
        fails = [
            line.strip()
            for line in (error_msg or "").splitlines()
            if re.match(r"\s*(FAIL\b|failed:)", line, re.I)
        ]
        bits = []
        if match:
            bits.append(f"{match.group(1)}/{match.group(2)} checks failed")
        elif fails:
            bits.append(f"{len(fails)} failing check lines")
        if fails:
            bits.append(f"first mismatch: {fails[0][:200]}")
        return "NUMERICS DIAGNOSTICS: " + "; ".join(bits) + ".\n" if bits else ""

    @staticmethod
    def _repair_guidance(
        error_type: str, attempt: int, code: str, error_msg: str
    ) -> str:
        """Attempt-aware defect guidance (company repair-prompt branches)."""
        kind = (error_type or "").lower()
        if "hang" in kind:
            return (
                "The kernel compiles and launches but does not finish - a "
                "deadlock, an infinite loop, a barrier/grid.sync misuse, or a "
                "pathological launch geometry. Fix ONLY the hang (missing "
                "bounds/terminating conditions, an over-synchronizing construct) "
                "with a MINIMAL change.\n"
            )
        if "numerics" in kind:
            diagnostics = SimpleOptimizationAgent._numerics_diagnostics(error_msg)
            if attempt <= 2:
                return diagnostics + (
                    "The kernel compiled and ran but produced wrong results. "
                    "Use the mismatch COUNT and FIRST mismatch location above to "
                    "classify the failure: all/most elements wrong => precision or "
                    "indexing; a sparse few wrong => a race or a partially "
                    "uninitialized path. Check only the matching classic causes, "
                    "in order: (1) precision - harness dtype vs the types the "
                    "kernel loads/stores/computes in; (2) indexing - off-by-one in "
                    "tiling/swizzling or an accumulator not reset per tile; "
                    "(3) uninitialized or partially written output; "
                    "(4) synchronization ordering (a stale stage read after an "
                    "early arrive). Pick the most probable cause, fix it, stop.\n"
                )
            async_note = ""
            if any(
                token in code
                for token in (
                    "cp.async",
                    "cuda::memcpy_async",
                    "mbarrier",
                    "__pipeline",
                    "cuda::pipeline",
                )
            ):
                async_note = (
                    "Your code contains async-copy/pipeline constructs: make the "
                    "synchronization conservatively correct in one pass - "
                    "strengthen every async-copy barrier (add the missing fence/"
                    "wait/arrive, make stage reuse strictly ordered) and remove "
                    "any read-before-ready path.\n"
                )
            return diagnostics + (
                f"This is repair attempt {attempt} of this defect - previous "
                "hypotheses have NOT located it by exhaustive analysis. Do NOT "
                "re-derive the whole pipeline by hand again.\n"
                + async_note
                + "If the mismatch magnitudes are comparable to the output scale "
                "(not a sparse few elements), treat this as an "
                "ACCUMULATION-PRECISION defect: raise the intermediate precision "
                "of the reduction path (double/Kahan/compensated summation for "
                "fp32 accumulation, fp32 for fp16) in one pass instead of hunting "
                "further. Re-check only the indexing of the FIRST mismatched "
                "element above. If you cannot pinpoint the defect, SIMPLIFY the "
                "most recently changed construct (not the whole kernel).\n"
            )
        if "stability" in kind:
            return (
                "The kernel passed its single correctness check but failed under "
                "repeated launches. This is a probabilistic fault, not a numerics "
                "precision issue: a race condition, cluster/barrier misuse, or a "
                "boundary-dependent illegal access that only triggers in some "
                "residency states. Fix the synchronization or access pattern; do "
                "NOT just resend the same code.\n"
            )
        if "runtime" in kind or "protocol" in kind:
            if attempt <= 2:
                return (
                    "The error above is a RUNTIME trap, not a compile error: the "
                    "code compiled and linked, but the kernel or its launch failed "
                    "at run time; CUDA reports it asynchronously, so the API call "
                    "in the stack trace is NOT where the fault is. Check, in order "
                    "of likelihood: (1) inline PTX - wrong constraint letter "
                    '("r" vs "l" vs "h"), wrong operand width/order, or an '
                    "instruction shape the ISA does not support (e.g. wgmma tf32 "
                    "is k8, not k16); (2) mbarrier/cluster protocol - arrival "
                    "counts that do not match waiters, expect_tx byte counts that "
                    "do not match the TMA copy; (3) dynamic shared memory > 48 KB "
                    "without the preceding cudaFuncSetAttribute; (4) launch "
                    "geometry - blockDim > 1024, cluster mismatch, too many "
                    "registers/smem; (5) an out-of-bounds or misaligned access "
                    "(check vectorized loads and swizzled smem index math first). "
                    "Pick the most probable cause, fix it, stop.\n"
                )
            return (
                f"The error above is a RUNTIME trap, not a compile error. This is "
                f"repair attempt {attempt} of this defect - localized hypotheses "
                "have NOT cleared it, and asynchronous CUDA reporting means the "
                "stack trace cannot localize the fault. Do NOT re-derive the whole "
                "kernel again. In one pass: audit EVERY inline-PTX block against "
                "its ISA shape and constraint letters, make every async barrier's "
                "arrival count match its waiters and every expect_tx match the "
                "copy size, and guard every vectorized access with a "
                "provable-alignment or scalar fallback. If one construct cannot be "
                "proven correct, replace it with the plain-CUDA equivalent rather "
                "than keep debugging it.\n"
            )
        return (
            "The error above is a compile/link/syntax defect. Fix ONLY the "
            "concrete error lines.\n"
        )

    @staticmethod
    def _error_one_line(error_msg: str) -> str:
        """One-line outcome description of a failure (category + first line)."""
        first_line = (error_msg.strip().splitlines() or [""])[0][:200]
        lower = error_msg.lower()
        if "stability" in lower or "repeated launch" in lower:
            return f"stability failure: {first_line}"
        if "numerics verification" in lower:
            return f"numerics verification failed: {first_line}"
        if "execution failed" in lower or "timeout" in lower:
            return f"execution failed: {first_line}"
        return f"compilation failed: {first_line}"

    async def _generate_repair(
        self,
        code: str,
        error_msg: str,
        error=None,
        strategy: str = "",
        technique: str = "",
        bottleneck: str = "",
        route: str = "",
        evidence: str = "",
        attempt: int = 1,
    ) -> str:
        """One repair round: classified error + failing code -> LLM fixed code."""
        error_type = self._classify_error(error if error is not None else error_msg)
        fix_prompt = self._build_fix_prompt(
            error_msg,
            code,
            error_type,
            strategy,
            technique=technique,
            bottleneck=bottleneck,
            route=route,
            evidence=evidence,
            attempt=attempt,
        )
        fix_response = await llm_request_retry(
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
    # Initialize: compile + validate the seed, repair if needed, commit V0
    # ------------------------------------------------------------------
    async def initialize(self):
        """Compile + validate the initial kernel, repair via the LLM if needed,
        read the driver's e2e baseline, and commit V0.

        Fails hard (RuntimeError) if the initial code cannot be made correct
        within MAX_FIX_ATTEMPTS repairs.
        """
        # 1) Compile + execute + validate. First attempt uses the ORIGINAL
        #    init.cu; repaired code goes to current.cu.
        compile_path = self.init_code_path
        attempt = 0
        repaired = False
        while True:
            try:
                await self.evaluator.compile_and_validate(compile_path)
                break
            except Exception as e:
                error_msg = extract_error_report(e)
                self.agent_logger.warning(
                    f"Initial kernel failed (attempt {attempt}): {error_msg}"
                )
                self._log_step(
                    None,
                    None,
                    False,
                    None,
                    f"step 0, retry {attempt + 1}/{MAX_FIX_ATTEMPTS}: "
                    f"{self._error_one_line(error_msg)}",
                    retry=attempt + 1,
                    retry_max=MAX_FIX_ATTEMPTS,
                )
                attempt += 1
                if attempt >= MAX_FIX_ATTEMPTS:
                    raise RuntimeError(
                        f"Initial kernel could not be made correct after "
                        f"{MAX_FIX_ATTEMPTS} repair attempts. Last error: {error_msg}"
                    )
                self.init_code = await self._generate_repair(
                    self.init_code, error_msg, error=e, attempt=attempt
                )
                repaired = True
                compile_path = self.folder / "current.cu"
                compile_path.write_text(self.init_code)
                self.agent_logger.info(f"Repair attempt {attempt} generated.")

        if repaired:
            self.init_code_path.write_text(self.init_code)
            self.agent_logger.info(
                f"Seed repaired; wrote corrected code back to {self.init_code_path}"
            )

        # 2) The driver's bench already produced the e2e measurements; no
        #    initial NCU collection is needed.
        e2e = self.evaluator.last_e2e_geomean
        self.initial_e2e = e2e

        # 3) Commit V0 (the seed) and record the initialize step.
        (self.folder / "current.cu").write_text(self.init_code)
        self.commit_version(
            0, self.init_code, e2e_ms=e2e, message="initialization succeeded (seed)"
        )
        self.version_count = 1  # next accepted iteration becomes V1
        self._log_step(None, None, True, e2e, "initialization succeeded (seed)")
        self.agent_logger.info(f"Initial e2e (geomean over shapes): {e2e:.6f} ms")

    # ------------------------------------------------------------------
    # Versioning
    # ------------------------------------------------------------------
    def commit_version(
        self,
        version_idx: int,
        code: str,
        e2e_ms: Optional[float] = None,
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
            f"V{version_idx}", bottleneck, technique, e2e_ms, message
        )

    def _build_fix_prompt(
        self,
        error_msg: str,
        code: str,
        error_type: str,
        strategy: str = "",
        technique: str = "",
        bottleneck: str = "",
        route: str = "",
        evidence: str = "",
        attempt: int = 1,
        max_attempts: int = MAX_FIX_ATTEMPTS,
    ) -> str:
        """Build a repair prompt for a failed candidate."""
        parts = [
            "You are repairing a CUDA candidate inside an iterative optimization "
            "loop. The optimization direction has already been chosen; fix the "
            "failure without abandoning that direction.\n\n",
        ]

        if bottleneck or route or strategy or evidence:
            parts.append("OPTIMIZATION DIRECTION:\n")
            if bottleneck:
                parts.append(f"- Bottleneck: {bottleneck}\n")
            if route:
                parts.append(f"- Route: {route}\n")
            if strategy:
                parts.append(f"- Strategy: {strategy}\n")
            if evidence:
                parts.append(f"\nMEASURED EVIDENCE:\n{evidence}\n")
            parts.append("\n")

        parts.extend([
            f"ERROR TYPE: {error_type} (repair attempt {attempt}/{max_attempts})\n\n",
            "ERROR REPORT:\n```\n",
            f"{error_msg}\n",
            "```\n\n",
        ])
        guidance = self._repair_guidance(error_type, attempt, code, error_msg)
        if guidance:
            parts.append(guidance + "\n")
        pitfall_section = pitfalls_for_error(error_msg, technique)
        if pitfall_section:
            parts.append(pitfall_section + "\n\n")
        parts.extend([
            "FAILING CANDIDATE (complete file):\n```cuda\n",
            f"{code}\n",
            "```\n\n",
        ])

        if self.test_code.strip():
            parts.extend([
                "EXECUTION HARNESS (driver.cpp - the exact calling convention, "
                "input shapes and data types your kernel must satisfy):\n```cpp\n",
                self.test_code,
                "\n```\n\n",
            ])
        if self.gpu_info:
            parts.extend([
                "TARGET GPU INFO:\n```\n",
                self.gpu_info,
                "\n```\n\n",
            ])

        parts.extend([
            anti_cheat_section(technique),
            "\nREPAIR RULES:\n",
            "- Make the smallest change that fixes the reported error.\n",
            "- Keep the selected strategy's intent and the "
            "launch_gpu_implementation signature unchanged.\n",
            "- Do not modify the driver or the test harness.\n",
            "- For numerics failures, check indexing, bounds, accumulation order, "
            "dtype, and synchronization.\n",
            "- Return the COMPLETE corrected file in one ```cuda code block, no extra text.\n",
        ])
        return "".join(parts)

    # ------------------------------------------------------------------
    # Step-start measurement, routing, and selection
    # ------------------------------------------------------------------
    async def _choose_direction(self, code: str, e2e_ms: float):
        """Measure kernel time, route launcher vs kernel, then select.

        Returns (bottleneck, technique_name, technique_desc, route, evidence,
        ncu_log).
        """
        step_input = self.folder / "step_input.cu"
        step_input.write_text(code)

        profile_driver = self.ncu_driver_path or self.test_code_path
        binary_path = await compile_cu(
            profile_driver,
            step_input,
            self.gpu_sm,
            timeout=600,
            job_name=f"{step_input} (step-start)",
        )

        durations = {}
        probe_ok = True
        try:
            durations = await self.profiler.profile_kernel_durations(
                binary_path, step_input
            )
        except Exception as exc:
            probe_ok = False
            self.agent_logger.warning(f"NCU duration probe failed: {exc}")

        kernel_ms = sum(durations.values())
        non_kernel_ms = max(0.0, e2e_ms - kernel_ms)
        share = non_kernel_ms / e2e_ms if e2e_ms > 0 else 0.0

        top1 = None
        if not durations:
            # Duration collection failed to attribute time; keep the kernel
            # route instead of misrouting to launcher. The detail pass below
            # still runs without -k and re-selects the top-1 from its CSV.
            self.agent_logger.warning(
                "No kernel durations collected; defaulting to kernel route"
            )
            route = "kernel"
            ncu_log = ""
            candidates = self.database.candidates_for_route("kernel")
            try:
                ncu_log, _ = await self.profiler.profile_details(
                    binary_path, step_input, kernel_names=None
                )
            except Exception as exc:
                self.agent_logger.warning(
                    f"Fallback NCU details failed (diagnosing from code only): {exc}"
                )
        elif share > LAUNCHER_ROUTE_SHARE:
            route = "launcher"
            ncu_log = ""
            candidates = self.database.candidates_for_route("launcher")
        else:
            route = "kernel"
            top1 = max(durations, key=durations.get)
            candidates = self.database.candidates_for_route("kernel")
            try:
                ncu_log, _ = await self.profiler.profile_details(
                    binary_path,
                    step_input,
                    kernel_names=[top1] if probe_ok else None,
                    durations=durations,
                )
            except Exception as exc:
                self.agent_logger.warning(
                    f"Detailed NCU for {top1} failed (diagnosing from code only): {exc}"
                )
                ncu_log = ""

        evidence = (
            f"- Route: {route}\n"
            f"- e2e: {e2e_ms:.6f} ms\n"
            f"- kernel (NCU): {kernel_ms:.6f} ms\n"
            f"- non-kernel: {non_kernel_ms:.6f} ms "
            f"({share * 100:.1f}% of e2e)\n"
        )
        if top1 is not None:
            evidence += f"- top-1 kernel: {top1} ({durations[top1]:.6f} ms)\n"
        else:
            evidence += "- note: kernel duration collection failed; diagnose from code.\n"

        self.agent_logger.info(
            f"Step direction: {route}; e2e={e2e_ms:.6f} ms, "
            f"kernel={kernel_ms:.6f} ms, non-kernel share={share * 100:.1f}%"
        )

        bottleneck, technique_name, technique_desc = await self.database.select_optimization(
            ncu_log,
            code,
            self.test_code,
            gpu_info=self.gpu_info,
            bottleneck_candidates=candidates,
            diagnosis_hint=evidence,
            route=route,
            include_combinations=(route == "kernel"),
        )
        return bottleneck, technique_name, technique_desc, route, evidence, ncu_log

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    async def run(self) -> Path:
        """Run the iterative optimization loop and return the best result file.

        initialize() must have been called first: it guarantees a validated
        V0 with a driver-reported e2e baseline.
        """
        current_code: str = self.init_code
        current_e2e: Optional[float] = self.initial_e2e

        for iteration in range(self.num_iterations):
            self.step_count = iteration + 1
            self.agent_logger.info(
                f"=== Step {self.step_count}/{self.num_iterations} "
                f"(current e2e: {current_e2e} ms) ==="
            )

            assert current_e2e is not None

            # 1) Step-start duration measurement, launcher/kernel routing,
            #    then LLM bottleneck + strategy selection.
            try:
                (
                    bottleneck,
                    technique_name,
                    technique_desc,
                    route,
                    evidence,
                    ncu_log,
                ) = await self._choose_direction(current_code, current_e2e)
            except Exception as exc:
                import traceback

                self.agent_logger.error(
                    f"Step {self.step_count}: step-start measurement/selection "
                    f"failed: {exc}\n{traceback.format_exc()}"
                )
                self._log_step(
                    None,
                    None,
                    False,
                    None,
                    f"step {self.step_count}: "
                    f"{self._error_one_line(extract_error_report(exc))}",
                )
                continue

            if technique_name is None or technique_desc is None:
                self.agent_logger.info(
                    "All optimization techniques have been applied; stopping."
                )
                break

            self.agent_logger.info(
                f"Selected bottleneck: {bottleneck}, technique: {technique_name}"
            )

            # 2) Generate, lint, compile, and validate the optimized candidate.
            try:
                optimized_code, new_e2e, retry_idx = await self.apply_optimization(
                    current_code,
                    bottleneck,
                    technique_name,
                    technique_desc,
                    route=route,
                    evidence=evidence,
                    ncu_log=ncu_log,
                )
            except Exception as e:
                import traceback

                self.agent_logger.error(
                    f"Step {self.step_count} applying '{technique_name}' failed "
                    f"after {MAX_FIX_ATTEMPTS} retries: {e}\n"
                    f"{traceback.format_exc()}"
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    False,
                    None,
                    f"step {self.step_count}, retries exhausted ({MAX_FIX_ATTEMPTS}): "
                    f"{self._error_one_line(extract_error_report(e))}",
                )
                # All repair attempts failed: record the technique as failed.
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, result: failed"
                )
                continue

            # current_e2e is always set here: initialize() guarantees a
            # driver-reported V0 baseline.
            assert current_e2e is not None
            speedup = current_e2e / new_e2e  # >1 faster, <1 slower

            # Commit only when the geometric speedup clears 1.02:
            # previous_e2e / candidate_e2e > 1.02.
            if speedup > COMMIT_SPEEDUP_THRESHOLD:
                current_code = optimized_code
                current_e2e = new_e2e
                # Commit the improved version as V1/V2/...
                self.commit_version(
                    self.version_count,
                    optimized_code,
                    e2e_ms=new_e2e,
                    bottleneck=bottleneck,
                    technique=technique_name,
                    message=f"passed, speedup {speedup:.2f}x",
                )
                self.version_count += 1
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, "
                    f"result: speedup {speedup:.2f}x (committed)"
                )
                self.agent_logger.info(
                    f"Step {self.step_count}: new best {new_e2e:.6f} ms e2e "
                    f"({speedup:.2f}x vs previous) via {technique_name}"
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    True,
                    new_e2e,
                    f"step {self.step_count}, retry {retry_idx}/{MAX_FIX_ATTEMPTS}: "
                    f"passed, committed V{self.version_count - 1}, "
                    f"speedup {speedup:.2f}x",
                    retry=retry_idx,
                    retry_max=MAX_FIX_ATTEMPTS,
                )
            else:
                self._record_selection(
                    f"bottleneck: {bottleneck}, technique: {technique_name}, "
                    f"result: speedup {speedup:.2f}x (not committed)"
                )
                self.agent_logger.info(
                    f"Step {self.step_count}: candidate below commit threshold "
                    f"({new_e2e:.6f} vs {current_e2e:.6f} ms e2e, {speedup:.2f}x); "
                    f"keeping current code."
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    True,
                    new_e2e,
                    f"step {self.step_count}, retry {retry_idx}/{MAX_FIX_ATTEMPTS}: "
                    f"passed, no commit, speedup {speedup:.2f}x",
                    retry=retry_idx,
                    retry_max=MAX_FIX_ATTEMPTS,
                )

        # ------------------------------------------------------------------
        # Finalize: the best result is simply the last committed version
        # (initialize guarantees V0 exists).
        # ------------------------------------------------------------------
        best_file = self.folder / f"V{self.version_count - 1}" / "init.cu"
        self.agent_logger.info(
            f"Optimization finished. Best result: {best_file} "
            f"({self.initial_e2e:.6f} -> {current_e2e:.6f} ms e2e)"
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
        route: str = "",
        evidence: str = "",
        ncu_log: str = "",
    ) -> Tuple[str, float, int]:
        """Generate one optimized candidate and validate it.

        Repairs stay inside the same step. Returns
        (optimized_code, e2e_ms, successful_retry_index).
        """

        prompt = build_optimization_prompt(
            technique_name,
            technique_desc,
            code,
            driver_code=self.test_code,
            gpu_info=self.gpu_info,
            bottleneck=bottleneck,
            route=route,
            evidence=evidence,
            ncu_log=ncu_log,
        )

        self.agent_logger.info(f"Generating optimized code for {technique_name} (LLM)...")
        response = await llm_request_retry(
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
                technique=technique_name,
                bottleneck=bottleneck,
                route=route,
                evidence=evidence,
                attempt=1,
            )
        self.agent_logger.info(
            f"LLM generated code: {len(optimized_code)} chars"
        )

        # Lint / compile / run with automatic LLM repair on failure.
        attempt_idx = 0

        while attempt_idx < MAX_FIX_ATTEMPTS:
            # current.cu always holds this step's LLM-generated code (whether
            # or not it compiles/validates); it doubles as the compile input
            # and as the resume point.
            filepath = self.folder / "current.cu"
            filepath.write_text(optimized_code)

            retry_no = attempt_idx + 1
            self.agent_logger.info(
                f"Step {self.step_count}, retry {retry_no}/{MAX_FIX_ATTEMPTS}: "
                "lint + compile + validate..."
            )
            try:
                await lint_cu(
                    self.test_code_path,
                    filepath,
                    self.gpu_sm,
                    timeout=120,
                    job_name=f"{filepath} (lint)",
                )
                await self.evaluator.compile_and_validate(filepath)
                self.agent_logger.info(
                    f"Step {self.step_count}, retry {retry_no}/{MAX_FIX_ATTEMPTS}: "
                    "passed"
                )
                return (
                    optimized_code,
                    self.evaluator.last_e2e_geomean,
                    retry_no,
                )
            except Exception as e:
                error_msg = extract_error_report(e)
                self.agent_logger.warning(
                    f"Step {self.step_count}, retry {retry_no}/"
                    f"{MAX_FIX_ATTEMPTS} failed: {error_msg}"
                )
                self._log_step(
                    bottleneck,
                    technique_name,
                    False,
                    None,
                    f"step {self.step_count}, retry {retry_no}/"
                    f"{MAX_FIX_ATTEMPTS}: {self._error_one_line(error_msg)}",
                    retry=retry_no,
                    retry_max=MAX_FIX_ATTEMPTS,
                )

                attempt_idx += 1
                if attempt_idx >= MAX_FIX_ATTEMPTS:
                    raise

                optimized_code = await self._generate_repair(
                    optimized_code,
                    error_msg,
                    error=e,
                    strategy=f"{technique_name}: {technique_desc}",
                    technique=technique_name,
                    bottleneck=bottleneck,
                    route=route,
                    evidence=evidence,
                    attempt=retry_no,
                )

        # Unreachable: the loop either returns or raises.
        raise RuntimeError(f"Failed to apply optimization {technique_name}")
