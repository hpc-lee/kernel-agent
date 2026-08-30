"""
Kernel compilation and NCU profiling utilities for the optimization loop.

Compile + execute validation and all NCU data collection live here, separated
from the agent's optimization logic. All profiling functions reuse the binary
produced by compile_and_validate (no recompilation).
"""
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
from typing import Tuple

from .utils import (
    FeedbackError,
    compile_cu,
    run_gpu_executable,
    format_ncu_details_as_csv,
    UTILIZATION_METRICS,
    find_kernel_names_ncu,
    get_elapsed_cycles_ncu_log,
)

# Standard NCU warp stall reasons (cycles per issue active, ratio). These are
# NOT part of the default sections' CSV output - they must be requested via
# --metrics. They give the bottleneck-diagnosis LLM the stall distribution.
STALL_METRICS = [
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_misc_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_fixed_latency_per_issue_active.ratio",
]


# Extra diagnostics for the bottleneck-classification LLM: bank conflicts,
# coalescing efficiency, and divergence. Not part of the default sections -
# requested via --metrics, shown in the summary under friendly names.
DIAGNOSTIC_METRICS = [
    ("l1tex__data_bank_conflicts_pipe_lsu.sum", "bank conflicts (total)"),
    ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum", "shared memory bank conflicts"),
    ("l1tex__t_sector_hit_rate.pct", "L1 sector hit rate"),
    ("l1tex__average_t_sectors_per_request.ratio", "sectors per request"),
    ("smsp__sass_branch_targets_threads_divergent.sum", "divergent branch targets"),
]


class KernelProfiler:
    """Compile + execute + NCU-profile a CUDA kernel for the agent."""

    def __init__(self, test_code_path: Path, gpu, logger):
        # driver.cpp path (compile input) and target GPU for architecture flags
        self.test_code_path = test_code_path
        self.gpu = gpu
        self.logger = logger

    @staticmethod
    def _kernel_filter(kernel_names: list) -> str:
        """-k argument for NCU: exact match for one kernel, regex for many.

        NCU takes a single -k flag; multiple kernels are matched with
        'regex:k1|k2' so unrelated kernels are never profiled. The regex is
        double-quoted: the prefix command goes through a shell, and an
        unquoted '|' would be parsed as a pipe.
        """
        if len(kernel_names) == 1:
            return f"-k {kernel_names[0]}"
        return f'-k "regex:{"|".join(re.escape(n) for n in kernel_names)}"'

    @staticmethod
    def _sum_elapsed_cycles(df) -> int:
        """Sum the 'Elapsed Cycles' metric values of a details dataframe."""
        return int(
            df.loc[df["Metric Name"] == "Elapsed Cycles", "Metric Value"]
            .astype(str)
            .str.replace(",", "")
            .astype(int)
            .sum()
        )

    async def compile_and_validate(self, filepath: Path) -> Path:
        """Compile the CUDA file once and execute the binary exactly once.

        Returns the compiled binary path. Raises FeedbackError on compile
        failure or numerics-verification failure. Error messages are kept in
        memory only and truncated to their tail (the actual error is usually
        at the end of compiler/runner output) before being fed to the repair
        prompt.
        """
        # 1) Compile (single build; the binary is reused by the profiling
        #    functions afterwards).
        try:
            binary_path = await compile_cu(
                self.test_code_path,
                filepath,
                self.gpu,
                timeout=120,
                job_name=str(filepath),
                persistent_artifacts=True,
            )
        except Exception as e:
            raise FeedbackError(str(e)) from e

        # 2) Execute exactly once to validate correctness.
        stdout, stderr = await run_gpu_executable(
            Path(binary_path),
            self.gpu,
            3600,
            job_name=f"{filepath} (validate)",
        )
        # The driver contract: a line consisting exactly of "passed" signals
        # correct numerics (anything else, including "failed", does not).
        if not any(line.strip() == "passed" for line in stdout.splitlines()):
            raise FeedbackError(
                "The numerics verification failed. Please check your "
                "implementation carefully and try again.\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
        return Path(binary_path)

    async def profile_details(
        self, binary_path: Path, filepath: Path
    ) -> Tuple[str, int, list]:
        """Full NCU details profiling on an existing binary.

        Returns (ncu_summary, cycles, kernel_names).
        """
        kernel_names = await find_kernel_names_ncu(binary_path, filepath, 3600)
        self.logger.info(f"Profiling {len(kernel_names)} kernel(s): {kernel_names}")

        details_command = (
            f"ncu {self._kernel_filter(kernel_names)} --page details --section=SchedulerStats --section=Occupancy "
            f"--section=SpeedOfLight --section=LaunchStats --section=WarpStateStats "
            f"--section=InstructionStats --csv --metrics "
            + ",".join(
                UTILIZATION_METRICS
                + STALL_METRICS
                + [m[0] for m in DIAGNOSTIC_METRICS]
            )
        )

        details_stdout, details_stderr = await run_gpu_executable(
            binary_path,
            self.gpu,
            3600,
            job_name=f"{filepath} (details)",
            prefix_command=f"NVIDIA_TF32_OVERRIDE=0 {details_command} ",
        )

        if "No Kernels were profiled" in details_stdout:
            self.logger.warning(f"No kernels were profiled for {filepath}")
            return "", 0, kernel_names

        try:
            all_details_df = format_ncu_details_as_csv(details_stdout)
        except ValueError as e:
            raise ValueError(f"Failed to extract CSV from NCU logs: {e}")

        details_dfs = []
        cycles = 0

        if "Kernel Name" in all_details_df.columns:
            all_profiled_kernels = (
                all_details_df["Kernel Name"].str.split("(").str[0].str.strip().unique().tolist()
            )
            self.logger.info(
                f"Found {len(all_profiled_kernels)} kernels in NCU CSV output: {all_profiled_kernels}"
            )

            for kernel_name in kernel_names:
                kernel_base_name = kernel_name.split("(")[0].strip()
                name_series = all_details_df["Kernel Name"].astype(str)
                base_series = name_series.str.split("(").str[0].str.strip()

                kernel_mask = base_series == kernel_base_name
                if not kernel_mask.any():
                    # Fuzzy contains match for templated kernel names.
                    pattern = re.escape(kernel_base_name)
                    kernel_mask = base_series.str.contains(pattern, case=False, regex=True)

                kernel_details_df = all_details_df[kernel_mask].copy()

                if len(kernel_details_df) > 0:
                    details_dfs.append(kernel_details_df)
                    cycles += self._sum_elapsed_cycles(kernel_details_df)
                else:
                    self.logger.warning(
                        f"Expected kernel '{kernel_name}' was not found in NCU details - "
                        f"may not have been executed. Profiled kernels: {all_profiled_kernels}"
                    )
                    details_dfs.append(pd.DataFrame())
        else:
            self.logger.warning("No 'Kernel Name' column in NCU CSV - assuming single kernel")
            details_dfs.append(all_details_df)
            cycles += self._sum_elapsed_cycles(all_details_df)

        kernels_with_details = sum(1 for df in details_dfs if not df.empty)
        self.logger.info(
            f"NCU profiling summary: {kernels_with_details}/{len(details_dfs)} kernels "
            f"have detailed metrics"
        )

        combined_ncu_logs = self._build_ncu_summary(details_dfs, kernel_names)

        if cycles <= 0:
            # NCU failed to profile any kernel (environment issue, not a code
            # issue); surface it clearly instead of poisoning all downstream
            # cycle comparisons with a bogus 0.
            raise RuntimeError(
                f"NCU profiling returned no valid cycles for {filepath}. "
                f"Check NCU permissions (NVreg_RestrictProfilingToAdminUsers) and "
                f"that no other profiler instance is running."
            )

        return combined_ncu_logs, cycles, kernel_names

    async def profile_cycles(
        self, binary_path: Path, filepath: Path, kernel_names: list
    ) -> int:
        """One cycles-only NCU run reusing the compiled binary."""
        ncu_stdout, ncu_stderr = await run_gpu_executable(
            binary_path,
            self.gpu,
            3600,
            job_name=f"{filepath} (cycles)",
            prefix_command=f"NVIDIA_TF32_OVERRIDE=0 ncu {self._kernel_filter(kernel_names)}",
        )

        if "No Kernels were profiled" in ncu_stdout:
            raise RuntimeError("NCU did not profile any kernels in cycles-only run")
        return get_elapsed_cycles_ncu_log(ncu_stdout)

    async def profile_average_cycles(
        self,
        binary_path: Path,
        filepath: Path,
        kernel_names: list,
        first_cycles: int,
        total_runs: int,
    ) -> Tuple[int, list]:
        """Average cycles over ``total_runs`` NCU samples: the cycles of the
        already-done full details run plus ``total_runs - 1`` extra
        cycles-only runs on the same binary.

        Returns (average, samples) so the caller can log every sample.
        """
        samples = [first_cycles]
        for _ in range(total_runs - 1):
            samples.append(
                await self.profile_cycles(binary_path, filepath, kernel_names)
            )
        return round(sum(samples) / total_runs), samples

    def _build_ncu_summary(self, details_dfs: list, kernel_names: list) -> str:
        """Build a compact text summary from the parsed NCU CSV details.

        The NCU --csv output has no 'Section: ...' table headers, so the old
        regex extraction never matched. This renders the same content directly
        from the DataFrame: Speed Of Light metrics, scheduler statistics,
        warp state + stall reasons, and NCU's own advice rules.
        """
        def metric_line(row) -> str:
            """'  Metric Name: value unit' (unit omitted when empty)."""
            unit = row["Metric Unit"] if pd.notna(row["Metric Unit"]) else ""
            return f"  {row['Metric Name']}: {row['Metric Value']} {unit}".rstrip()

        sections = []
        for df, kernel_name in zip(details_dfs, kernel_names):
            if df.empty:
                continue
            lines = [f"Kernel: {kernel_name}"]

            # 1) Speed Of Light: all metric rows (Elapsed Cycles, Memory %,
            #    Compute (SM) %, DRAM/L1/L2 throughput, ...).
            sol = df[df["Section Name"] == "GPU Speed Of Light Throughput"]
            if not sol.empty:
                lines.append("Section: GPU Speed Of Light Throughput")
                for _, row in sol.iterrows():
                    lines.append(metric_line(row))

            # 2) Scheduler Statistics: issue efficiency / eligible warps.
            sched = df[df["Section Name"] == "Scheduler Statistics"]
            if not sched.empty:
                lines.append("Section: Scheduler Statistics")
                for _, row in sched.iterrows():
                    lines.append(metric_line(row))

            # 3) Warp State Statistics: cycles per issued/executed instruction.
            warp = df[df["Section Name"] == "Warp State Statistics"]
            if not warp.empty:
                lines.append("Section: Warp State Statistics")
                for _, row in warp.iterrows():
                    lines.append(metric_line(row))

            # 4) Stall reasons: per-reason stall cycles per issue, non-zero,
            #    sorted descending (dominant stall first).
            stall_mask = df["Metric Name"].str.startswith(
                "smsp__average_warps_issue_stalled_", na=False
            )
            stall_df = df[stall_mask].copy()
            if not stall_df.empty:
                stall_df["_value"] = pd.to_numeric(stall_df["Metric Value"], errors="coerce")
                stall_df = stall_df[stall_df["_value"] > 0].sort_values("_value", ascending=False)
                if not stall_df.empty:
                    lines.append("Warp Stall Reasons (cycles per issue):")
                    for _, row in stall_df.iterrows():
                        reason = (
                            row["Metric Name"]
                            .replace("smsp__average_warps_issue_stalled_", "")
                            .replace("_per_issue_active.ratio", "")
                        )
                        lines.append(f"  {reason}: {row['_value']:g}")

            # 5) Memory & divergence diagnostics (bank conflicts, coalescing,
            #    branch divergence) for bottleneck classification.
            diag_map = dict(DIAGNOSTIC_METRICS)
            diag_df = df[df["Metric Name"].isin(diag_map.keys())]
            if not diag_df.empty:
                lines.append("Memory & Divergence Diagnostics:")
                for _, row in diag_df.iterrows():
                    lines.append(f"  {diag_map[row['Metric Name']]}: {row['Metric Value']}")

            # 6) NCU's own advice rules (SOLBottleneck / CPIStall / ...).
            advice = df[df["Rule Name"].notna() & df["Rule Description"].notna()]
            if not advice.empty:
                lines.append("NCU ADVICE:")
                for _, row in advice.iterrows():
                    lines.append(f"  - [{row['Rule Name']}] {row['Rule Description']}")

            sections.append("\n".join(lines))

        return "\n\n".join(sections)
