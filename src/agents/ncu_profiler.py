"""NCU collection: kernel durations and detailed bottleneck diagnostics."""
from pathlib import Path
import re
from typing import Optional, Tuple

import pandas as pd

from .utils import (
    UTILIZATION_METRICS,
    find_kernel_names,
    format_ncu_details_as_csv,
    run_gpu_executable,
)

# Standard NCU warp stall reasons (cycles per issue active, ratio).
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

# Extra diagnostics: bank conflicts, coalescing, and divergence.
DIAGNOSTIC_METRICS = [
    ("l1tex__data_bank_conflicts_pipe_lsu.sum", "bank conflicts (total)"),
    (
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
        "shared memory bank conflicts",
    ),
    ("l1tex__t_sector_hit_rate.pct", "L1 sector hit rate"),
    ("l1tex__average_t_sectors_per_request.ratio", "sectors per request"),
    ("smsp__sass_branch_targets_threads_divergent.sum", "divergent branch targets"),
]


class KernelProfiler:
    """Collect NCU durations and detailed metrics for a compiled binary."""

    def __init__(self, logger):
        self.logger = logger

    @staticmethod
    def _kernel_filter(kernel_names: list) -> str:
        """-k argument for NCU: exact match for one kernel, regex for many."""
        if len(kernel_names) == 1:
            return f"-k {kernel_names[0]}"
        return f'-k "regex:{"|".join(re.escape(n) for n in kernel_names)}"'

    async def profile_kernel_durations(
        self, binary_path: Path, filepath: Path
    ) -> dict:
        """Lightweight NCU collection: per-kernel median duration in ms."""
        kernel_names = find_kernel_names(filepath)
        self.logger.info(f"Collecting durations for {kernel_names}")

        command = (
            f"ncu {self._kernel_filter(kernel_names)} --csv "
            f"--metrics gpu__time_duration.sum"
        )
        stdout, stderr = await run_gpu_executable(
            binary_path,
            3600,
            job_name=f"{filepath} (durations)",
            prefix_command=f"NVIDIA_TF32_OVERRIDE=0 {command} ",
        )

        if "No Kernels were profiled" in stdout:
            raise RuntimeError(
                f"NCU profiled no kernels for {filepath}\n{stderr[-2000:]}"
            )

        try:
            df = format_ncu_details_as_csv(stdout)
        except ValueError as e:
            raise RuntimeError(f"Failed to parse NCU duration CSV: {e}") from e

        if "Metric Name" not in df.columns or "Metric Value" not in df.columns:
            raise RuntimeError("NCU duration CSV lacks Metric Name/Metric Value")

        df = df[df["Metric Name"] == "gpu__time_duration.sum"].copy()
        if df.empty:
            raise RuntimeError("NCU returned no gpu__time_duration.sum rows")

        df["_kernel"] = (
            df["Kernel Name"].astype(str).str.split("(").str[0].str.strip()
        )
        df["_value"] = pd.to_numeric(
            df["Metric Value"].astype(str).str.replace(",", ""), errors="coerce"
        )
        df = df.dropna(subset=["_value"])
        if df.empty:
            raise RuntimeError("NCU duration values are not numeric")

        durations: dict = {}
        for name, group in df.groupby("_kernel"):
            unit = (
                str(group["Metric Unit"].iloc[0]).lower()
                if "Metric Unit" in group.columns
                else ""
            )
            if "nsec" in unit or unit == "ns":
                scale = 1e-6
            elif "usec" in unit or unit == "us":
                scale = 1e-3
            else:
                scale = 1.0
            durations[str(name)] = float(group["_value"].median()) * scale

        self.logger.info(f"Kernel durations (ms): {durations}")
        return durations

    async def profile_details(
        self, binary_path: Path, filepath: Path, kernel_names: Optional[list] = None
    ) -> Tuple[str, list]:
        """Full NCU details profiling; returns (summary, kernel_names)."""
        if kernel_names is None:
            kernel_names = find_kernel_names(filepath)
        self.logger.info(f"Profiling {len(kernel_names)} kernel(s): {kernel_names}")

        details_command = (
            f"ncu {self._kernel_filter(kernel_names)} --page details "
            f"--section=SchedulerStats --section=Occupancy "
            f"--section=SpeedOfLight --section=LaunchStats "
            f"--section=WarpStateStats --section=InstructionStats --csv --metrics "
            + ",".join(
                UTILIZATION_METRICS
                + STALL_METRICS
                + [m[0] for m in DIAGNOSTIC_METRICS]
            )
        )

        details_stdout, details_stderr = await run_gpu_executable(
            binary_path,
            3600,
            job_name=f"{filepath} (details)",
            prefix_command=f"NVIDIA_TF32_OVERRIDE=0 {details_command} ",
        )

        if "No Kernels were profiled" in details_stdout:
            self.logger.warning(f"No kernels were profiled for {filepath}")
            return "", kernel_names

        try:
            all_details_df = format_ncu_details_as_csv(details_stdout)
        except ValueError as e:
            raise RuntimeError(f"Failed to parse NCU details CSV: {e}") from e

        details_dfs = []
        if "Kernel Name" in all_details_df.columns:
            all_profiled_kernels = (
                all_details_df["Kernel Name"]
                .str.split("(")
                .str[0]
                .str.strip()
                .unique()
                .tolist()
            )
            self.logger.info(
                f"Found {len(all_profiled_kernels)} kernels in NCU CSV: "
                f"{all_profiled_kernels}"
            )

            for kernel_name in kernel_names:
                kernel_base_name = kernel_name.split("(")[0].strip()
                base_series = (
                    all_details_df["Kernel Name"]
                    .astype(str)
                    .str.split("(")
                    .str[0]
                    .str.strip()
                )

                kernel_mask = base_series == kernel_base_name
                if not kernel_mask.any():
                    pattern = re.escape(kernel_base_name)
                    kernel_mask = base_series.str.contains(
                        pattern, case=False, regex=True
                    )

                kernel_details_df = all_details_df[kernel_mask].copy()
                if len(kernel_details_df) > 0:
                    details_dfs.append(kernel_details_df)
                else:
                    self.logger.warning(
                        f"Expected kernel '{kernel_name}' not found in NCU details; "
                        f"profiled kernels: {all_profiled_kernels}"
                    )
                    details_dfs.append(pd.DataFrame())
        else:
            self.logger.warning("No 'Kernel Name' column in NCU CSV")
            details_dfs.append(all_details_df)

        kernels_with_details = sum(1 for df in details_dfs if not df.empty)
        self.logger.info(
            f"NCU profiling summary: {kernels_with_details}/{len(details_dfs)} "
            "kernels have detailed metrics"
        )

        combined_ncu_logs = self._build_ncu_summary(details_dfs, kernel_names)

        if kernels_with_details == 0:
            raise RuntimeError(
                f"NCU profiling returned no details for {filepath}. "
                "Check NCU permissions (NVreg_RestrictProfilingToAdminUsers) and "
                "that no other profiler instance is running."
            )

        return combined_ncu_logs, kernel_names

    def _build_ncu_summary(self, details_dfs: list, kernel_names: list) -> str:
        """Render the parsed NCU CSV details into a compact text summary."""

        def metric_line(row) -> str:
            unit = row["Metric Unit"] if pd.notna(row["Metric Unit"]) else ""
            return f"  {row['Metric Name']}: {row['Metric Value']} {unit}".rstrip()

        sections = []
        for df, kernel_name in zip(details_dfs, kernel_names):
            if df.empty:
                continue
            lines = [f"Kernel: {kernel_name}"]

            sol = df[df["Section Name"] == "GPU Speed Of Light Throughput"]
            if not sol.empty:
                lines.append("Section: GPU Speed Of Light Throughput")
                for _, row in sol.iterrows():
                    lines.append(metric_line(row))

            sched = df[df["Section Name"] == "Scheduler Statistics"]
            if not sched.empty:
                lines.append("Section: Scheduler Statistics")
                for _, row in sched.iterrows():
                    lines.append(metric_line(row))

            warp = df[df["Section Name"] == "Warp State Statistics"]
            if not warp.empty:
                lines.append("Section: Warp State Statistics")
                for _, row in warp.iterrows():
                    lines.append(metric_line(row))

            stall_mask = df["Metric Name"].str.startswith(
                "smsp__average_warps_issue_stalled_", na=False
            )
            stall_df = df[stall_mask].copy()
            if not stall_df.empty:
                stall_df["_value"] = pd.to_numeric(
                    stall_df["Metric Value"], errors="coerce"
                )
                stall_df = stall_df[stall_df["_value"] > 0].sort_values(
                    "_value", ascending=False
                )
                if not stall_df.empty:
                    lines.append("Warp Stall Reasons (cycles per issue):")
                    for _, row in stall_df.iterrows():
                        reason = (
                            row["Metric Name"]
                            .replace("smsp__average_warps_issue_stalled_", "")
                            .replace("_per_issue_active.ratio", "")
                        )
                        lines.append(f"  {reason}: {row['_value']:g}")

            diag_map = dict(DIAGNOSTIC_METRICS)
            diag_df = df[df["Metric Name"].isin(diag_map.keys())]
            if not diag_df.empty:
                lines.append("Memory & Divergence Diagnostics:")
                for _, row in diag_df.iterrows():
                    lines.append(
                        f"  {diag_map[row['Metric Name']]}: {row['Metric Value']}"
                    )

            advice = df[df["Rule Name"].notna() & df["Rule Description"].notna()]
            if not advice.empty:
                lines.append("NCU ADVICE:")
                for _, row in advice.iterrows():
                    lines.append(
                        f"  - [{row['Rule Name']}] {row['Rule Description']}"
                    )

            sections.append("\n".join(lines))

        return "\n\n".join(sections)
