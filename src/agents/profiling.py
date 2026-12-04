"""NCU collection: a one-metric probe pass, then a 30-metric detail pass.

Both passes run against the dedicated ``ncu_driver.cpp`` (one launch per
kernel, no validation loop), so NCU replay does not time out. The probe
covers every kernel and selects the top-1 by duration; the detail pass
profiles only that kernel. If the probe fails, the detail pass runs without
``-k`` and re-selects the top-1 from its own CSV.

A ``==ERROR== LaunchFailed`` in the detail pass (typical for cluster kernels
under kernel replay) retries the same command with
``--replay-mode application``. Duration is reported from
``gpu__time_duration.sum`` as-is - NCU's locked clock is the true clock, so no
nominal-frequency conversion is applied.
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
import shlex
from typing import Optional, Protocol, Tuple, runtime_checkable

import pandas as pd

from .adapters import run_gpu_executable
from .errors import ExecutionError
from .protocol import find_kernel_names

__all__ = [
    "NcuRunner",
    "KernelProfiler",
    "format_ncu_details_as_csv",
    "PROFILE_METRIC_GROUPS",
    "PROFILE_METRICS",
    "UTILIZATION_METRICS",
]

# The 30 detail metrics from ncu_profiling.md, grouped for prompt rendering.
PROFILE_METRIC_GROUPS = [
    (
        "Duration & Throughput (SOL)",
        [
            ("gpu__cycles_elapsed.max", "Elapsed Cycles"),
            ("gpu__time_duration.sum", "Duration (ns)"),
            (
                "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                "Compute (SM) throughput",
            ),
            (
                "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
                "Memory throughput (SOL)",
            ),
            (
                "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                "DRAM throughput",
            ),
        ],
    ),
    (
        "Launch Geometry & Occupancy",
        [
            ("launch__grid_size", "Grid size (blocks)"),
            ("launch__block_size", "Block size (threads)"),
            ("launch__waves_per_multiprocessor", "Waves per SM"),
            (
                "sm__warps_active.avg.pct_of_peak_sustained_active",
                "Achieved Occupancy",
            ),
            ("launch__occupancy_limit_registers", "Occupancy limit: registers"),
            ("launch__occupancy_limit_shared_mem", "Occupancy limit: shared memory"),
            ("launch__occupancy_limit_blocks", "Occupancy limit: blocks"),
            ("launch__registers_per_thread", "Registers per thread"),
            (
                "launch__shared_mem_per_block_allocated",
                "Shared memory per block",
            ),
        ],
    ),
    (
        "Pipe Utilization",
        [
            (
                "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
                "Tensor core utilization",
            ),
            (
                "smsp__inst_executed_pipe_fp16.avg.pct_of_peak_sustained_active",
                "FP16 pipe utilization",
            ),
            (
                "smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
                "FMA (FP32) pipe utilization",
            ),
            (
                "smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active",
                "ALU (integer) pipe utilization",
            ),
            (
                "smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
                "XU (special function) pipe utilization",
            ),
        ],
    ),
    (
        "Memory Hierarchy",
        [
            ("l1tex__t_sector_hit_rate.pct", "L1 hit rate"),
            ("lts__t_sector_hit_rate.pct", "L2 hit rate"),
            (
                "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
                "Global load coalescing (sectors/request)",
            ),
            (
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
                "Shared memory bank conflicts",
            ),
            (
                "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                "Local memory load sectors (register spills)",
            ),
            (
                "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
                "Local memory store sectors (register spills)",
            ),
        ],
    ),
    (
        "Warp Stalls (% of cycles per warp active)",
        [
            (
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
                "Stall: long scoreboard (memory latency)",
            ),
            (
                "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
                "Stall: short scoreboard (shared memory)",
            ),
            (
                "smsp__warp_issue_stalled_wait_per_warp_active.pct",
                "Stall: wait (fixed-latency dependency)",
            ),
            (
                "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
                "Stall: barrier",
            ),
        ],
    ),
    (
        "Divergence",
        [
            (
                "smsp__sass_average_branch_targets_threads_uniform.pct",
                "Uniform branch targets",
            ),
        ],
    ),
]

PROFILE_METRICS = [metric for _, items in PROFILE_METRIC_GROUPS for metric, _ in items]

UTILIZATION_METRICS = [
    "smsp__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active",
    "smsp__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_fp16.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_thread_inst_executed_op_integer_pred_on.avg.pct_of_peak_sustained_active",
]


def parse_csv_from_log(
    log: str, marker_string: str, header_replacement: str = ""
) -> pd.DataFrame:
    """Extract the first NCU CSV table from a profiling log."""
    csv_start_index = log.find(marker_string)
    if csv_start_index == -1:
        raise ValueError(f"Marker string not found in ncu output: {log}")

    if header_replacement:
        log = log.replace(marker_string, header_replacement)

    csv = log[csv_start_index:]

    # Subsequent CSVs report on library internals (e.g. __ldg); keep the first.
    if '"File Path"' in csv:
        csv = csv[: csv.find('"File Path"')]

    lines = csv.splitlines()
    df = pd.read_csv(StringIO(lines[0]))
    num_columns = len(df.columns)
    for i, line in enumerate(lines, 1):
        line_df = pd.read_csv(StringIO(line))
        num_entries = len(line_df.columns)
        if num_entries > num_columns:
            raise ValueError(
                f"Number of entries in line {i} ({num_entries}) is larger than "
                f"the number of columns ({num_columns}). Full Log:\n{csv}"
            )
    return pd.read_csv(StringIO(csv))


def format_ncu_details_as_csv(ncu_output: str) -> pd.DataFrame:
    """Strip the NCU CSV preamble and return the parsed table."""
    marker_string = '"ID","Process ID","Process Name","Host Name"'
    return parse_csv_from_log(ncu_output, marker_string)


@runtime_checkable
class NcuRunner(Protocol):
    async def probe(self, binary_path: Path, source: Path) -> dict: ...

    async def detail(
        self,
        binary_path: Path,
        source: Path,
        kernel_names: list | None = None,
        durations: dict | None = None,
    ) -> Tuple[str, list]: ...


_DURATION_METRIC = "gpu__time_duration.sum"

_NOT_COLLECTED = (
    "NOT COLLECTED: absolute DRAM/L2 byte counts, per-instruction counts, "
    "source-level counters, the other warp-stall reasons, and roofline points. "
    "Byte counts must come from the driver's BENCH_LINE, not NCU."
)


class KernelProfiler:
    """Collect NCU durations and detailed metrics for a compiled binary."""

    def __init__(self, logger):
        self.logger = logger

    @staticmethod
    def _kernel_filter(kernel_names: list) -> str:
        """-k argument for NCU, shell-quoted (names may contain ``<unnamed>::``)."""
        if len(kernel_names) == 1:
            return f"-k {shlex.quote(kernel_names[0])}"
        pattern = "regex:" + "|".join(re.escape(n) for n in kernel_names)
        return f"-k {shlex.quote(pattern)}"

    @staticmethod
    def _base_kernel_names(df: pd.DataFrame) -> pd.Series:
        return df["Kernel Name"].astype(str).str.split("(").str[0].str.strip()

    @staticmethod
    def _duration_ms(group: pd.DataFrame) -> float:
        """Median gpu__time_duration.sum of one kernel group, in ms."""
        rows = group[group["Metric Name"] == _DURATION_METRIC]
        if rows.empty:
            return 0.0
        unit = (
            str(rows["Metric Unit"].iloc[0]).lower()
            if "Metric Unit" in rows.columns
            else ""
        )
        value = pd.to_numeric(
            rows["Metric Value"].astype(str).str.replace(",", ""), errors="coerce"
        ).median()
        if pd.isna(value):
            return 0.0
        if "nsec" in unit or unit == "ns":
            return float(value) * 1e-6
        if "usec" in unit or unit == "us":
            return float(value) * 1e-3
        return float(value)

    def _select_top_kernel(self, df: pd.DataFrame) -> Tuple[str, dict]:
        """Return (top kernel base name, {kernel: ms}) from a detail CSV."""
        df = df.copy()
        df["_kernel"] = self._base_kernel_names(df)
        durations = {
            str(name): self._duration_ms(group)
            for name, group in df.groupby("_kernel")
        }
        if not durations:
            return "", {}
        top = max(durations, key=durations.get)
        return top, durations

    async def profile_kernel_durations(
        self, binary_path: Path, filepath: Path
    ) -> dict:
        """Probe pass: per-kernel median duration (ms), all kernels, 1 metric."""
        kernel_names = find_kernel_names(filepath)
        self.logger.info(f"Collecting durations for {kernel_names}")

        command = (
            f"ncu {self._kernel_filter(kernel_names)} --clock-control none "
            f"--cache-control none --csv --metrics {_DURATION_METRIC}"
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
        df = df[df["Metric Name"] == _DURATION_METRIC].copy()
        if df.empty:
            raise RuntimeError(f"NCU returned no {_DURATION_METRIC} rows")

        df["_kernel"] = self._base_kernel_names(df)
        durations = {
            str(name): self._duration_ms(group)
            for name, group in df.groupby("_kernel")
        }
        self.logger.info(f"Kernel durations (ms): {durations}")
        return durations

    async def _run_detail_command(
        self, binary_path: Path, filepath: Path, kernel_names: Optional[list]
    ) -> Tuple[str, str]:
        """Run the detail command, retrying with application replay on LaunchFailed."""
        filter_arg = f"{self._kernel_filter(kernel_names)} " if kernel_names else ""
        base = (
            f"ncu {filter_arg}--page details --section=SpeedOfLight --csv "
            f"--metrics " + ",".join(PROFILE_METRICS)
        )
        for replay_mode in ("", " --replay-mode application"):
            command = base + replay_mode
            try:
                stdout, stderr = await run_gpu_executable(
                    binary_path,
                    3600,
                    job_name=f"{filepath} (details{replay_mode})",
                    prefix_command=f"NVIDIA_TF32_OVERRIDE=0 {command} ",
                )
            except ExecutionError as e:
                text = str(e)
                if "LaunchFailed" in text and not replay_mode:
                    self.logger.warning(
                        "NCU kernel replay LaunchFailed; retrying with "
                        "application replay"
                    )
                    continue
                raise
            if "LaunchFailed" in stdout and not replay_mode:
                self.logger.warning(
                    "NCU kernel replay LaunchFailed; retrying with application replay"
                )
                continue
            return stdout, stderr
        raise RuntimeError(f"NCU detail pass failed for {filepath}")

    async def profile_details(
        self,
        binary_path: Path,
        filepath: Path,
        kernel_names: Optional[list] = None,
        durations: Optional[dict] = None,
    ) -> Tuple[str, list]:
        """Detail pass: 30 metrics for the heaviest kernel.

        *kernel_names* is the probe's top-1; when None the command runs
        without ``-k`` (probe fallback) and the top-1 is re-selected from the
        detail CSV itself.
        """
        if kernel_names is not None:
            kernel_names = list(kernel_names)
            self.logger.info(f"Profiling {kernel_names} in detail")
        else:
            self.logger.info("Probe unavailable; profiling all kernels in detail")

        details_stdout, _ = await self._run_detail_command(
            binary_path, filepath, kernel_names
        )
        if "No Kernels were profiled" in details_stdout:
            self.logger.warning(f"No kernels were profiled for {filepath}")
            return "", kernel_names or []

        try:
            all_df = format_ncu_details_as_csv(details_stdout)
        except ValueError as e:
            raise RuntimeError(f"Failed to parse NCU details CSV: {e}") from e

        if "Kernel Name" not in all_df.columns:
            raise RuntimeError("NCU details CSV lacks a 'Kernel Name' column")

        all_df = all_df.copy()
        all_df["_kernel"] = self._base_kernel_names(all_df)
        csv_durations = {
            str(name): self._duration_ms(group)
            for name, group in all_df.groupby("_kernel")
        }

        if kernel_names is None:
            if not csv_durations:
                raise RuntimeError("NCU details CSV has no duration rows")
            top = max(csv_durations, key=csv_durations.get)
            kernel_names = [top]
            durations = csv_durations
        else:
            top = kernel_names[0]
            if top not in csv_durations:
                matches = [
                    name for name in csv_durations if top.lower() in name.lower()
                ]
                top = matches[0] if matches else top

        kernel_df = all_df[all_df["_kernel"] == top].copy()
        if kernel_df.empty:
            raise RuntimeError(
                f"NCU returned no details for kernel '{top}'. Check NCU "
                "permissions (NVreg_RestrictProfilingToAdminUsers) and that no "
                "other profiler instance is running."
            )

        coverage = self._coverage_note(top, durations or csv_durations)
        summary = self._build_ncu_summary(kernel_df, top)
        summary = "\n\n".join(
            part for part in (summary, coverage, _NOT_COLLECTED) if part
        )
        return summary, kernel_names

    async def probe(self, binary_path: Path, source: Path) -> dict:
        """Protocol alias for the probe pass."""
        return await self.profile_kernel_durations(binary_path, source)

    async def detail(
        self,
        binary_path: Path,
        source: Path,
        kernel_names: Optional[list] = None,
        durations: Optional[dict] = None,
    ) -> Tuple[str, list]:
        """Protocol alias for the detail pass."""
        return await self.profile_details(
            binary_path, source, kernel_names=kernel_names, durations=durations
        )

    @staticmethod
    def _coverage_note(top: str, durations: dict) -> str:
        """What the detail pass covers, as a share of total kernel time."""
        if not durations:
            return ""
        total = sum(max(0.0, v) for v in durations.values())
        covered = max(0.0, durations.get(top, 0.0))
        share = (100.0 * covered / total) if total > 0 else 0.0
        skipped = [name for name in durations if name != top]
        note = (
            f"COVERAGE: detail metrics describe only the heaviest kernel "
            f"'{top}', {share:.1f}% of total kernel duration"
        )
        if skipped:
            note += f"; kernels not profiled: {', '.join(skipped)}"
        return note + "."

    def _build_ncu_summary(self, df: pd.DataFrame, kernel_name: str) -> str:
        """Render the parsed detail CSV using the 30-metric group order."""
        lines = [f"Kernel: {kernel_name}"]

        sol = df[df["Section Name"] == "GPU Speed Of Light Throughput"]
        duration_rows = sol[sol["Metric Name"].isin([_DURATION_METRIC, "Duration"])]
        if not duration_rows.empty:
            # Prefer the section's own Duration row over the CLI metric row.
            duration_rows = duration_rows.sort_values(
                by="Metric Name", key=lambda s: s.ne("Duration")
            )
        if not duration_rows.empty:
            row = duration_rows.iloc[0]
            unit = row["Metric Unit"] if pd.notna(row["Metric Unit"]) else ""
            lines.append(
                f"Duration (SpeedOfLight): {row['Metric Value']} {unit}".rstrip()
            )

        for group_name, metrics in PROFILE_METRIC_GROUPS:
            group_lines = []
            for metric_name, display in metrics:
                if metric_name == _DURATION_METRIC:
                    continue
                rows = df[df["Metric Name"] == metric_name]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                unit = row["Metric Unit"] if pd.notna(row["Metric Unit"]) else ""
                group_lines.append(
                    f"  {display}: {row['Metric Value']} {unit}".rstrip()
                )
            if group_lines:
                lines.append(f"Group: {group_name}")
                lines.extend(group_lines)

        advice = df[df["Rule Name"].notna() & df["Rule Description"].notna()]
        if not advice.empty:
            lines.append("NCU ADVICE:")
            for _, row in advice.iterrows():
                lines.append(f"  - [{row['Rule Name']}] {row['Rule Description']}")

        return "\n".join(lines)
