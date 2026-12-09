"""NCU collection: a one-metric probe pass, then a detail-metric pass.

Both collection passes (duration probe, detail profile) run against the
dedicated ``ncu_driver.cpp`` (one launch per kernel, no validation loop), so
NCU replay does not time out. The probe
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
from .errors import ExecutionError, NcuError
from .protocol import find_kernel_names, find_kernel_names_ncu

__all__ = [
    "NcuRunner",
    "KernelProfiler",
    "clean_kernel_name",
    "format_ncu_details_as_csv",
    "PROFILE_METRIC_GROUPS",
    "PROFILE_METRICS",
]

# Detail metrics, grouped for prompt rendering: the 30 from ncu_profiling.md
# plus the FP64 pipe, L2 atomic traffic, LSU wavefronts, local-memory spill
# instructions, fence requests, and the remaining warp-stall reasons.
# Names and suffixes verified with `ncu --query-metrics` on NCU 2022.3 / A40.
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
            ("smsp__inst_executed.sum", "Warp instructions executed"),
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
            (
                "smsp__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active",
                "FP64 (double) pipe utilization",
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
            (
                "smsp__inst_executed_op_local_ld.sum",
                "Local load instructions (register spills)",
            ),
            (
                "smsp__inst_executed_op_local_st.sum",
                "Local store instructions (register spills)",
            ),
            (
                "l1tex__data_pipe_lsu_wavefronts_mem_lg.sum",
                "LSU global/local wavefronts",
            ),
            (
                "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
                "LSU shared wavefronts",
            ),
            (
                "lts__t_sectors_srcunit_tex_op_atom.sum",
                "L2 atomic sectors (global atomics)",
            ),
            (
                "lts__t_requests_aperture_device_op_membar.sum",
                "Device memory barrier requests",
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
            (
                "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
                "Stall: LG throttle (global/local load-store queue full)",
            ),
            (
                "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
                "Stall: MIO throttle (shared-memory/special-math queue full)",
            ),
            (
                "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
                "Stall: math pipe throttle (execution pipe busy)",
            ),
            (
                "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
                "Stall: no instruction (fetch / instruction cache)",
            ),
            (
                "smsp__warp_issue_stalled_imc_miss_per_warp_active.pct",
                "Stall: IMC miss (constant cache)",
            ),
            (
                "smsp__warp_issue_stalled_drain_per_warp_active.pct",
                "Stall: drain (pending stores at exit)",
            ),
            (
                "smsp__warp_issue_stalled_membar_per_warp_active.pct",
                "Stall: membar (memory fence)",
            ),
            (
                "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
                "Stall: branch resolving",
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


def clean_kernel_name(name: str) -> str:
    """Reduce an NCU-displayed kernel name to the name used by ``ncu -k``.

    NCU often reports ``void <unnamed>::kernel<...>``; the ``-k`` filter
    should match the kernel name itself (``kernel``).
    """
    name = (name or "").strip()
    if "<unnamed>::" in name:
        name = name.rsplit("<unnamed>::", 1)[-1]
    name = name.strip()
    if name.startswith("void "):
        name = name[len("void "):].strip()
    return name.split("<", 1)[0].strip()


_DURATION_METRIC = "gpu__time_duration.sum"

_NOT_COLLECTED = (
    "NOT COLLECTED: absolute DRAM/L2 byte counts, per-instruction counts, "
    "source-level counters, and roofline points. "
    "Byte counts must come from the driver's BENCH_LINE, not NCU."
)


class KernelProfiler:
    """Collect NCU durations and detailed metrics for a compiled binary."""

    def __init__(self, logger):
        self.logger = logger
        # Kernel entry symbols read from the last profiled binary; the detail
        # pass reuses this list instead of re-parsing the source.
        self.last_kernel_names: list[str] = []

    @staticmethod
    def _kernel_filter(kernel_names: list) -> str:
        """-k argument for NCU, cleaned of ``void``/``<unnamed>::``/templates."""
        cleaned = []
        for name in kernel_names:
            value = clean_kernel_name(name)
            if value and value not in cleaned:
                cleaned.append(value)
        if not cleaned:
            raise NcuError(f"no usable kernel name in {kernel_names!r}")
        if len(cleaned) == 1:
            return f"-k {shlex.quote(cleaned[0])}"
        pattern = "regex:" + "|".join(re.escape(n) for n in cleaned)
        return f"-k {shlex.quote(pattern)}"

    def _probe_command(self, kernel_names: list) -> str:
        return (
            f"ncu --target-processes all {self._kernel_filter(kernel_names)} "
            f"--clock-control none --cache-control none --csv "
            f"--metrics {_DURATION_METRIC}"
        )

    def _detail_command(self, kernel_names: Optional[list]) -> str:
        filter_arg = (
            f"{self._kernel_filter(kernel_names)} " if kernel_names else ""
        )
        return (
            f"ncu --target-processes all {filter_arg}"
            f"--page details --section=SpeedOfLight --csv --metrics "
            + ",".join(PROFILE_METRICS)
        )

    @staticmethod
    def _base_kernel_names(df: pd.DataFrame) -> pd.Series:
        return df["Kernel Name"].astype(str).str.split("(").str[0].str.strip()

    @staticmethod
    def _duration_ms(group: pd.DataFrame, total: bool = False) -> float:
        """gpu__time_duration.sum of one kernel group, in ms.

        Median over the kernel's launches by default; ``total=True`` sums them
        (the kernel's whole cost within one launch_gpu_implementation call).
        """
        rows = group[group["Metric Name"] == _DURATION_METRIC]
        if rows.empty:
            return 0.0
        unit = (
            str(rows["Metric Unit"].iloc[0]).lower()
            if "Metric Unit" in rows.columns
            else ""
        )
        values = pd.to_numeric(
            rows["Metric Value"].astype(str).str.replace(",", ""), errors="coerce"
        )
        value = values.sum() if total else values.median()
        if pd.isna(value):
            return 0.0
        if "nsec" in unit or unit == "ns":
            return float(value) * 1e-6
        if "usec" in unit or unit == "us":
            return float(value) * 1e-3
        return float(value)

    async def profile_kernel_durations(
        self, binary_path: Path, filepath: Path
    ) -> dict:
        """Probe pass; failure is fatal (no code-only fallback)."""
        try:
            kernel_names = find_kernel_names_ncu(binary_path)
        except Exception as exc:
            self.logger.warning(
                f"cuobjdump symbol scan failed for {binary_path} ({exc}); "
                "falling back to the source-side kernel regex"
            )
            try:
                kernel_names = find_kernel_names(filepath)
            except Exception as source_exc:
                message = (
                    f"failed to find kernel names in {filepath}: "
                    f"{source_exc}"
                )
                self.logger.error(message)
                raise NcuError(message) from source_exc
        self.last_kernel_names = list(kernel_names)
        self.logger.info(f"Collecting durations for {kernel_names}")

        command = self._probe_command(kernel_names)
        try:
            stdout, stderr = await run_gpu_executable(
                binary_path,
                3600,
                job_name=f"{filepath} (durations)",
                prefix_command=f"NVIDIA_TF32_OVERRIDE=0 {command} ",
            )
        except Exception as exc:
            message = f"NCU duration probe failed for {filepath}: {exc}"
            self.logger.error(message)
            raise NcuError(message) from exc

        if "no kernels were profiled" in stdout.lower():
            message = (
                f"NCU profiled no kernels for {filepath}\n"
                f"candidate -k names: {kernel_names}\n"
                f"stdout:\n{stdout[-4000:]}\nstderr:\n{stderr[-4000:]}"
            )
            self.logger.error(message)
            raise NcuError(message)

        try:
            df = format_ncu_details_as_csv(stdout)
        except ValueError as e:
            message = (
                f"failed to parse NCU duration CSV for {filepath}: {e}\n"
                f"stdout:\n{stdout[-4000:]}\nstderr:\n{stderr[-4000:]}"
            )
            self.logger.error(message)
            raise NcuError(message) from e

        if "Metric Name" not in df.columns or "Metric Value" not in df.columns:
            raise NcuError(
                f"NCU duration CSV for {filepath} lacks Metric Name/Metric Value"
            )
        df = df[df["Metric Name"] == _DURATION_METRIC].copy()
        if df.empty:
            raise NcuError(
                f"NCU returned no {_DURATION_METRIC} rows for {filepath}"
            )

        df["_kernel"] = self._base_kernel_names(df)
        durations = {
            str(name): self._duration_ms(group, total=True)
            for name, group in df.groupby("_kernel")
        }
        if not durations:
            raise NcuError(f"NCU returned no kernel durations for {filepath}")
        self.logger.info(f"Kernel durations (ms): {durations}")
        return durations

    async def _run_detail_command(
        self, binary_path: Path, filepath: Path, kernel_names: Optional[list]
    ) -> Tuple[str, str]:
        """Run the detail command; only application replay is retried."""
        base = self._detail_command(kernel_names)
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
                message = f"NCU detail command failed for {filepath}: {text}"
                self.logger.error(message)
                raise NcuError(message) from e
            except Exception as e:
                message = f"NCU detail command failed for {filepath}: {e}"
                self.logger.error(message)
                raise NcuError(message) from e
            if "LaunchFailed" in stdout and not replay_mode:
                self.logger.warning(
                    "NCU kernel replay LaunchFailed; retrying with application replay"
                )
                continue
            return stdout, stderr
        raise NcuError(
            f"NCU detail pass failed for {filepath} after application replay"
        )

    async def profile_details(
        self,
        binary_path: Path,
        filepath: Path,
        kernel_names: Optional[list] = None,
        durations: Optional[dict] = None,
    ) -> Tuple[str, list]:
        """Detail pass: SOL section + detail metrics for the selected kernel.

        Returns the rendered summary and the kernel name NCU actually
        matched. Raises NcuError on failure; the caller decides whether
        another ``-k`` candidate is worth trying.
        """
        if kernel_names is None:
            raise NcuError(f"detailed NCU requires a kernel name for {filepath}")
        kernel_names = list(kernel_names)
        self.logger.info(f"Profiling {kernel_names} in detail")

        details_stdout, details_stderr = await self._run_detail_command(
            binary_path, filepath, kernel_names
        )
        if "no kernels were profiled" in details_stdout.lower():
            message = (
                f"NCU profiled no kernels for {filepath}\n"
                f"candidate -k names: {kernel_names}\n"
                f"stdout:\n{details_stdout[-4000:]}\n"
                f"stderr:\n{details_stderr[-4000:]}"
            )
            self.logger.error(message)
            raise NcuError(message)

        try:
            all_df = format_ncu_details_as_csv(details_stdout)
        except ValueError as e:
            message = (
                f"failed to parse NCU details CSV for {filepath}: {e}\n"
                f"stdout:\n{details_stdout[-4000:]}\n"
                f"stderr:\n{details_stderr[-4000:]}"
            )
            self.logger.error(message)
            raise NcuError(message) from e

        required = {"Section Name", "Kernel Name", "Metric Name", "Metric Value"}
        missing = required - set(all_df.columns)
        if missing:
            raise NcuError(
                f"NCU details CSV for {filepath} lacks columns: {sorted(missing)}"
            )

        all_df = all_df.copy()
        all_df["_kernel"] = self._base_kernel_names(all_df)
        csv_durations = {
            str(name): self._duration_ms(group)
            for name, group in all_df.groupby("_kernel")
        }
        if not csv_durations:
            raise NcuError(f"NCU details CSV for {filepath} has no duration rows")

        top = kernel_names[0]
        wanted = clean_kernel_name(top)
        exact = [
            name
            for name in csv_durations
            if clean_kernel_name(name) == wanted
        ]
        if exact:
            top = max(exact, key=lambda name: csv_durations[name])
        else:
            needle = (wanted or top).lower()
            matches = [
                name
                for name in csv_durations
                if needle in clean_kernel_name(name).lower()
            ]
            if not matches:
                raise NcuError(
                    f"NCU returned no details for kernel '{top}' in {filepath}; "
                    f"available kernels: {sorted(csv_durations)}"
                )
            top = max(matches, key=lambda name: csv_durations[name])

        kernel_df = all_df[all_df["_kernel"] == top].copy()
        if kernel_df.empty:
            raise NcuError(
                f"NCU returned no details for kernel '{top}' in {filepath}; "
                f"stdout:\n{details_stdout[-4000:]}\n"
                f"stderr:\n{details_stderr[-4000:]}"
            )

        coverage = self._coverage_note(top, durations or csv_durations)
        summary = self._build_ncu_summary(kernel_df, top)
        summary = "\n\n".join(
            part for part in (summary, coverage, _NOT_COLLECTED) if part
        )
        metric_lines = sum(
            1
            for line in summary.splitlines()
            if (
                line.startswith("  ")
                or line.startswith("Duration (SpeedOfLight)")
            )
            and ":" in line
        )
        has_advice = "NCU ADVICE" in summary
        self.logger.info(
            f"NCU details for {top}: {metric_lines} metric lines, "
            f"advice={'yes' if has_advice else 'no'}"
        )
        if metric_lines < len(PROFILE_METRICS):
            self.logger.warning(
                f"NCU returned {metric_lines}/{len(PROFILE_METRICS)} requested "
                f"metric lines for {top}"
            )
        # Return every kernel NCU actually collected, heaviest first. The
        # first is the primary label; the rest let the caller avoid
        # re-profiling kernels this pass already covered.
        collected = sorted(
            csv_durations, key=lambda name: csv_durations[name], reverse=True
        )
        return summary, collected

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
        wanted = clean_kernel_name(top)
        total = sum(max(0.0, v) for v in durations.values())
        covered = sum(
            max(0.0, value)
            for name, value in durations.items()
            if clean_kernel_name(name) == wanted
        )
        share = (100.0 * covered / total) if total > 0 else 0.0
        skipped = [
            name
            for name in durations
            if clean_kernel_name(name) != wanted
        ]
        note = (
            f"COVERAGE: detail metrics describe only the heaviest kernel "
            f"'{top}', {share:.1f}% of total kernel duration"
        )
        if skipped:
            note += f"; kernels not profiled: {', '.join(skipped)}"
        return note + "."

    def _build_ncu_summary(self, df: pd.DataFrame, kernel_name: str) -> str:
        """Render the parsed detail CSV in PROFILE_METRIC_GROUPS order."""
        lines = [f"Kernel: {kernel_name}"]
        has_unit = "Metric Unit" in df.columns

        sol = df[df["Section Name"] == "GPU Speed Of Light Throughput"]
        duration_rows = sol[sol["Metric Name"].isin([_DURATION_METRIC, "Duration"])]
        if not duration_rows.empty:
            # Prefer the section's own Duration row over the CLI metric row.
            duration_rows = duration_rows.sort_values(
                by="Metric Name", key=lambda s: s.ne("Duration")
            )
        if not duration_rows.empty:
            # Per-launch duration. The MEASURED EVIDENCE kernel_ms is the sum
            # over launches inside the one-call NCU driver.
            row = duration_rows.iloc[0]
            unit = (
                row["Metric Unit"]
                if has_unit and pd.notna(row["Metric Unit"])
                else ""
            )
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
                unit = (
                    row["Metric Unit"]
                    if has_unit and pd.notna(row["Metric Unit"])
                    else ""
                )
                group_lines.append(
                    f"  {display}: {row['Metric Value']} {unit}".rstrip()
                )
            if group_lines:
                lines.append(f"Group: {group_name}")
                lines.extend(group_lines)

        if "Rule Name" in df.columns and "Rule Description" in df.columns:
            advice = df[df["Rule Name"].notna() & df["Rule Description"].notna()]
        else:
            advice = df.iloc[0:0]
        if not advice.empty:
            lines.append("NCU ADVICE:")
            for _, row in advice.iterrows():
                lines.append(f"  - [{row['Rule Name']}] {row['Rule Description']}")

        return "\n".join(lines)
