"""NCU CSV parsing and the metrics requested for bottleneck diagnosis."""
import pandas as pd
from io import StringIO

__all__ = [
    "format_ncu_details_as_csv",
    "UTILIZATION_METRICS",
    "PROFILE_METRIC_GROUPS",
    "PROFILE_METRICS",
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
