import pandas as pd
from io import StringIO

__all__ = [
    "format_ncu_details_as_csv",
    "UTILIZATION_METRICS",
]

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
    """From chatwithncu.
    Extract the csv content from the NCU log and return it.

    This removes lines like:
    ==PROF== Connected to process 2223422 (/tmp/kernelagent/compile_env/build/main)
    passed
    ==PROF== Disconnected from process 2223422
    "File Path","/tmp/kernelagent/compile_env/cuda_model.cuh"
    """
    csv_start_index = log.find(marker_string)
    if csv_start_index == -1:
        raise ValueError(f"Marker string not found in ncu output: {log}")

    if header_replacement:
        log = log.replace(marker_string, header_replacement)

    # validate the CSV content
    csv = log[csv_start_index:]

    # Extract only the CSV content from the cuda file. Subsequent CSVs report reports on atomic methods located in the cuda library like __ldg, __shfl_down_sync, etc.
    if '"File Path"' in csv:
        csv = csv[: csv.find('"File Path"')]

    lines = csv.splitlines()
    df = pd.read_csv(StringIO(lines[0]))
    num_columns = len(df.columns)
    for i, line in enumerate(lines, 1):
        line_df = pd.read_csv(StringIO(line))
        num_entries = len(line_df.columns)
        if num_entries > num_columns:
            # num_entries may be smaller than num_columns if some columns are not applicable
            # for a particular metric.
            raise ValueError(
                f"Number of entries in line {i} ({num_entries}) is larger than the number of columns ({num_columns}). Full Log:\n{csv}"
            )
    return pd.read_csv(StringIO(csv))


def format_ncu_details_as_csv(ncu_output: str) -> pd.DataFrame:
    """From chatwithncu.
    Remove the header of ncu generated details csv content and return the cleaned string.
    """
    marker_string = '"ID","Process ID","Process Name","Host Name"'
    return parse_csv_from_log(ncu_output, marker_string)


