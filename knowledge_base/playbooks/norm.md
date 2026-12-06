# norm

## Overview
Techniques: algorithmic_changes, block_reduction_pattern, warp_reduction_pattern, fused_operations, vectorized_memory_access
Normalization, loss and reduction operators reduce one or more axes and then either write a small output (norms, means, losses) or rescale the input (softmax, layernorm, groupnorm, batchnorm). The dominant cost is usually the number of passes over the data and the reduction's synchronization, not arithmetic.

## Priority Techniques
- `algorithmic_changes`: choose the right number of passes. A row-wise softmax needs max, then sum, then write; a layernorm needs mean and variance in one pass (Welford or sum/sumsq). Fusing the final rescale into the last pass avoids an extra read/write.
- `block_reduction_pattern` / `warp_reduction_pattern`: shuffle reduction inside a warp, one shared-memory handoff per block; avoid a barrier tree per row.
- `reduce_synchronization_frequency`: one block per row (or a few rows per block) with one barrier, not one barrier per element.
- `vectorized_memory_access`: 128-bit accesses for the streaming read and write; keep alignment and a scalar tail.
- `fused_operations` / `shared_memory_reuse`: fuse bias, activation or the final scaling into the same kernel when it saves a full pass.
- `multiple_accumulators`: independent partial sums per thread reduce the dependency chain on long rows.

## Discriminating Signals
- DRAM traffic roughly 2x or 3x the tensor size: too many passes; fuse or use online statistics.
- `barrier` stalls dominant: too many block-wide reductions; use warp shuffles.
- Long `long_scoreboard` stalls with one block per row: not enough concurrent rows; process several rows per block or split the row.
- fp64 pipe active: accidental double accumulation; use fp32 or a compensated sum unless the harness requires fp64.
- Low occupancy from registers: a per-thread accumulator array for multiple rows is too large.

## Common Failure Modes
- Accumulating in the wrong precision (fp64 in an fp32 task costs throughput; fp16 accumulation breaks tolerance).
- softmax without max subtraction: `expf` overflows for large logits; the harness scaled cases will catch it.
- `expf(x) - 1.0f` for ELU/SELU near zero: use `expm1f`; otherwise small outputs round to zero.
- Loss reductions over the wrong axis, wrong divisor, or ignoring ignore_index/weights.
- `log(0)` or `sqrt(0)` producing NaN/inf where the reference is finite.
- Subsampling a reduction input to save traffic: forbidden and detected by structured cases.
