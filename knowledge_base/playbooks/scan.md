# scan

## Overview
Techniques: algorithmic_changes, block_reduction_pattern, warp_reduction_pattern, reduce_synchronization_frequency, vectorized_memory_access
Prefix scans (cumsum, cumprod, exclusive/reverse/masked variants) have a serial dependency along the scan axis while the other axes are independent. The output is the same size as the input, so a correct parallel scan is usually bandwidth-bound; a naive one is latency-bound.

## Priority Techniques
- `algorithmic_changes`: blocked scan is the default lever. Each block scans a tile in shared memory, keeps one carry per block, then adds the exclusive prefix of block carries in a second pass (or decoupled look-back for one kernel).
- `warp_reduction_pattern` / `block_reduction_pattern`: use warp shuffles for the intra-warp scan and one shared-memory barrier for the block carry; do not rebuild a log2(blockDim) barrier tree.
- `reduce_synchronization_frequency`: one barrier per tile, not one per element.
- `vectorized_memory_access`: 128-bit loads/stores for the streaming passes; the scan arithmetic is cheap relative to traffic.
- `work_distribution_optimization`: assign one warp or block per row; do not give one thread a whole row.

## Discriminating Signals
- Low SM/DRAM utilization together with `stalled_wait` or `long_scoreboard`: the dependency chain, not bandwidth, is the limit.
- One block per row with a small grid: insufficient parallelism; split long rows into tiles with carries.
- High DRAM traffic but low useful bandwidth: the naive kernel re-reads the prefix for every element.
- `barrier` stalls rising with block size: too many barriers per tile.

## Common Failure Modes
- One thread per row: no intra-row parallelism, latency scales with row length.
- One block per row: the grid is too small to fill the GPU on long, narrow inputs.
- Decoupled look-back with missing acquire/release ordering: intermittent wrong prefixes.
- Exclusive offset or reverse indexing off by one; masked entries not treated as zero.
- cumprod overflow in the reference or candidate at large scales; keep the case at a scale where the reference is finite.
