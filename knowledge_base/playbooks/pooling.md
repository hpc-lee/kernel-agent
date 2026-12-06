# pooling

## Overview
Techniques: vectorized_memory_access, memory_coalescing_optimization, shared_memory_tiling, loop_unrolling, predicated_execution
Pooling (max/avg, 1D/2D/3D, dilated, padded, ceil-mode) shrinks each window to one output. It is bandwidth-bound in the common case; the interesting work is coalescing the window reads and handling boundaries without divergence.

## Priority Techniques
- `vectorized_memory_access`: load the contiguous W span with float4 when the window and alignment allow it; a scalar fallback for the tail.
- `memory_coalescing_optimization`: map consecutive threads to consecutive output W positions; avoid one thread per channel plane.
- `shared_memory_tiling`: for large windows or 3D pooling, stage the input tile once and reuse it across overlapping windows.
- `loop_unrolling`: unroll the window loop with compile-time kernel size; use shifted adds for avg pooling (sliding window) where applicable.
- `grid_size_optimization`: enough blocks to fill all SMs; a 1D grid over N*C*H*W_out is usually simplest.
- `predicated_execution`: predicated boundary loads keep one code path and avoid warp divergence.

## Discriminating Signals
- DRAM throughput near SOL and low compute: streaming limit; focus on vector width and coalescing.
- Uncoalesced global loads (sectors/request high): thread mapping crosses W or channel planes.
- Divergence/branch stalls at the boundary: predicates or clamped indices instead of branches.
- Low occupancy on small channel counts: the grid is too small; split W across blocks.

## Common Failure Modes
- ceil_mode / padding arithmetic off by one, or a window that reads past the padded region.
- Max pooling with NaN: `fmaxf` semantics differ from PyTorch when the window contains NaN.
- Average pooling divisor wrong for count_include_pad or at the boundary.
- Dilation applied to the wrong axis, or overlapping windows written twice.
- Tail predication missing for non-multiple-of-4 sizes; vector load crosses the tensor end.
