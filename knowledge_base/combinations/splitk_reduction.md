# splitk_reduction

## Overview
- Members (in application order): workload_balancing -> atomic_optimization -> block_reduction_pattern -> grid_size_optimization -> multiple_accumulators
- Target architecture: all
- Bottleneck type: insufficient parallelism / atomic contention (the K dimension is split across CTAs to fill the grid and reduce atomic pressure)

## Principle
`workload_balancing` splits the K dimension into partitions and assigns them across the grid so every SM gets a comparable amount of reduction work — the partial-sum split that makes a wide reduction behave like a parallel problem. Each split produces a partial result in its own workspace slot, which is `atomic_optimization`'s contribution: per-partition slots (stride `partition_stride`) remove the contention of all blocks hammering one destination, and where a single accumulator target is unavoidable the atomic update is the merge primitive (optionally warp-aggregated). The partials are merged by a dedicated finalize kernel, which is where `multiple_accumulators` + `instruction_reordering` act: each thread owns one output element (a vector-wide fragment), and it accumulates four workspace partials per loop stage — batched loads first, then a batched reduction over the in-register fragment, so four independent accumulate chains overlap the load latency of the next batch. `grid_size_optimization` sizes this finalize launch: one threadblock is mapped to each output tile; `block_reduction_pattern` closes the picture when the merge target is block-wide — the per-thread fragment results are combined within the CTA before the atomic/workspace write, keeping global atomics at one per block.

The finalize launch shape is fixed, not free: `grid = (problem_size.row / Shape::kRow,
problem_size.column / Shape::kColumn)` with `block = (Shape::kColumn / kElementsPerAccess,
Shape::kRow)`, which maps exactly one threadblock to each output tile; each thread owns a
`kElementsPerAccess`-wide `AlignedArray` fragment and accumulates `kPartitionsPerStage = 4`
workspace partials per loop stage. Both numbers must match the workspace layout produced by
the main kernel or the merge silently reads stale slots.

## Applicable Scenarios
- a GEMM with small M/N and large K
- the grid without split-K does not fill the SMs
- a reduction workspace and deterministic accumulation are available
- the reduction overhead is smaller than the parallelism gain

## Code Example
```cuda
// Split-K reduction: per-partition partials merged by a finalize kernel.
// Reference: a split-K device reduction with a finalize kernel.

// --- Main kernel (one grid pass per K partition, or split-K GEMM mainloop):
// workload_balancing: each block computes its partition's partial for an output tile
__global__ void splitk_partial(const float* src, float* workspace, int inner_count) {
    // ... block-level reduction over this partition (block_reduction_pattern) ...
    // atomic_optimization: one merged write per block to this partition's slot
    float partial = block_reduce(src + split_offset, inner_count / num_splits);
    if (threadIdx.x == 0)
        atomicAdd(&workspace[tile_id * num_splits + split_id], partial);
}

// --- Finalize kernel: merge the partials:
// grid_size_optimization: one block per output tile
//   BLK_ROWS x BLK_COLS tile, VEC = 4 floats per thread
//   grid = (rows / BLK_ROWS, cols / BLK_COLS)
//   block = (BLK_COLS / VEC, BLK_ROWS)
__global__ void __launch_bounds__(BLK_ROWS * BLK_COLS)
reduce_split_k(const float* workspace, float* dst, int partitions, int partition_stride) {
    // one thread per output element; vectorized float4 fragment
    float4 acc = {0, 0, 0, 0};

    const float4* wptr = reinterpret_cast<const float4*>(
        workspace + blockIdx.x * BLK_ROWS * inner_stride + threadIdx.y * inner_stride
                    + threadIdx.x * VEC);

    // multiple_accumulators + instruction_reordering: four partials per stage
    // are loaded first, then accumulated -- 4 independent chains
    for (int k = 0; k < partitions; k += 4) {
        float4 frag[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) if (k + i < partitions)
            frag[i] = wptr[i * partition_stride];          // batched loads
        #pragma unroll
        for (int i = 0; i < 4; i++) if (k + i < partitions)
            { acc.x += frag[i].x; acc.y += frag[i].y; acc.z += frag[i].z; acc.w += frag[i].w; }
    }

    // vectorized store of the merged result
    reinterpret_cast<float4*>(dst + ...)[threadIdx.x] = acc;
}
```

## References
- CUTLASS reference: `include/cutlass/reduction/device/reduce_split_k.h` (driver launching Kernel<<<grid, block>>>, grid_shape = problem_size / Shape, kPartitionsPerStage=4 staged accumulate, AlignedArray fragments, partition_stride workspace layout), `include/cutlass/reduction/kernel/reduce_split_k.h` (ReduceSplitK operator body)
- Member strategy docs: strategies/workload_balancing.md, strategies/atomic_optimization.md, strategies/block_reduction_pattern.md, strategies/grid_size_optimization.md, strategies/multiple_accumulators.md
