# streamk_load_balanced

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): persistent_kernels -> workload_balancing -> tail_effect_mitigation -> atomic_optimization -> grid_wave_alignment
- Target architecture: all
- Bottleneck type: insufficient parallelism / load imbalance (Stream-K assigns partial tiles to balance waves)

## Principle
`persistent_kernels` fixes the launch shape: the grid is sized to the resident capacity (num_SMs x blocks per SM), so every SM hosts resident blocks for the whole kernel and there is exactly one full wave — which is `grid_wave_alignment`'s end state by construction (the "last wave" is never underfull because there is only one wave). `workload_balancing` supplies the decomposition that makes the persistent blocks equally loaded: instead of one block per output tile, the K dimension is split so that each work unit is (output tile, k-range), and the scheduler partitions the total K-tiles into near-equal `sk_units`; CUTLASS's `PersistentTileSchedulerSm90StreamK` encodes this in `WorkTileInfo` (`M_idx/N_idx/K_idx`, `k_tile_count`, `k_tile_remaining`, `is_separate_reduction`), with `k_tile_count != tiles_per_output_tile` marking the partial units that `requires_fixup`. `tail_effect_mitigation` is what the K-splitting achieves: leftover K-tiles that would form a tail wave become extra partial work units absorbed by already-resident blocks. `atomic_optimization` governs the merge: partial products are reduced in a global workspace guarded by per-tile lock barriers — `wait_eq`/`wait_lt` before accumulating, `arrive_inc` (incrementing by `k_tile_count`) after — so a block that finishes its unit claims the next one while peers' partials accumulate; when separate reduction units are used, each peer increments by 1 and the last one (`is_final_split`) does `BlockStripedReduce::load_add` and computes the epilogue.

## Applicable Scenarios
- a GEMM with irregular or small tile counts
- persistent scheduling and a reduction workspace are available
- the tail wave dominates the runtime
- deterministic reduction is required or acceptable

## Code Example
```cuda
// Stream-K load-balanced GEMM (persistent, split-K with workspace reduction).
// References: CUTLASS sm90_tile_scheduler_stream_k.hpp
//             (PersistentTileSchedulerSm90StreamK, WorkTileInfo, BarrierManager)

#define NUM_SMS 132
#define BLOCKS_PER_SM 2
#define GRID (NUM_SMS * BLOCKS_PER_SM)      // [persistent_kernels] + [grid_wave_alignment] one full wave

__global__ void gemm_stream_k(const half* A, const half* B, float* C,
                              float* workspace, uint32_t* locks,  // reduction partials + locks
                              int M, int N, int K, int tiles_per_output) {
    int my_block = blockIdx.x;              // static stream-K partition (no atomic cursor)

    // [workload_balancing] + [tail_effect_mitigation]: this block's work unit
    // covers several output tiles, with a k-range of tiles_per_output /
    // sk_units k-tiles each -- the ragged K tail is absorbed as partial units
    WorkTileInfo w = assign_streamk_work(my_block, tiles_per_output, K / BLK_K);

    for (int k = 0; k < w.k_tile_count; k++) {
        load_tile(sA, sB, w.M_idx, w.N_idx, w.K_idx + k);
        wgmma_mainloop(acc, sA, sB);        // partial accumulation in registers
    }

    // [atomic_optimization] merge partials through per-tile lock barriers
    if (w.is_final_split) {
        barrier_wait_eq(&locks[w.tile], w.K_idx);          // wait for preceding splits
        BlockStripedReduce::load_add(acc, workspace[w.tile]);  // add previous partials
        epilogue_store(C, w.M_idx, w.N_idx, acc);          // final split does the epilogue
    } else {
        if (w.K_idx == 0) {
            BlockStripedReduce::store(workspace[w.tile], acc); // first split seeds workspace
        } else {
            barrier_wait_lt(&locks[w.tile], 1);                // wait for the first split
            BlockStripedReduce::reduce(workspace[w.tile], acc);
        }
        barrier_arrive_inc(&locks[w.tile], w.k_tile_count);    // signal with K-tile count
    }
}
```

## References
- CUTLASS reference: `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp` (PersistentTileSchedulerSm90StreamK: WorkTileInfo with k_tile_count/k_tile_remaining/is_final_split, reduction workspace + lock workspace, wait_eq/wait_lt/arrive_inc, BlockStripedReduce store/reduce/load_add, separate reduction units)
- Member strategy docs: strategies/persistent_kernels.md, strategies/workload_balancing.md, strategies/tail_effect_mitigation.md, strategies/atomic_optimization.md, strategies/grid_wave_alignment.md
