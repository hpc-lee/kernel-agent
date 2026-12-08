# sm90_persistent_ws_rasterized

## Overview
- Members (in application order): persistent_kernels -> warp_specialization -> thread_block_cluster -> cluster_geometry_tuning -> tma_async_copy
- Target architecture: sm_90a
- Applicable SM: sm_90a
- Bottleneck type: insufficient parallelism / wave quantization (persistent CTAs and rasterization improve L2 reuse and tail balance)

## Principle
`persistent_kernels` sets the grid: instead of one block per output tile, the kernel is launched with a grid equal to the resident capacity (clusters per SM x SMs), and each cluster loops over many tiles, claiming work from a persistent tile scheduler. `thread_block_cluster` + `cluster_geometry_tuning` shape the scheduling unit: tiles are assigned per cluster (the scheduler rasterizes over cluster IDs, not block IDs), and a 2x1x1 cluster is the typical geometry that gives TMA multicast along the N dimension; the scheduler maps `cluster_id -> (work_idx_m, work_idx_n)` with a `log_swizzle_size` XOR swizzle so adjacent clusters are scheduled onto adjacent M-tiles (raster order along N), keeping the mapping L2-friendly. `warp_specialization` organizes each 256-thread CTA as two warpgroups — warpgroup 0 is the producer (4 warps), warpgroup 1 is the consumer (4 warps) — and `tma_async_copy` is the producer's tool: the producer warpgroup issues `cp.async.bulk.tensor` loads with multicast masks and mbarrier `complete_tx::bytes` completion, while the consumer warpgroup waits on the barrier and runs wgmma. A static assertion ensures the tile scheduler is a persistent scheduler; per-tile work, cluster-local rasterization, and the mbarrier handoff inside the mainloop pipeline are recomputed each iteration so the same resident clusters drain the whole grid without relaunch.

## Applicable Scenarios
- an sm_90a GEMM with many output tiles
- launch overhead or the tail wave limits non-persistent scheduling
- cluster rasterization can improve L2 locality
- the persistent scheduler supports the tile shape

## Code Example

```cuda
// Persistent, warp-specialized, cluster-rasterized GEMM (sm_90a).
// See the sm90_gemm_tma_warpspecialized combination for the mainloop itself.
#define NUM_SMS 132              // from cudaDeviceProp
#define CLUSTERS_PER_SM 1        // occupancy-limited cluster residency
#define GRID_CLUSTERS (NUM_SMS * CLUSTERS_PER_SM)   // persistent grid (1 cluster = 2 CTAs)

__global__ void __cluster_dims__(2, 1, 1)   // thread_block_cluster: 2x1x1
gemm_persistent_ws(const __grid_constant__ CUtensorMap tma_A,
                   const __grid_constant__ CUtensorMap tma_B,   // required for TMA descriptors
                   float* C, int M, int N, int K) {
    // --- persistent_kernels + cluster_geometry_tuning: ---
    // this cluster loops over tiles; the rasterized scheduler computes the
    // tile coordinates from (cluster_id, block-in-cluster) with AlongN order
    // and a log_swizzle_size XOR swizzle.
    int cluster_id = blockIdx.x / 2;   // cluster index, NOT block index: the 2 CTAs
                                       // of a cluster must agree on the same cluster_id
    int work_m, work_n;
    int wg = threadIdx.x / 128;        // warp_specialization: 2 warpgroups
    bool is_producer = (wg == 0);

    __shared__ half sA[STAGES][128][64];
    __shared__ half sB[STAGES][64][256];
    __shared__ mbarrier_t ready[STAGES], empty[STAGES];

    for (int t = 0; t < tiles_per_cluster; t++) {   // persistent loop over tiles
        // tile index for THIS iteration: cluster_id + t*GRID_CLUSTERS (computing
        // t*GRID at the END of iteration t lands one tile behind: tile 0 would be
        // consumed twice and the last tile never). Rasterized mapping keeps
        // adjacent clusters on adjacent M-tiles (L2-friendly) — the whole point.
        rasterize_along_n(cluster_id + t * GRID_CLUSTERS, log_swizzle_size, &work_m, &work_n);   // swizzle = bit rearrangement, not XOR

        // Producer warpgroup: tma_async_copy bulk tensor loads with multicast mask
        if (is_producer) {
            // empty[] must be armed AND consumed: before refilling the stage the
            // producer waits for the consumer's release from the PREVIOUS tile —
            // otherwise the TMA overwrites smem the in-flight wgmma/epilogue is
            // still reading (skip the wait on the first tile; stage starts free).
            if (t > 0) mbarrier_wait_parity(&empty[0], (t - 1) & 1);

            mbarrier_arrive_expect_tx(&ready[0], 1, tma_bytes);
            cp_async_bulk_tensor_multicast(&sA[0][0][0], tma_A, work_m, k_tile,
                                           &ready[0], mcast_mask);
            cp_async_bulk_tensor_multicast(&sB[0][0][0], tma_B, work_n, k_tile,
                                           &ready[0], mcast_mask);
        } else {
            // Consumer warpgroup: wait on mbarrier, wgmma mainloop, epilogue
            mbarrier_wait_parity(&ready[0], t & 1);

            wgmma_mainloop(acc, sA, sB);
            wgmma_wait_group(0);   // drain before either releasing or storing from smem

            epilogue_tma_store(C, work_m, work_n, acc);   // shared->global TMA store
            mbarrier_arrive(&empty[0]);                   // release the stage to the producer
        }
    }
}
```

## References
- CUTLASS references: `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` (WarpGroupRole Producer/Consumer, static_assert PersistentScheduler, mainloop pipeline with mbarrier), `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` (PersistentTileSchedulerSm90, RasterOrder::AlongN, log2_swizzle cluster swizzle), `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (TMA multicast masks)
- Member strategy docs: strategies/persistent_kernels.md, strategies/warp_specialization.md, strategies/thread_block_cluster.md, strategies/cluster_geometry_tuning.md, strategies/tma_async_copy.md
