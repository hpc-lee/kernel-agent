# tma_multicast_swizzle

## Overview
- Members (in application order): thread_block_cluster -> tma_async_copy -> tma_swizzle_bank_conflicts
- Target architecture: sm_90
- Bottleneck type: shared-memory bandwidth / L2 (TMA multicast removes redundant tile fetches; swizzle removes bank conflicts)

## Principle
`thread_block_cluster` provides the co-scheduling guarantee the combination needs: blocks launched as a cluster (2-8 blocks, portable) are resident on the same GPC, so a TMA load issued by one block can be received by several blocks over the intra-GPC interconnect instead of each block re-reading the same global data. `tma_async_copy` supplies the data-movement engine: one `cp.async.bulk.tensor` instruction issued by a single elected thread moves a whole multi-dimensional tile into the shared memory of the issuing block, and, in its multicast form, into peer blocks that are members of a 16-bit multicast mask; completion is signaled through an mbarrier with `complete_tx::bytes`, so no `__syncthreads()` is needed for the load/compute handoff. `tma_swizzle_bank_conflicts` closes the loop on the shared-memory side: the tensor map's swizzle mode (128B, 64B, or 32B) makes the hardware lay out the incoming tile bank-conflict-free, replacing manual padding for the ldmatrix/wgmma consumers, and its Caveats state that "best performance requires combining TMA with clusters and TMA multicast". The glue between the members is the multicast mask geometry: for a 2D cluster, the A-tile mask covers the blocks in the cluster's N dimension (blocks sharing the same M row of tiles all consume the same A tile) and the B-tile mask covers the M dimension, as in a standard Hopper producer loop; every block keeps its own swizzled smem copy, so consumers read only local shared memory.

## Applicable Scenarios
- an sm_90+ cluster launch
- multiple CTAs in a cluster consume the same A or B tile
- TMA multicast and a swizzled smem layout are available
- the cluster size matches the multicast mask

## Code Example
```cuda
// Cluster-wide TMA multicast loads with hardware swizzle (sm_90).
// Members: thread_block_cluster (launch geometry),
//          tma_async_copy (bulk tensor loads + mbarrier),
//          tma_swizzle_bank_conflicts (bank-conflict-free smem layout).

// Host: encode tensor maps with CU_TENSOR_MAP_SWIZZLE_128B (tma_swizzle_bank_conflicts)
//   cudaTensorMapEncodeTiled(&tma_A, ..., boxDim={128,32}, SWIZZLE_128B, ...);
//   cudaTensorMapEncodeTiled(&tma_B, ..., boxDim={128,32}, SWIZZLE_128B, ...);

__global__ void __cluster_dims__(2, 2, 1) gemm_tma_multicast( // thread_block_cluster
    const CUtensorMap tma_A, const CUtensorMap tma_B,
    float* C, int M, int N, int K) {

    __shared__ float sA[STAGES][128][32];   // swizzled by TMA: conflict-free
    __shared__ float sB[STAGES][32][128];   // swizzled by TMA: conflict-free
    __shared__ mbarrier_t bar[STAGES];

    int warp_id = threadIdx.x / 32;
    bool is_producer = (warp_id < PRODUCER_WARPS);   // warp_specialized producer

    if (is_producer && threadIdx.x % 32 == 0) {
        // Cluster rank = x + 2*y for a 2x2 cluster. A is shared by the two
        // blocks in the same cluster row (same y); B by the two blocks in the
        // same cluster column (same x). The mask must name those ranks only.
        const int bx = blockIdx.x & 1;
        const int by = blockIdx.y & 1;
        uint16_t mcast_mask_A = (uint16_t)((1u << (2 * by)) |
                                           (1u << (2 * by + 1)));
        uint16_t mcast_mask_B = (uint16_t)((1u << bx) | (1u << (bx + 2)));

        for (int s = 0; s < STAGES; s++) mbarrier_init(&bar[s], 1);

        // One elected thread per block issues the bulk tensor copies (tma_async_copy);
        // the hardware writes each block's smem in the swizzled layout and
        // arrives on the mbarrier when the copies complete.
        cp_async_bulk_tensor_multicast(&sA[0][0][0], tma_A,
                                       blockIdx.y * 128, 0, &bar[0], mcast_mask_A);
        cp_async_bulk_tensor_multicast(&sB[0][0][0], tma_B,
                                       0, blockIdx.x * 128, &bar[0], mcast_mask_B);
    }

    // Consumers: wait on the mbarrier (try_wait), then read the swizzled smem
    // with wgmma/ldmatrix -- no bank conflicts, no manual padding
    // (tma_swizzle_bank_conflicts).
    if (!is_producer) {
        mbarrier_wait(&bar[0]);
        mma_compute(C, sA[0], sB[0]);
    }
    // ... multi-stage loop with k+STAGES prefetch and per-stage barriers ...
}
```

## References
- CUTLASS reference: `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (multicast mask construction over `Layout<ClusterShape>`, SM90_TMA_LOAD_MULTICAST)
- Member strategy docs: strategies/thread_block_cluster.md, strategies/tma_async_copy.md, strategies/tma_swizzle_bank_conflicts.md
