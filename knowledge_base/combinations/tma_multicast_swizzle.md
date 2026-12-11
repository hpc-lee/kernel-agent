# tma_multicast_swizzle

## Overview
- Members (in application order): thread_block_cluster -> tma_async_copy -> tma_swizzle_bank_conflicts
- Target architecture: sm_90, sm_90a, sm_100a, sm_103a, sm_110a
- Bottleneck type: shared-memory bandwidth / L2 (TMA multicast removes redundant tile fetches; swizzle removes bank conflicts)

## Principle
`thread_block_cluster` provides the co-scheduling guarantee the combination needs: blocks launched as a cluster (2-8 blocks, portable) are resident on the same GPC, so a TMA load issued by one block can be received by several blocks over the intra-GPC interconnect instead of each block re-reading the same global data. `tma_async_copy` supplies the data-movement engine: one `cp.async.bulk.tensor` instruction issued by a single elected thread moves a whole multi-dimensional tile into the shared memory of the issuing block, and, in its multicast form, into peer blocks that are members of a 16-bit multicast mask; completion is signaled through an mbarrier with `complete_tx::bytes`, so no `__syncthreads()` is needed for the load/compute handoff. `tma_swizzle_bank_conflicts` closes the loop on the shared-memory side: the tensor map's swizzle mode (128B, 64B, or 32B) makes the hardware lay out the incoming tile bank-conflict-free, replacing manual padding for the ldmatrix/wgmma consumers, and its Caveats state that "best performance requires combining TMA with clusters and TMA multicast". The glue between the members is the multicast mask geometry: for a 2D cluster, the A-tile mask covers the blocks in the cluster's N dimension (blocks sharing the same M row of tiles all consume the same A tile) and the B-tile mask covers the M dimension, as in a standard Hopper producer loop; every block keeps its own swizzled smem copy, so consumers read only local shared memory.

Runtime traps for this combination:
- **Illegal instruction is usually a cluster/multicast protocol violation**: issuing TMA
  multicast from a thread whose rank is not the elected CTA in the cluster, or a multicast
  mask that does not cover every participating CTA rank, traps on sm_90a. Elect ONE thread
  (rank 0 of CTA 0) per multicast, build the mask from the FULL cluster dimension, and never
  mix multicast loads with per-CTA loads against the same mbarrier.
- **Multicast mask and barrier arrival must agree**: every CTA covered by the mask receives
  the data, but only the ELECTED CTA's `expect_tx` counts the full bytes — non-elected CTAs
  must `expect_tx` only their own share or plain-arrive. Mismatched accounting hangs
  (execution timeout) or double-frees the barrier phase.
- **Swizzle mode and smem box must be a matched pair**: a `CU_TENSOR_MAP_SWIZZLE_128B` tensor
  map written into linear smem (or vice versa) reads plausible-but-wrong tiles — it compiles,
  runs, and fails only on numerics. The swizzle mode, boxDim bytes, and the smem layout the
  wgmma/mma consumes must come from ONE recipe.
- **NCU details profiling may hit driver LaunchedFailed on the cluster launch** — that is a
  profiler/tooling limitation, not a kernel defect; application replay recovers. Do not "fix"
  a kernel that validates correctly.
- **Grid must be a multiple of the cluster dim at launch**: a grid not divisible by
  CLUSTER_X fails with `invalid argument` before any kernel code runs.

## Applicable Scenarios
- an sm_90+ cluster launch
- multiple CTAs in a cluster consume the same A or B tile
- TMA multicast and a swizzled smem layout are available
- the cluster size matches the multicast mask
- NCU `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` is high — bank conflicts are measured,
  not guessed
- A cluster of CTAs provably loads overlapping tiles (same B operand rows in GEMM, shared
  filters in convolution)
- Already on TMA-based loads; and everything else failed with the kernel within ~1.2x of
  roofline (only then is removing bank conflicts the right last step)

## Implementation Notes

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- On a target without TMA, the cp.async row is the load path; do not emulate TMA with inline PTX.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// Cluster-wide TMA multicast loads with hardware swizzle (sm_90).
//   Members: thread_block_cluster (launch geometry),
//            tma_async_copy (bulk tensor loads + mbarrier),
//            tma_swizzle_bank_conflicts (bank-conflict-free smem layout).
// Host: encode tensor maps with CU_TENSOR_MAP_SWIZZLE_128B (tma_swizzle_bank_conflicts).
// The encoder is a DRIVER-API call: #include <cuda.h> and use
//   cuTensorMapEncodeTiled(&tma_A, CUtensorMapDataType..., boxDim={128,32},
//                          CU_TENSOR_MAP_SWIZZLE_128B, ...);
// The runtime-API spelling cudaTensorMapEncodeTiled does NOT exist in CUDA 12.x
// headers; writing it is the #1 compile failure for this combination.
__global__ void __cluster_dims__(2, 2, 1) gemm_tma_multicast(   // thread_block_cluster
    // Tensor maps MUST be passed as const __grid_constant__ (or by pointer);
    // passing a bare CUtensorMap by value yields CUDA_ERROR_INVALID_VALUE /
    // "invalid argument" at launch and garbage data at runtime.
    const __grid_constant__ CUtensorMap tma_A,
    const __grid_constant__ CUtensorMap tma_B,
    float* C, int M, int N, int K) {

    // sA/sB at STAGES=4 cost 4*128*32*4B*2 = 128 KB total — EXCEEDS the 48 KB
    // static limit. Static __shared__ must stay <= 48 KB total; anything above
    // needs `extern __shared__` + cudaFuncSetAttribute(MaxDynamicSharedMemorySize)
    // on the host before launch (opt-in up to 227 KB on sm_90).
    __shared__ float sA[STAGES][128][32];   // swizzled by TMA: conflict-free
    __shared__ float sB[STAGES][32][128];   // swizzled by TMA: conflict-free
    __shared__ mbarrier_t bar[STAGES];

    int warp_id = threadIdx.x / 32;
    bool is_producer = (warp_id < PRODUCER_WARPS);   // warp_specialized producer

    // mbarrier init: do it block-uniformly (thread 0) so every consumer thread
    // of the block sees initialized storage BEFORE any wait — the async-proxy
    // fence only orders TMA-side visibility, it does NOT order generic-proxy
    // reads by other threads; the __syncthreads() is therefore mandatory.
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; s++) mbarrier_init(&bar[s], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Make the inits visible to the async proxy (TMA engine) before use.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    if (is_producer && threadIdx.x % 32 == 0) {
        // Multicast mask bit i = cluster rank i receives the copy. The A tile is
        // shared by the blocks of ONE CLUSTER ROW (same blockIdx.y), the B tile
        // by the blocks of ONE CLUSTER COLUMN (same blockIdx.x): with mask
        // 0x000F (all 4) on both, each block's A/B copies would race writing
        // DIFFERENT coords into every block's smem. The masks must be the
        // sharing pair only, and only the pair's leader issues (each issue
        // arrives on EVERY masked block's bar; two blocks issuing the same
        // tile would double-arrive and corrupt the phase):
        int cx = blockIdx.x % 2, cy = blockIdx.y % 2;   // 2x2 cluster coords
        bool row_leader    = (cx == 0);   // issues A for its row pair
        bool column_leader = (cy == 0);   // issues B for its column pair
        uint16_t mcast_mask_A = cy ? 0x000C : 0x0003;   // row pair {0,1} / {2,3}
        uint16_t mcast_mask_B = cx ? 0x000A : 0x0005;   // col pair {0,2} / {1,3}
        // (derive from cluster.block_rank() in general, not hardcoded constants)

        // The real inline-PTX form (verified compiling under sm_90).
        // Constraint letters matter:
        // "r" for 32-bit shared addresses, "l" for the 64-bit tensormap pointer,
        // "h" for the 16-bit multicast mask.
        if (row_leader)
            tma_load_2d_multicast(&sA[0][0][0], &tma_A,
                                  blockIdx.y * 128, 0, &bar[0], mcast_mask_A);
        if (column_leader)
            tma_load_2d_multicast(&sB[0][0][0], &tma_B,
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
