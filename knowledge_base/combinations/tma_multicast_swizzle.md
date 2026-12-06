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

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cute/arch/copy_sm90_tma.hpp` — `SM90_TMA_LOAD_MULTICAST_2D` (line 655) takes the multicast mask; `SM90_TMA_LOAD_2D` (line 103) is the non-multicast form.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/arch/copy_sm90_tma.hpp#L655
- `include/cute/atom/copy_traits_sm90_tma.hpp` — `TmaSwizzle` (line 51) and `to_CUtensorMapSwizzle` (line 1046) encode the swizzle.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/atom/copy_traits_sm90_tma.hpp#L1046
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — a `Shape<_4,_2,_1>` cluster (line 111) exercises multicast within the cluster.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L111

This technique requires Hopper (sm_90+) hardware. The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## References
- CUTLASS reference: `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` (multicast mask construction over `Layout<ClusterShape>`, SM90_TMA_LOAD_MULTICAST)
- Member strategy docs: strategies/thread_block_cluster.md, strategies/tma_async_copy.md, strategies/tma_swizzle_bank_conflicts.md
