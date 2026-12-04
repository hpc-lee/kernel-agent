# cluster_coordination

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): cooperative_groups -> thread_block_cluster
- Target architecture: sm_90
- Bottleneck type: insufficient parallelism (single-CTA work cannot fill the GPU; cluster cooperation is required)

## Principle
`thread_block_cluster` provides the hardware substrate: blocks launched with `__cluster_dims__` (or the cluster launch attribute) are guaranteed co-resident on one GPC, giving the cluster Distributed Shared Memory (DSMEM) — every block can address the shared memory of every other block in the cluster — and cluster-scope synchronization. `cooperative_groups` provides the programming interface for that substrate: the two member documents cross-reference each other — thread_block_cluster.md's Implementation Notes say to "use cluster-level barriers or `cluster_group.sync()` (Cooperative Groups)", and cooperative_groups.md lists `cluster_group` (sm_90+) as one of its group abstractions, with the caveat that it "is only supported on sm_90+ and requires enabling Thread Block Clusters". The handoff between the members is the `cluster_group` handle: `cg::cluster_group cluster = cg::this_cluster()` names the co-scheduled blocks, `cluster.sync()` replaces per-block `__syncthreads()` chains with one cluster-wide barrier, and `cluster.map_shared_rank(...)` / `cluster.map_shared_rank_*` translate a peer block's rank into a pointer into its DSMEM so blocks can exchange halo data without a global-memory round trip. The combination's purpose is coordination where single-block parallelism is insufficient: grid-wide phases (e.g., iterative solvers) that would need kernel relaunches or cooperative launches with grid sync instead complete inside one cluster-resident kernel.

CUTLASS's cluster primitives are in `include/cute/arch/cluster_sm90.hpp` (cluster launch, `cluster_sync`, SMEM rank mapping) and cluster-aware scheduling in `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp`.

## Applicable Scenarios
- an sm_90+ kernel whose per-CTA work is too small to fill the SMs
- CTAs must share distributed shared memory or multicast TMA loads
- the grid can be launched as clusters without exceeding the cluster-size limit
- the algorithm needs inter-CTA synchronization

## Code Example
```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// [thread_block_cluster] two CTAs form a cluster and exchange a halo via DSMEM.
__global__ void __cluster_dims__(2, 1, 1) cluster_halo(float* out,
                                                       const float* in,
                                                       int n) {
    // [cooperative_groups] cluster handle, rank, and cluster-wide barrier.
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int rank = cluster.block_rank();
    extern __shared__ float smem[];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    smem[threadIdx.x] = (i < n) ? in[i] : 0.f;
    cluster.sync();

    // [thread_block_cluster] read the neighbor's shared memory directly.
    int peer = (rank + 1) % cluster.num_blocks();
    float* peer_smem = cluster.map_shared_rank(smem, peer);
    float halo = peer_smem[threadIdx.x];

    if (i < n) out[i] = smem[threadIdx.x] + halo;
}
```

## References
- CUTLASS `include/cute/arch/cluster_sm90.hpp` (cluster launch and cluster-wide barriers)
- CUTLASS `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` (cluster-aware tile scheduling)
- Member strategy docs: strategies/cooperative_groups.md, strategies/thread_block_cluster.md
