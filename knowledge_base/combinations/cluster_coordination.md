# cluster_coordination

## Overview
- Members (in application order): cooperative_groups -> thread_block_cluster
- Target architecture: sm_90+
- Bottleneck type: insufficient parallelism (single-CTA work cannot fill the GPU; cluster cooperation is required)

## Principle
`thread_block_cluster` provides the hardware substrate: blocks launched with `__cluster_dims__` (or the cluster launch attribute) are guaranteed co-resident on one GPC, giving the cluster Distributed Shared Memory (DSMEM) — every block can address the shared memory of every other block in the cluster — and cluster-scope synchronization. `cooperative_groups` provides the programming interface for that substrate: the two member documents cross-reference each other — thread_block_cluster.md's Implementation Notes say to "use cluster-level barriers or `cluster_group.sync()` (Cooperative Groups)", and cooperative_groups.md lists `cluster_group` (sm_90+) as one of its group abstractions, with the caveat that it "is only supported on sm_90+ and requires enabling Thread Block Clusters". The handoff between the members is the `cluster_group` handle: `cg::cluster_group cluster = cg::this_cluster()` names the co-scheduled blocks, `cluster.sync()` replaces per-block `__syncthreads()` chains with one cluster-wide barrier, and `cluster.map_shared_rank(...)` / `cluster.map_shared_rank_*` translate a peer block's rank into a pointer into its DSMEM so blocks can exchange halo data without a global-memory round trip. The combination's purpose is coordination where single-block parallelism is insufficient: grid-wide phases (e.g., iterative solvers) that would need kernel relaunches or cooperative launches with grid sync instead complete inside one cluster-resident kernel.

Cluster primitives include cluster launch, `cluster_sync`, and shared-memory rank mapping; cluster-aware scheduling assigns output tiles per cluster.

## Applicable Scenarios
- an sm_90+ kernel whose per-CTA work is too small to fill the SMs
- CTAs must share distributed shared memory or multicast TMA loads
- the grid can be launched as clusters without exceeding the cluster-size limit
- the algorithm needs inter-CTA synchronization

## Implementation Notes


## Code Example

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// 4x2x1 cluster, co-resident in one GPC.
__global__ void __cluster_dims__(4, 2, 1) cluster_kernel(float* out) {
    extern __shared__ float smem[];
    cg::cluster_group cluster = cg::this_cluster();

    smem[threadIdx.x] = (float)threadIdx.x;
    cluster.sync();                       // cluster-wide barrier

    // Address a peer block's shared memory (DSMEM) by rank.
    int peer = (cluster.block_rank() + 1) % cluster.num_blocks();
    float* peer_smem = cluster.map_shared_rank(smem, peer);
    out[blockIdx.x * blockDim.x + threadIdx.x] = peer_smem[threadIdx.x];

    cluster.sync();                       // keep the cluster alive until reads finish
}
```

This technique requires Hopper (sm_90+) hardware. The current deployment targets sm_86, which does not support it; the snippet is illustrative only.
