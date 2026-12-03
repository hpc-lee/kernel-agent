# cluster_coordination

## Composition
- Members (in application order): cooperative_groups -> thread_block_cluster
- Target architectures: sm_90
- Confidence: high

## How They Fit Together

`thread_block_cluster` provides the hardware substrate: blocks launched with `__cluster_dims__` (or the cluster launch attribute) are guaranteed co-resident on one GPC, giving the cluster Distributed Shared Memory (DSMEM) — every block can address the shared memory of every other block in the cluster — and cluster-scope synchronization. `cooperative_groups` provides the programming interface for that substrate: the two member documents cross-reference each other — thread_block_cluster.md's Implementation Notes say to "use cluster-level barriers or `cluster_group.sync()` (Cooperative Groups)", and cooperative_groups.md lists `cluster_group` (sm_90+) as one of its group abstractions, with the caveat that it "is only supported on sm_90+ and requires enabling Thread Block Clusters". The handoff between the members is the `cluster_group` handle: `cg::cluster_group cluster = cg::this_cluster()` names the co-scheduled blocks, `cluster.sync()` replaces per-block `__syncthreads()` chains with one cluster-wide barrier, and `cluster.map_shared_rank(...)` / `cluster.map_shared_rank_*` translate a peer block's rank into a pointer into its DSMEM so blocks can exchange halo data without a global-memory round trip. The combination's purpose is coordination where single-block parallelism is insufficient: grid-wide phases (e.g., iterative solvers) that would need kernel relaunches or cooperative launches with grid sync instead complete inside one cluster-resident kernel.

## Skeleton Code

```cuda
// Cluster-level coordination via cooperative_groups cluster_group (sm_90).
// Members: thread_block_cluster (co-residency, DSMEM),
//          cooperative_groups (cluster_group handle, cluster.sync()).

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define TILE 64

// thread_block_cluster: 2x2 cluster, co-scheduled on one GPC
__global__ void __cluster_dims__(2, 2, 1) stencil_cluster(
    float* out, const float* in, int M, int N) {

    // cooperative_groups: obtain the cluster handle and this block's rank
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int cluster_rank = cluster.block_rank();   // 0..3
    unsigned int cluster_dim_x = cluster.dim_rank().x;  // 2

    __shared__ float tile[TILE][TILE];
    __shared__ float halo_right[TILE];                  // received via DSMEM

    // Coalesced global load of this block's tile (no cross-block dependency)
    load_tile(tile, in, M, N);
    __syncthreads();                                    // block-local visibility

    // DSMEM exchange: read the right neighbor's left column through the
    // cluster (thread_block_cluster) -- no global memory round trip
    int right = cluster_rank + 1;
    if (cluster.map_rank_shared_memory(right) != nullptr) {   // neighbor exists
        float* neighbor_smem = cluster.map_shared_rank(right, ...);
        halo_right[...] = neighbor_smem[...];           // distributed shared memory read
    }

    // cooperative_groups: one cluster-wide barrier instead of per-block syncs
    cluster.sync();                                     // cluster_group::sync()

    // Compute with the halo data, write out
    compute_stencil(out, tile, halo_right, M, N);
    // No grid-wide sync needed: the kernel exits when all cluster blocks finish
}
```

## Source
- Combination defined in optimization_database.json (insufficient_parallelism, "cluster_coordination"), source: cooperative_groups.md + thread_block_cluster.md (mutual references)
- Member strategy documents: strategies/cooperative_groups.md, strategies/thread_block_cluster.md
