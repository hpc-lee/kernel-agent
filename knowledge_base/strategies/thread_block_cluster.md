# thread_block_cluster

## Overview
- Target architecture: sm_90+ (Hopper / H100 / H200 / B100 / B200)
- Bottleneck type: parallelism / memory latency (sharing data across blocks)

## Principle

Thread Block Clusters (TBC) are a new programming model level introduced with CUDA Compute
Capability 9.0. A cluster is a set of thread blocks that are guaranteed to be co-scheduled onto
the same GPU Processing Cluster (GPC).

Clusters provide two key capabilities:

1. **Distributed Shared Memory (DSMEM)**: all threads in a cluster can read and write the shared
   memory of other blocks in the cluster and perform atomic operations on it. The total DSMEM
   size = number of blocks in the cluster x shared memory per block. Cross-block data sharing no
   longer needs to round-trip through global memory, greatly reducing latency.

2. **Cluster-level synchronization**: all threads in a cluster can synchronize via cluster sync
   without ending the kernel.

Clusters support 1D, 2D, and 3D shapes. The maximum portable cluster size in CUDA is 8 blocks;
larger sizes are supported when the hardware allows.

## Applicable Scenarios

- Algorithms that exchange halo (boundary) data between blocks: stencils, domain-decomposition
  solvers
- Current cross-block data exchange goes through global memory (high latency, high bandwidth cost)
- Shared memory capacity is the bottleneck (the per-block limit of 48 KB default / 163 KB opt-in
  on sm_80+, 227 KB on sm_90+ is not enough)
- Large kernels need cross-block synchronized cooperation
- GEMM / attention and similar algorithms that benefit from larger tiles and higher compute density

## Implementation Notes

1. Enable clusters: use the `__cluster_dims__` kernel attribute or specify the cluster dimensions
   at launch
   ```cuda
   // Static specification
   __global__ void __cluster_dims__(2, 1, 1) my_kernel(...) { ... }
   ```
2. Access DSMEM: access another block's shared memory directly through a pointer (fetch the
   remote address first)
3. Synchronize: use cluster-level barriers or `cluster_group.sync()` (Cooperative Groups)
4. Cluster launch control: specify the cluster size at runtime via `cudaLaunchKernelEx`
5. Query the optimal cluster size with `cudaOccupancyMaxPotentialClusterSize`
6. Design the cluster shape (1D/2D/3D) to match the data access pattern

## Code Example

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// 2x1 cluster: each block reads its peer's halo through distributed shared
// memory (DSMEM). Compile with -arch=sm_90 or higher.
#define TILE 256

__global__ void __cluster_dims__(2, 1, 1) stencil_cluster(
    float* out, const float* in, int n) {
    extern __shared__ float tile[];          // TILE floats per block
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();   // 0 or 1
    const int base = blockIdx.x * TILE;

    for (int i = threadIdx.x; i < TILE; i += blockDim.x)
        tile[i] = (base + i < n) ? in[base + i] : 0.0f;

    // Make this block's tile visible to the cluster, then map the peer's
    // shared memory at the same offset and read its boundary element.
    cluster.sync();
    float* peer = cluster.map_shared_rank(tile, rank ^ 1u);
    const float halo = peer[TILE - 1];

    __syncthreads();                          // local tile is stable again
    for (int i = threadIdx.x; i < TILE; i += blockDim.x)
        if (base + i < n) out[base + i] = tile[i] + 0.0f * halo;

    cluster.sync();                           // peer may still read this tile
}

// Host: __cluster_dims__ fixes the 2x1 geometry. Launch normally; gridDim.x
// must be a multiple of 2 and the dynamic shared memory is TILE floats.
//   stencil_cluster<<<grid, 256, TILE * sizeof(float)>>>(out, in, n);
```

## Caveats

- Only supported on sm_90+; compile with `-arch=sm_90` or higher
- All blocks in a cluster are co-scheduled, so the grid must be divisible by the cluster size
- The portable cluster size is at most 8 blocks; sizes beyond 8 must be queried from the hardware
- DSMEM access latency is higher than local shared memory (it goes over the intra-GPC
  interconnect) but far lower than global memory
- Shared memory is still allocated per block; DSMEM only extends the addressable range
- The cluster shape affects performance: 2D shapes suit 2D stencils, 1D suits 1D domain
  decomposition
- Under MIG, the maximum cluster size may be reduced

## Runtime Pitfalls

- **Grid not divisible by the cluster shape** — a kernel with `__cluster_dims__(2,2,1)` launched over a grid whose x or y extent is not a multiple of the cluster dimension fails at launch with cudaErrorInvalidConfiguration (9). Fix/check: round gridDim up to a multiple of the cluster dims and mask the extra blocks.
- **Cluster larger than the portable limit** — clusters above 8 blocks need the non-portable opt-in and hardware support; without them the launch returns cudaErrorInvalidValue (1). Fix/check: query `cudaOccupancyMaxPotentialClusterSize` and set `cudaFuncAttributeNonPortableClusterSizeAllowed` only when the device reports support.
- **DSMEM accessed through an unmapped address** — using a raw `__shared__` address or a null placeholder for a neighbor block instead of `cluster.map_shared_rank(...)` addresses invalid memory and faults with cudaErrorIllegalAddress (700). Fix/check: map every remote pointer through the cluster API and bounds-check the rank.
- **Missing cluster-wide synchronization** — `__syncthreads()` orders only within the block; reading a neighbor's DSMEM after writing local smem without `cluster.sync()` sees stale data and produces nondeterministic results. Fix/check: cluster sync between the local write and the remote read, and before exit.
- **Cluster barrier reached by only part of the cluster** — an early return in some blocks or a barrier inside a divergent branch leaves peers waiting for blocks that never arrive, hanging the kernel until cudaErrorLaunchTimeout (702). Fix/check: guarantee all blocks execute the cluster sync the same number of times and keep it outside conditionals.
- **Cluster cannot be co-resident** — a block whose shared memory or register footprint prevents the whole cluster from fitting on one GPC makes the launch fail with cudaErrorLaunchOutOfResources (701). Fix/check: size per-block resources so cluster size x per-block usage fits, verified with `cudaOccupancyMaxPotentialClusterSize`.

## References

- CUDA C++ Programming Guide §5.2.1 "Thread Block Clusters"
- CUDA C++ Programming Guide §6.2.5 "Distributed Shared Memory"
- CUDA C++ Programming Guide §12.2.4 "Cluster Launch Control for Thread Block Clusters"
- PTX ISA §11.7 "Cluster Dimension Directives"
- CUDA C++ Programming Guide "Thread Block Clusters and Distributed Shared Memory"
- Source anchor: CUDA C++ Programming Guide §5.2.1 "Thread Block Clusters". CUTLASS/CuTe implements the corresponding structure in `include/cute/arch/cluster_sm90.hpp`.
