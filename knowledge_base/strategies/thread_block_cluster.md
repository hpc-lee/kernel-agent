# thread_block_cluster

## Overview
- Target architecture: sm_90+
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

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- Sync: cluster_sync() for cluster-wide phases; cluster launch requires the attribute at launch time; the atom choice is unchanged.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// 2x2 cluster stencil kernel that exchanges boundary data via DSMEM
__global__ void __cluster_dims__(2, 2, 1) stencil_cluster(
    float* out, const float* in, int N, int M) {
    __shared__ float tile[TILE_SIZE][TILE_SIZE];

    // Get the cluster dimensions and this block's rank within the cluster
    dim3 cluster_rank = {
        (unsigned)blockIdx.x % 2,
        (unsigned)blockIdx.y % 2,
        0
    };

    // Load the tile into shared memory...
    load_tile(tile, in, N, M);
    __syncthreads();

    // Access the neighboring block's shared memory via DSMEM (right neighbor)
    if (cluster_rank.x < 1) {   // this is the left-side block
        // Get the base address of the right neighbor block's shared memory
        extern __shared__ float smem[];
        float* neighbor_smem = nullptr;   // obtained via the cluster API
        // ... use the neighbor's halo data
    }

    // Cluster-level synchronization
    __syncthreads();      // within this block
    // cluster_group.sync()  // whole cluster

    // Compute and write back...
}

// Host side: configure the cluster with cudaLaunchKernelEx
void launch_stencil_cluster(float* d_out, const float* d_in, int N, int M) {
    // Set the cluster attribute
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 2;
    attr[0].val.clusterDim.z = 1;

    cudaLaunchConfig_t config = {};
    config.gridDim  = dim3((N + TILE_SIZE - 1) / TILE_SIZE,
                           (M + TILE_SIZE - 1) / TILE_SIZE);
    config.blockDim = dim3(TILE_SIZE, TILE_SIZE);
    config.attrs    = attr;
    config.numAttrs = 1;

    void* args[] = {&d_out, &d_in, &N, &M};
    cudaLaunchKernelEx(&config, stencil_cluster, args);
}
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
- A GroupNorm cluster kernel shows the full pattern:
  `cg::this_cluster()` + `cluster.block_rank()`, publish -> `cluster.sync()` ->
  `cluster.map_shared_rank(&partial, r)` peer reads through Distributed Shared Memory. Four
  blocks each reduce a chunk of one normalization group, exchange partials, and all compute
  identical global statistics without a second kernel or atomics. Its host side is the
  simplest launch form: `__cluster_dims__(4,1,1)` on the kernel plus a plain `<<<>>>` launch
  with a grid that is a multiple of the cluster size — no `cudaLaunchKernelEx` when the
  shape is compile-time fixed.

## Runtime Pitfalls

- **Grid not divisible by the cluster shape** — a kernel with `__cluster_dims__(2,2,1)` launched over a grid whose x or y extent is not a multiple of the cluster dimension fails at launch with cudaErrorInvalidConfiguration (9). Fix/check: round gridDim up to a multiple of the cluster dims and mask the extra blocks.
- **Cluster larger than the portable limit** — clusters above 8 blocks need the non-portable opt-in and hardware support; without them the launch returns cudaErrorInvalidValue (1). Fix/check: query `cudaOccupancyMaxPotentialClusterSize` and set `cudaFuncAttributeNonPortableClusterSizeAllowed` only when the device reports support.
- **DSMEM accessed through an unmapped address** — using a raw `__shared__` address or a null placeholder for a neighbor block instead of `cluster.map_shared_rank(...)` addresses invalid memory and faults with cudaErrorIllegalAddress (700). Fix/check: map every remote pointer through the cluster API and bounds-check the rank.
- **Missing cluster-wide synchronization** — `__syncthreads()` orders only within the block; reading a neighbor's DSMEM after writing local smem without `cluster.sync()` sees stale data and produces nondeterministic results. Fix/check: cluster sync between the local write and the remote read, and before exit.
- **Cluster barrier reached by only part of the cluster** — an early return in some blocks or a barrier inside a divergent branch leaves peers waiting for blocks that never arrive, hanging the kernel until cudaErrorLaunchTimeout (702). Fix/check: guarantee all blocks execute the cluster sync the same number of times and keep it outside conditionals.
- **Cluster cannot be co-resident** — a block whose shared memory or register footprint prevents the whole cluster from fitting on one GPC makes the launch fail with cudaErrorLaunchOutOfResources (701). Fix/check: size per-block resources so cluster size x per-block usage fits, verified with `cudaOccupancyMaxPotentialClusterSize`.
