# cluster_geometry_tuning

## Overview
- Target architecture: sm_90+
- Bottleneck type: parallelism / data locality

## Principle

The geometry (shape) and size of a Thread Block Cluster have a significant impact on performance.
Clusters can be 1D, 2D, or 3D, with a total size from 2 up to 8 (portable) or more (when hardware
supports it). The cluster shape affects:

- **DSMEM access pattern**: 2D stencil-like algorithms map more naturally to 2D clusters, with the
  shortest halo exchange paths
- **GPC alignment**: a cluster must fit entirely within one GPC; the shape affects scheduling efficiency
  and hardware utilization
- **Occupancy**: the larger the cluster, the fewer clusters can reside per GPC at the same time
- **Data reuse**: blocks in a cluster share DSMEM; the shape determines which data can be reused

Typical cluster size choices:
- Small clusters (2-4 blocks): high occupancy, suitable for workloads that do not need much DSMEM
- Large clusters (8 blocks): large DSMEM capacity, suitable for large tiles and high data-reuse algorithms
- 1D clusters: suitable for 1D domain decomposition and sequential processing
- 2D clusters (e.g., 2×2, 4×2): suitable for 2D matrix/image-like algorithms
- 3D clusters (e.g., 2×2×2): suitable for 3D volumetric data and 3D stencils

## Applicable Scenarios

- Already using Thread Block Clusters but without tuning the shape
- Stencil / convolution / attention workloads whose data dimensions can be matched by the cluster shape
- DSMEM capacity or latency is a bottleneck
- Cluster-level synchronization overhead is high
- NCU shows abnormal cluster-related metrics (e.g., insufficient cluster scheduling)

## Implementation Notes

1. **Choose the cluster size**:
   - Start from the smallest usable size (2 blocks) and increase until the performance peak
   - Query the recommended value with `cudaOccupancyMaxPotentialClusterSize` (passing a
     `cudaLaunchConfig_t`; the API fills in the maximum cluster size for that launch config)
2. **Choose the cluster shape**:
   - Match the data dimensions: 2D data → 2D cluster, 3D data → 3D cluster
   - Shapes close to square/cubic in each dimension are usually better (more balanced halo exchange)
3. **Align with GPCs**:
   - Query the hardware GPC count and the number of SMs per GPC, and make sure the cluster size fits
   - The total number of clusters should preferably be a multiple of the GPC count
4. **Dynamic selection**:
   - Choose the optimal cluster configuration at runtime based on the input size and device properties
5. **Validation**:
   - Use NCU cluster-related metrics to verify efficiency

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
// Host side: dynamically select the best cluster configuration
struct ClusterConfig {
    dim3 dims;
    int  size;   // total number of blocks
};

ClusterConfig select_best_cluster(int problem_size, int block_size,
                                  void* kernel, int smem_size) {
    ClusterConfig configs[] = {
        {dim3(2, 1, 1), 2},   // 1D x2
        {dim3(4, 1, 1), 4},   // 1D x4
        {dim3(8, 1, 1), 8},   // 1D x8
        {dim3(2, 2, 1), 4},   // 2D 2x2
        {dim3(4, 2, 1), 8},   // 2D 4x2
        {dim3(2, 2, 2), 8},   // 3D 2x2x2
    };

    // Query the largest cluster size the device supports for this launch config
    cudaLaunchConfig_t query_cfg = {};
    query_cfg.gridDim          = (problem_size + block_size - 1) / block_size;
    query_cfg.blockDim         = block_size;
    query_cfg.dynamicSmemBytes = smem_size;

    int max_potential_size;
    cudaOccupancyMaxPotentialClusterSize(&max_potential_size, kernel, &query_cfg);

    // Return the largest configuration that does not exceed the hardware limit
    ClusterConfig best = configs[0];
    for (auto& cfg : configs) {
        if (cfg.size <= max_potential_size) {
            best = cfg;
        }
    }
    return best;
}

// Launch a kernel with explicit cluster dimensions at runtime.
// NOTE: attr.val.clusterDim is a struct with .x/.y/.z unsigned members
// (assignable from a dim3 member-by-member, but not directly = dim3).
// cudaLaunchKernelEx's template overload takes the kernel FUNCTION plus its
// arguments by value; the void**-args form belongs to the non-template
// cudaLaunchKernel API.
template <typename... Args>
void launch_with_cluster(void (*kernel)(Args...),
                         dim3 grid, dim3 block,
                         dim3 cluster_dims, size_t smem, Args... args) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = cluster_dims.x;
    attr.val.clusterDim.y = cluster_dims.y;
    attr.val.clusterDim.z = cluster_dims.z;

    cudaLaunchConfig_t config = {};
    config.gridDim          = grid;
    config.blockDim         = block;
    config.dynamicSmemBytes = smem;
    config.attrs            = &attr;
    config.numAttrs         = 1;

    cudaLaunchKernelEx(&config, kernel, args...);
}
```

## Caveats

- The portable cluster size limit is 8 blocks; larger sizes require hardware support and are not portable
- The larger the cluster, the lower the occupancy can be — there is a trade-off between DSMEM capacity
  and occupancy
- The grid size must be divisible by each cluster dimension
- The cluster shape affects DSMEM access performance: accessing the shared memory of non-local blocks
  incurs extra latency
- 2D/3D clusters require the grid to have the corresponding dimensions as well
- Under MIG configurations the maximum cluster size may be smaller than on the native hardware;
  query at runtime
- Different algorithms have different sensitivity to the cluster shape; benchmark to verify

## Runtime Pitfalls

- **Grid not divisible by the cluster shape** — a grid extent that is not a multiple of clusterDim makes cudaLaunchKernelEx fail with cudaErrorInvalidValue (1). Fix/check: round the grid up to a multiple of the cluster dimensions and mask excess blocks in the kernel.
- **Cluster barrier skipped by unequal blocks** — boundary blocks that return early before cluster.sync() leave the rest waiting forever; the kernel hangs (watchdog may report cudaErrorLaunchTimeout (702)). Fix/check: every block in the cluster must reach every cluster barrier; guard only the work.
- **DSMEM rank/pointer misuse** — mapping a shared pointer with a rank outside the cluster, or reading a peer's shared memory before cluster.sync(), yields stale data or an invalid access (cudaErrorIllegalAddress (700)). Fix/check: validate rank < cluster size and place the barrier between remote write and remote read.
- **Cluster attribute not applied at launch** — launching with plain <<<>>> (or without cudaLaunchAttributeClusterDimension) runs ordinary blocks, so cluster-rank/size assumptions are invalid and results are wrong. Fix/check: launch through cudaLaunchKernelEx with the attribute set and assert the observed cluster rank/size.
- **Cluster too large for the device or MIG slice** — the chosen shape exceeds the portable size or the slice limit, so the launch is rejected rather than degraded. Fix/check: query cudaOccupancyMaxPotentialClusterSize at runtime and clamp the shape to it.
- **Large cluster reduces resident clusters** — a cluster occupying most of a GPC leaves too few concurrent clusters, so latency hiding drops and the tuned kernel is slower. Fix/check: compare active-cluster metrics and elapsed time across smaller shapes instead of assuming maximal DSMEM reuse wins.
