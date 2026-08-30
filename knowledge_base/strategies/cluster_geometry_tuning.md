# cluster_geometry_tuning

## Overview
- Target architecture: sm_90+ (Thread Block Clusters)
- Bottleneck type: parallelism / data locality
- Expected gain: medium (10%-50%)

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

## Code Example

```cuda
// Host side: dynamically select the best cluster configuration
struct ClusterConfig {
    dim3 dims;
    int size;  // total number of blocks
};

ClusterConfig select_best_cluster(int problem_size, int block_size,
                                  void* kernel, int smem_size) {
    ClusterConfig configs[] = {
        {dim3(2, 1, 1), 2},      // 1D x2
        {dim3(4, 1, 1), 4},      // 1D x4
        {dim3(8, 1, 1), 8},      // 1D x8
        {dim3(2, 2, 1), 4},      // 2D 2x2
        {dim3(4, 2, 1), 8},      // 2D 4x2
        {dim3(2, 2, 2), 8},      // 3D 2x2x2
    };

    // Query the largest cluster size the device supports for this launch config
    cudaLaunchConfig_t query_cfg = {};
    query_cfg.gridDim = (problem_size + block_size - 1) / block_size;
    query_cfg.blockDim = block_size;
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

// Launch a kernel with explicit cluster dimensions at runtime
void launch_with_cluster(void* kernel, void** args,
                         dim3 grid, dim3 block,
                         dim3 cluster_dims, int smem = 0) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = cluster_dims;

    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.attrs = &attr;
    config.numAttrs = 1;

    cudaLaunchKernelEx(&config, kernel, args);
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

## References

- CUDA C++ Programming Guide §5.2.1 "Thread Block Clusters"
- CUDA C++ Programming Guide §12.2.4 "Cluster Launch Control for Thread Block Clusters"
- PTX ISA §11.7 "Cluster Dimension Directives" (`.reqnctapercluster`, `.explicitcluster`, `.maxclusterrank`)
- CUDA Runtime API: `cudaOccupancyMaxPotentialClusterSize`, `cudaOccupancyMaxActiveClusters`
