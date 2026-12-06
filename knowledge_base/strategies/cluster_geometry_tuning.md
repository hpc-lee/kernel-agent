# cluster_geometry_tuning

## Overview
- Target architecture: sm_90+ (Thread Block Clusters)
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

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/cluster_launch.hpp` — `ClusterLauncher` (line 81), `ClusterLaunchParams` (line 319), and `launch_kernel_on_cluster` (line 364) show how the grid and cluster shape reach the launch.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/cluster_launch.hpp#L81
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — selects `ClusterShape = Shape<_4,_2,_1>` (line 111) and exposes the CTA rasterization knobs.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L111
- `examples/73_blackwell_gemm_preferred_cluster/blackwell_gemm_preferred_cluster.cu` — preferred and fallback cluster shapes chosen at launch time.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/73_blackwell_gemm_preferred_cluster/blackwell_gemm_preferred_cluster.cu

This technique requires Hopper (sm_90+) hardware. The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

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

## References

- CUDA C++ Programming Guide §5.2.1 "Thread Block Clusters"
- CUDA C++ Programming Guide §12.2.4 "Cluster Launch Control for Thread Block Clusters"
- PTX ISA §11.7 "Cluster Dimension Directives" (`.reqnctapercluster`, `.explicitcluster`, `.maxclusterrank`)
- CUDA Runtime API: `cudaOccupancyMaxPotentialClusterSize`, `cudaOccupancyMaxActiveClusters`
- Source anchor: CUDA C++ Programming Guide §5.2.1 "Thread Block Clusters". CUTLASS/CuTe implements the corresponding structure in `include/cute/arch/cluster_sm90.hpp`.
