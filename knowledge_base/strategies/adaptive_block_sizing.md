# adaptive_block_sizing

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all (occupancy APIs require CUDA 6.5+; cluster-aware sizing requires sm_90+)
- Bottleneck type: hybrid / occupancy (memory-compute balance and grid fill)

## Principle

Block size and grid size jointly decide how much parallelism reaches the machine. For one kernel the resident warps per SM are bounded by the smallest of four limits: threads per SM, registers per thread, shared memory per block, and the maximum blocks per SM. A block size that is optimal for a large problem can leave a small grid with fewer blocks than SMs, while a block size that fills a small grid can waste shared memory and reduce reuse on a large problem.

Adaptive sizing makes the launch configuration a function of the measured device and the kernel's actual resource usage rather than a compile-time constant:

- `cudaOccupancyMaxPotentialBlockSize` returns the block size that maximizes theoretical occupancy and the minimum grid size needed to realize it. It must be called with the exact dynamic shared memory size the kernel will use.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns how many blocks of a chosen shape can be resident on one SM; multiplying by `multiProcessorCount` gives the number of blocks needed for one full wave.
- If the grid is capped to the wave-filling size, the kernel must contain a grid-stride loop; otherwise elements past `grid * block` are never processed.
- On sm_90+, cluster launch adds another constraint: `gridDim` must be divisible by the cluster size, and `cudaOccupancyMaxActiveClusters` accounts for cluster residency.

CUTLASS passes the same device limits through `cutlass::KernelHardwareInfo` (SM count and maximum active clusters) so device-side kernel selection can reject configurations that cannot fill the machine.

## Applicable Scenarios

- One kernel must handle input sizes from much smaller than one wave to many waves.
- NCU shows low achieved occupancy, wave quantization, or SMs idle at the end of the grid.
- The kernel uses dynamic shared memory or template tile sizes whose resource usage changes at runtime.
- A launcher must choose between several kernel instantiations on different GPUs.
- The block shape is currently a hard-coded constant and the workload size varies by orders of magnitude.

## Implementation Notes

1. Query `cudaDeviceProp` once per device and cache `multiProcessorCount`, `maxThreadsPerMultiProcessor`, `sharedMemPerMultiprocessor`, and `regsPerMultiprocessor`.
2. For dynamic shared memory above the 48 KB static limit, call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` before the occupancy query.
3. Call the occupancy API with the real dynamic shared memory size and a block-size limit that is a multiple of 32.
4. Compute the grid as `ceil(work_items / block)` when the kernel indexes one element per thread; cap it at `sm_count * active_blocks` only when the kernel has a grid-stride loop.
5. For cluster launches, round the grid up to a multiple of the cluster size and pass `cudaLaunchAttributeClusterDimension`.
6. Check `cudaGetLastError()` immediately after launch; an invalid configuration is reported at launch time, not at the next synchronization.

## Code Example

```cuda
#include <cuda_runtime.h>
#include <algorithm>

struct LaunchCfg {
    int block;
    int grid;
    size_t smem;
};

template <typename Kernel>
LaunchCfg pick_launch(Kernel kernel, int work_items, size_t dynamic_smem) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);

    if (dynamic_smem > 48 * 1024) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(dynamic_smem));
    }

    int min_grid = 0;
    int block = 0;
    cudaOccupancyMaxPotentialBlockSize(&min_grid, &block, kernel,
                                       dynamic_smem, 0);
    if (block < 32) block = 32;
    block -= block % 32;

    int active_blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, kernel, block, dynamic_smem);
    if (active_blocks < 1) active_blocks = 1;

    int full_wave = prop.multiProcessorCount * active_blocks;
    int grid = (work_items + block - 1) / block;
    // Safe only when the kernel has a grid-stride loop.
    grid = std::min(grid, std::max(full_wave, min_grid));
    grid = std::max(grid, 1);

    return {block, grid, dynamic_smem};
}

// The kernel must use a grid-stride loop when grid may be capped.
__global__ void scale_kernel(float* x, int n, float a) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x) {
        x[i] *= a;
    }
}
```

## Caveats

- The occupancy API reports theoretical residency, not achieved occupancy; memory-bound kernels may gain nothing from more warps.
- Block sizes that are not multiples of 32 create partial warps and waste issue slots.
- Capping the grid without a grid-stride loop silently drops work.
- Querying the occupancy API per launch adds host overhead; cache the result per device and kernel shape.
- Dynamic shared memory changes the resource picture; re-query when the smem size changes.
- Cluster scheduling on sm_90+ is not modeled by the block-level occupancy API.

## Runtime Pitfalls

- **Dynamic shared memory omitted from the occupancy query** — the API assumes zero smem, overestimates active blocks, and the launch fails with `cudaErrorLaunchOutOfResources (701)` or `cudaErrorInvalidConfiguration (9)`. Query with the exact byte count and set `cudaFuncAttributeMaxDynamicSharedMemorySize` first.
- **Grid smaller than the work without a grid-stride loop** — tail elements are never processed and the result is silently wrong. Either keep `grid = ceil(n / block)` or make the kernel grid-stride.
- **Block size not a multiple of the warp size** — the last partial warp wastes lanes; `cudaOccupancyMaxPotentialBlockSize` can return such a value when the limit is odd. Round down to a multiple of 32.
- **Cluster grid not divisible by the cluster size** — launching an sm_90+ cluster kernel with an unrounded grid returns `cudaErrorInvalidValue (1)` or `cudaErrorInvalidConfiguration (9)`. Round `grid` up to the cluster multiple and pass the cluster dimension as a launch attribute.
- **Occupancy query on a different kernel symbol** — a template instantiation or host wrapper passed by mistake yields `cudaErrorInvalidDeviceFunction (98)` or a meaningless block size. Query the exact `__global__` symbol that will be launched.

## References

- CUDA C++ Programming Guide §10.5 "Occupancy" and §10.6 "Launch Bounds"
- CUDA Runtime API: `cudaOccupancyMaxPotentialBlockSize`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxActiveClusters`, `cudaFuncSetAttribute`
- CUTLASS `include/cutlass/kernel_hardware_info.h` (`KernelHardwareInfo`) and `include/cutlass/gemm/device/gemm.h` (`get_grid_shape`)
