# grid_size_optimization

## Overview
- Target architecture: all
- Bottleneck type: parallelism / occupancy
- Expected gain: medium (10%-60%)

## Principle

CUDA kernel performance depends heavily on the choice of grid size (number of blocks) and block size (number of threads per block). If there are too few blocks, some SMs have no work and GPU utilization drops; if there are too many blocks but each block is too small, scheduling and synchronization overhead grows.

A good grid configuration should satisfy:
- Total number of blocks >= number of SMs (every SM gets at least one block)
- Multiple resident blocks per SM (to hide latency via occupancy)
- Block size is a multiple of the warp size (32), avoiding wasted tail warps
- Block size is large enough to make full use of shared memory and register resources

CUDA provides occupancy calculator APIs (e.g. `cudaOccupancyMaxPotentialBlockSize`) to compute the optimal configuration automatically.

## Applicable Scenarios

- Grid/block sizes were chosen arbitrarily and not tuned for the specific kernel
- NCU reports low Achieved Occupancy
- Small-data kernels whose grid is too small to cover all SMs
- Kernel performance fluctuates strongly across input sizes

## Implementation Notes

1. Block size selection:
   - Must be a multiple of 32 (the warp size)
   - Typically 128, 256, 512, or 1024
   - Choose smaller sizes under register pressure; larger sizes for shared-memory-heavy kernels
2. Grid size selection:
   - At least SM count x resident blocks per SM (typically 8-16)
   - When there is enough data, use a grid-stride loop so the grid can stay optimal while remaining correct
3. Use the occupancy API for automatic computation:
   - `cudaOccupancyMaxPotentialBlockSize`: block size that achieves maximum occupancy
   - `cudaOccupancyMaxActiveBlocksPerMultiprocessor`: active block count for a given block size
4. Dynamic selection: adjust at runtime based on input size and device properties

## Code Example

```cuda
// Approach 1: use the occupancy API to pick the optimal block size automatically
int get_optimal_block_size(void* kernel, int dynamic_smem = 0) {
    int min_grid_size, block_size;
    cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size, &block_size,
        kernel, dynamic_smem, 0);
    return block_size;
}

// Approach 2: grid-stride loop keeps any grid size correct
__global__ void my_kernel(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) {
        // process data[i]
        data[i] *= 2.0f;
    }
}

// Host side: compute the optimal launch configuration
void launch_my_kernel(float* data, int N) {
    int sm_count;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);

    int block_size = get_optimal_block_size((void*)my_kernel);
    // Number of resident blocks per SM
    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, my_kernel, block_size, 0);

    // Make the grid large enough to fill the SMs, while adapting to the data size
    int min_grid = sm_count * blocks_per_sm;
    int grid_size = max(min_grid, (N + block_size - 1) / block_size);

    my_kernel<<<grid_size, block_size>>>(data, N);
}
```

## Caveats

- Higher occupancy is not always better: extremely high occupancy can leave too few registers per thread and hurt performance instead
- For memory-bandwidth-bound kernels, moderate occupancy (about 50%) is usually enough to hide latency
- 1024 is the upper limit for block size (architecture-dependent; see the compute capability specifications)
- Heavy dynamic shared memory usage can lower the effective block size limit
- The optimal configuration must be validated by measurement: occupancy projections are only theoretical
- With cluster launches (sm_90+), cluster dimension optimization also matters

## References

- CUDA C++ Programming Guide §5.2 "Thread Hierarchy"
- CUDA C++ Programming Guide §20.2 "Features and Technical Specifications"
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- CUDA Runtime API: `cudaOccupancyMaxPotentialBlockSize`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
