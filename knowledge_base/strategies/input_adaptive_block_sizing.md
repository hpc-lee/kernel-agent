# input_adaptive_block_sizing

## Overview
- Target architecture: all
- Bottleneck type: mixed (balance of compute / memory / occupancy)
- Expected gain: medium (10%-40%)

## Principle

Inputs of different sizes have different requirements for the optimal block size:
- For large inputs, large blocks are usually better (better shared memory reuse, lower scheduling overhead)
- For small inputs, small blocks are more appropriate (ensures enough blocks to fill all SMs)
- Memory-bound kernels prefer high occupancy (small blocks, fewer registers/threads)
- Compute-bound kernels prefer more registers per thread (large blocks, higher per-thread efficiency)

Adaptive block sizing dynamically selects the optimal block size and grid configuration
based on the input size, device attributes, and the kernel's resource usage,
so that the kernel stays close to optimal performance across all scenarios.

In practice it combines the occupancy API with heuristic rules, computing the best configuration before launching the kernel.

## Applicable Scenarios

- The kernel must handle inputs of widely varying sizes (small to large)
- Performance varies significantly with input size (poor utilization for small inputs)
- Kernel resource usage changes with template parameters (e.g., different tile sizes)
- Deployment on multiple GPUs requires automatic adaptation to the hardware

## Implementation Notes

1. Use the CUDA occupancy API to query theoretical optimums:
   - `cudaOccupancyMaxPotentialBlockSize`: block size achieving the highest occupancy
   - `cudaOccupancyMaxActiveBlocksPerMultiprocessor`: number of active blocks for a given block size
2. Adjust for input size:
   - Small inputs: choose a smaller block size so the grid is large enough to fill the SMs
   - Large inputs: choose a larger block size to improve shared memory efficiency
3. Enforce a minimum grid size: `min_grid = sm_count * blocks_per_sm`
4. For very small inputs: use a grid-stride loop to guarantee correctness
5. Build a configuration table: precompute the best configuration for common sizes, look it up at runtime
6. When using dynamic shared memory, size the smem according to the block size

## Code Example

```cuda
struct LaunchConfig {
    int block_size;
    int grid_size;
};

// Compute the launch configuration adaptively
LaunchConfig adaptive_launch_config(
    void* kernel,
    int total_work,        // total work (number of elements)
    int dynamic_smem = 0,  // dynamic shared memory
    int min_block = 64,    // minimum block size
    int max_block = 1024   // maximum block size
) {
    int sm_count;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);

    // Candidate block sizes (multiples of 32)
    int candidates[] = {64, 128, 256, 512, 1024};
    int num_candidates = 5;

    int best_block = 256;
    int best_blocks_per_sm = 0;
    float best_score = -1.0f;

    for (int i = 0; i < num_candidates; i++) {
        int bs = candidates[i];
        if (bs < min_block || bs > max_block) continue;

        int blocks_per_sm;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, kernel, bs, dynamic_smem);

        if (blocks_per_sm == 0) continue;

        // Compute the grid size (grid-stride loop, so at least fill the SMs)
        int min_grid = sm_count * blocks_per_sm;
        int grid_size = max(min_grid, (total_work + bs - 1) / bs);

        // Score based on occupancy; for small inputs, a large enough grid matters more
        float occupancy = (float)(blocks_per_sm * bs) / 2048.0f; // assume max 2048 threads/SM
        float score = occupancy;

        if (score > best_score) {
            best_score = score;
            best_block = bs;
            best_blocks_per_sm = blocks_per_sm;
        }
    }

    int grid_size = max(sm_count * best_blocks_per_sm,
                        (total_work + best_block - 1) / best_block);

    return {best_block, grid_size};
}

// Usage example
void launch_my_kernel(float* data, int N) {
    auto cfg = adaptive_launch_config((void*)my_kernel, N);
    my_kernel<<<cfg.grid_size, cfg.block_size>>>(data, N);
}
```

## Caveats

- The occupancy API is only a theoretical prediction; actual performance must be validated by benchmarking
- Computing the launch configuration has runtime overhead; it suits long-running or large kernels; cache the configuration for very short kernels
- The dynamic shared memory size affects the number of resident blocks per SM and must be considered together
- The optimal configuration differs by architecture; autotune on the target hardware
- For multi-dimensional grids (2D/3D), the block size ratio across dimensions must be adjusted
- For templated kernels, part of the configuration can be fixed at compile time to reduce runtime computation

## References

- CUDA C++ Programming Guide §20 "Compute Capabilities" (resource specifications per architecture)
- CUDA Runtime API: `cudaOccupancyMaxPotentialBlockSize`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics"
