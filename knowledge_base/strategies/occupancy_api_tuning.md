# occupancy_api_tuning

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: occupancy (jointly limited by registers / shared memory / block size)

## Principle

Kernel occupancy is limited by three factors jointly: registers per thread × threads per block,
shared memory per block, and the maximum number of blocks per SM. The strictest of the three
determines how many blocks can actually be resident. Different block sizes (e.g., 128/256/512/1024)
and dynamic shared memory configurations produce different occupancy curves, and there is an
optimal combination.

CUDA provides the Occupancy Calculator API, which at run time quickly searches the maximum number
of active blocks per SM for different block sizes based on the kernel's actual resource usage,
avoiding manual lookup tables. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns the number
of resident blocks per SM for a given blockSize and dynamic smem size;
`cudaOccupancyMaxPotentialBlockSize` and `cudaOccupancyMaxPotentialBlockSizeVariableSMem`
heuristically search for the block size configuration with the highest occupancy.

## Applicable Scenarios

- Not sure of the best block size; want to select the optimum among several configurations automatically
- The kernel's dynamic shared memory size varies with the problem size and must be decided at run time
- Need good occupancy across multiple GPU architectures (A100/H100/B200)
- NCU shows that occupancy is the performance bottleneck, but it is unclear whether registers or smem is the limiter

## Implementation Notes

1. Include `<cuda_runtime.h>` and use the occupancy API family
2. Use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to compute the active block count for a specific block size
3. Use `cudaOccupancyMaxPotentialBlockSize` to automatically search for the block size that maximizes occupancy
4. If the shared memory size varies with the block size (e.g., per-thread smem), use
   `cudaOccupancyMaxPotentialBlockSizeVariableSMem` and pass an smemSize callback function
5. Use the searched optimal block size for the grid/block configuration of the kernel launch
6. Combine with `cudaDeviceProp` to get hardware parameters such as `maxThreadsPerMultiProcessor`
   and convert occupancy to a percentage for verification

## Code Example

```cuda
#include <cuda_runtime.h>
#include <stdio.h>

// Callback: dynamic smem size varies with blockSize
__host__ size_t dynamicSMemSize(int blockSize) {
    // e.g., each thread needs sizeof(float) of shared memory scratch
    return blockSize * sizeof(float);
}

void launch_with_optimal_block_size(void* kernel_func, int N) {
    int blockSize;
    int minGridSize;
    int gridSize;

    // Search for the block size that maximizes occupancy
    // (smem size varies with the block)
    cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        &minGridSize,
        &blockSize,
        (const void*)kernel_func,
        dynamicSMemSize,
        0  // blockSizeLimit: 0 = no limit (use the device's max block size)
    );

    // Compute the actual grid size
    gridSize = (N + blockSize - 1) / blockSize;

    // Print the occupancy of the current configuration
    int activeBlocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &activeBlocks,
        (const void*)kernel_func,
        blockSize,
        dynamicSMemSize(blockSize)
    );

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    // Occupancy = active threads per SM / max threads per SM
    float occupancy = (float)(activeBlocks * blockSize) /
                      (float)prop.maxThreadsPerMultiProcessor * 100.0f;
    printf("blockSize=%d, activeBlocks/SM=%d, occupancy=%.1f%%\n",
           blockSize, activeBlocks, occupancy);

    // Launch the kernel with the optimal configuration
    size_t smem = dynamicSMemSize(blockSize);
    ((void(*)(int))kernel_func)<<<gridSize, blockSize, smem>>>(N);
}
```

## Caveats

- The occupancy API returns a theoretical upper limit; the actual achieved occupancy may be lower
  (instruction scheduling, bank conflicts, and other factors)
- `cudaOccupancyMaxPotentialBlockSize` is a heuristic search, not guaranteed to find the global
  optimum (though usually close)
- High occupancy does not always equal high performance: some kernels run faster at moderate
  occupancy because each thread has more registers available
- The dynamic smem callback must be a host function, and its return value must accurately reflect
  the smem requirement at that block size
- The search results are affected by compiler optimizations (e.g., `-O3`, `--use_fast_math`
  change register usage), so use the same compilation configuration when applying them

## Runtime Pitfalls

- **Unchecked API failure leaves blockSize unset** — If `cudaOccupancyMaxPotentialBlockSizeVariableSMem` fails (bad kernel pointer, unsupported callback), `blockSize` can remain zero and the subsequent launch fails with cudaErrorInvalidConfiguration (9). Fix/check: check every occupancy API return value and fall back to a known-good block size.
- **Dynamic smem disagreement between query and launch** — Passing a different dynamic smem size to the query than to the launch, or launching above the default without opt-in, makes the prediction wrong or fails the launch with cudaErrorInvalidValue (1). Fix/check: pass the identical size to both calls and call `cudaFuncSetAttribute` when it exceeds the default limit.
- **Kernel cast to the wrong signature** — Casting a multi-argument kernel to `void(*)(int)` to launch it leaves the pointer arguments holding garbage, so the kernel writes through a bogus address and raises cudaErrorIllegalAddress (700). Fix/check: launch through the real kernel symbol with its exact signature, or use `cudaLaunchKernel` with a correctly built args array.
- **Zero active blocks used as the grid** — `cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns zero for a configuration that cannot fit (smem too large, block size unsupported), and a grid sized from that count is rejected with cudaErrorInvalidConfiguration (9). Fix/check: treat zero as a failure and clamp the grid to at least one block.
- **Occupancy computed against a hard-coded threads-per-SM** — Using a constant instead of `prop.maxThreadsPerMultiProcessor` mis-scores block sizes on architectures with a different limit and selects a configuration with lower real occupancy; the kernel simply runs slower. Fix/check: query `cudaDevAttrMaxThreadsPerMultiProcessor` for the active device.
- **Theoretical occupancy mistaken for achieved** — The API returns an upper bound; scheduling, bank conflicts, and per-warp imbalance can leave achieved occupancy far lower, so the tuned launch shows no speedup. Fix/check: measure `sm__warps_active.avg.pct_of_peak_sustained_active` in NCU and benchmark instead of trusting the predicted number.

## References

- CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator"
- CUDA Runtime API: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
- CUDA Runtime API: `cudaOccupancyMaxPotentialBlockSize`
- CUDA Runtime API: `cudaOccupancyMaxPotentialBlockSizeVariableSMem`
- CUDA C++ Best Practices Guide §11.1.1 "Calculating Occupancy"
- Source anchor: CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator".
