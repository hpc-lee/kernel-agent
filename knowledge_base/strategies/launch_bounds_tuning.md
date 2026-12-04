# launch_bounds_tuning

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: occupancy / register pressure

## Principle

`__launch_bounds__` is a CUDA kernel qualifier that tells the compiler the maximum thread block size and the minimum number of blocks per SM for a kernel. The compiler uses this information to adjust its register allocation strategy, balancing register usage against spilling to reach the desired occupancy level.

CUDA C++ Programming Guide §10.38 "Launch Bounds" fully describes its syntax and semantics. CUDA C++ Best Practices Guide §11.1 also discusses the relationship between occupancy and `__launch_bounds__`:

> Per thread resources required by a CUDA kernel might limit the maximum block size in an unwanted way. In order to maintain forward compatibility to future hardware and toolkits and to ensure that at least one thread block can run on an SM, developers should include the single argument __launch_bounds__(maxThreadsPerBlock) which specifies the largest block size that the kernel will be launched with. Failure to do so could lead to "too many resources requested for launch" errors. Providing the two argument version of __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor) can improve performance in some cases.

The two parameters of `__launch_bounds__`:
- `maxThreadsPerBlock` (required): the maximum block size used when launching the kernel. The compiler ensures that launching with this block size will not fail due to insufficient registers.
- `minBlocksPerMultiprocessor` (optional): the desired minimum number of blocks resident per SM. The compiler tries to reduce register usage to meet this target, but success is not guaranteed (if reducing registers would cause excessive spilling).

Tuning goal: find the best balance between occupancy and per-thread performance. Higher occupancy is not always better (the Best Practices Guide states explicitly that "Higher occupancy does not always equate to higher performance"), but low occupancy always hurts the ability to hide latency.

## Applicable Scenarios

- Kernel occupancy is low and should be improved by adjusting register usage
- The compiler allocates far more registers than actually needed, causing unnecessarily low occupancy
- Need to guarantee the kernel can launch at a specific block size (avoid "too many resources requested for launch" errors)
- Register pressure and shared memory pressure need to be traded off jointly (both affect occupancy)
- Targeting maximum performance on a specific architecture, requiring fine-grained tuning

## Implementation Notes

1. **Measure the baseline**: without `__launch_bounds__`, check register usage with `-Xptxas=-v`, and compute the current occupancy with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

2. **Single-argument version (minimal usage)**: at least add `maxThreadsPerBlock` to ensure the kernel can launch at that size. This also helps the compiler optimize register allocation somewhat.

   ```cuda
   __global__ void __launch_bounds__(256)
   my_kernel(float* out, const float* in, int N) { ... }
   ```

3. **Two-argument version (performance tuning)**: specify `minBlocksPerMultiprocessor` to guide the compiler toward lower register usage so more blocks can run concurrently.

   ```cuda
   // Aim for at least 8 blocks per SM (256 threads/block → 2048 threads/SM = 64 warps)
   __global__ void __launch_bounds__(256, 8)
   tuned_kernel(float* out, const float* in, int N) { ... }
   ```

4. **Tuning procedure**:
   1. Start without bounds; record the register count and performance
   2. Gradually increase `minBlocksPerMultiprocessor` (e.g., 4 → 6 → 8 → 12 → 16)
   3. After each change, check the register count and local memory usage with `-Xptxas=-v`
   4. Measure actual performance and find the sweet spot
   5. If local memory starts growing significantly (spilling), you have gone too far; back off

5. **Combine with the occupancy API**: use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to compute occupancy for different configurations and pick the best one.

6. **Architecture differences**: register file size and max warps per SM differ across architectures, so the optimal `__launch_bounds__` values differ too. Use the `__CUDA_ARCH__` macro for architecture-specific configurations.

7. **Mutually exclusive with `__maxnreg__`**: `__launch_bounds__` and `__maxnreg__` cannot be used on the same kernel.

## Code Example

```cuda
// Example 1: minimal usage - only maxThreadsPerBlock is specified
// Ensures the kernel can launch with 256 threads/block without "too many resources" errors
__global__ void __launch_bounds__(256)
safe_launch_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in[i] * 2.0f;
    }
}

// Example 2: two arguments - specify the minimum blocks per SM to raise occupancy
// Goal: at least 8 blocks per SM (8 × 128 = 1024 threads/SM = 32 warps)
// The compiler will try to keep registers within 64K / (8 × 128) = 64 regs/thread
__global__ void __launch_bounds__(128, 8)
high_occupancy_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // ... some computation ...
        float v = in[i];
        out[i] = v * v + 1.0f;
    }
}

// Example 3: architecture-specific launch bounds
#if __CUDA_ARCH__ >= 900
    // Hopper (sm_90): 64K registers per SM, up to 64 warps
    #define MY_LAUNCH_BOUNDS __launch_bounds__(256, 8)
#elif __CUDA_ARCH__ >= 800
    // Ampere (sm_80): 64K registers per SM, up to 64 warps
    #define MY_LAUNCH_BOUNDS __launch_bounds__(256, 8)
#elif __CUDA_ARCH__ >= 700
    // Volta (sm_70): 64K registers per SM, up to 64 warps
    #define MY_LAUNCH_BOUNDS __launch_bounds__(256, 6)
#else
    #define MY_LAUNCH_BOUNDS
#endif

__global__ MY_LAUNCH_BOUNDS
void arch_tuned_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = in[i] * 2.0f;
    }
}

// Example 4: compute the optimal configuration on the host (with the occupancy API)
#include <cuda_runtime.h>
#include <iostream>

void tune_launch_config() {
    int blockSize = 256;
    int numBlocks;

    // Query the occupancy of the current kernel
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocks, my_kernel, blockSize, 0  // 0 = dynamic shared memory
    );

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    int activeWarps = numBlocks * blockSize / prop.warpSize;
    int maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
    float occupancy = (float)activeWarps / maxWarps * 100.0f;

    std::cout << "Occupancy: " << occupancy << "% ("
              << numBlocks << " blocks/SM, "
              << activeWarps << " active warps)" << std::endl;

    // Decide whether adjustments are needed based on occupancy
    if (occupancy < 50.0f) {
        std::cout << "Low occupancy! Consider:" << std::endl;
        std::cout << "  - Reducing register usage" << std::endl;
        std::cout << "  - Using __launch_bounds__ with minBlocks" << std::endl;
        std::cout << "  - Reducing block size" << std::endl;
    }
}

// Example 5: find the optimal block size
void find_optimal_block_size() {
    int bestBlockSize = 256;
    float bestOccupancy = 0.0f;

    // Test common block sizes
    int sizes[] = {32, 64, 128, 256, 512, 1024};
    for (int bs : sizes) {
        int numBlocks;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &numBlocks, my_kernel, bs, 0
        );
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        float occ = (float)(numBlocks * bs) / prop.maxThreadsPerMultiProcessor * 100.0f;
        if (occ > bestOccupancy) {
            bestOccupancy = occ;
            bestBlockSize = bs;
        }
    }
    std::cout << "Best block size: " << bestBlockSize
              << " (occupancy: " << bestOccupancy << "%)" << std::endl;
}
```

## Caveats

- `minBlocksPerMultiprocessor` in `__launch_bounds__` is only a hint, not a hard guarantee. The compiler may not satisfy it when the spilling risk is too high
- Pushing occupancy too hard can cause more register spilling and actually reduce performance. The sweet spot is usually "just before spilling begins"
- The CUDA C++ Best Practices Guide states explicitly: "Higher occupancy does not always equate to higher performance-there is a point above which additional occupancy does not improve performance"
- `__launch_bounds__` and `__maxnreg__` are mutually exclusive and cannot be used together
- The optimal `__launch_bounds__` values differ per architecture and must be tuned for each target
- `maxThreadsPerBlock` must be >= the block size actually used at launch, otherwise the launch may fail
- `__launch_bounds__` affects only the kernel it qualifies, not other kernels
- For compute-intensive kernels, slightly lower occupancy with more registers (less spilling) may outperform high occupancy with heavy spilling
- For memory-bandwidth-bound kernels, occupancy matters more (enough warps are needed to hide memory latency); favor higher occupancy in this case

## Runtime Pitfalls

- **Launching above the declared maxThreadsPerBlock** — the compiler allocated registers assuming the declared bound, so a larger block needs more registers than the SM has and the launch fails with `cudaErrorLaunchOutOfResources` (701). Fix/check: set the bound to the largest block any call site uses, or assert the block size against the bound before every launch.
- **`minBlocksPerMultiprocessor` pushing registers into local memory** — an aggressive residency target forces the compiler below the register count the hot loop needs, so the kernel spills and runs slower than the unbounded build. Fix/check: raise the target gradually, watch `-Xptxas=-v` local bytes, and stop before spilling starts.
- **Treating the residency hint as guaranteed** — the compiler may decline the minimum when meeting it would spill badly, so grid math that assumes that residency overshoots and leaves a partial wave with no error. Fix/check: query `cudaOccupancyMaxActiveBlocksPerMultiprocessor` after compilation and size the grid from the measured value.
- **Architecture macro picks the wrong bound for the running GPU** — `__CUDA_ARCH__` branches are compiled per target, so a binary built only for an older architecture runs its fallback or JIT-compiled PTX on a newer GPU and the tuned bound never applies. Fix/check: build for the exact target architecture and verify the applied bound from the compiled resource usage.
- **Bounds tuned on a compute-bound kernel reused on a bandwidth-bound one** — the low-register, high-occupancy setting that helped the compute kernel leaves the wrong residency for the memory-latency-bound kernel, which slows down with no error. Fix/check: tune each kernel separately and re-run the occupancy sweep after changing the kernel body.
- **Bounds set on a kernel with heavy shared memory** — register-based residency targets are unreachable because shared memory caps blocks per SM first, so the compiler trades registers for an occupancy it cannot achieve and spilling costs performance. Fix/check: compute residency with the real dynamic shared memory in the occupancy API and set the bound to the achievable value.

## References

- CUDA C++ Programming Guide §10.38 "Launch Bounds" (`__launch_bounds__` syntax, semantics, and usage)
- CUDA C++ Best Practices Guide §11.1 "Occupancy" (the occupancy concept and its relationship to performance)
- CUDA C++ Best Practices Guide §11.1.1 "Calculating Occupancy" (how to calculate occupancy)
- CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator" (using the occupancy API)
- CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread" (`__maxnreg__` as an alternative)
