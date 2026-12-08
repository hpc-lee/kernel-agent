# dynamic_smem_opt_in

## Overview
- Target architecture: sm_70+ (Volta and later)
- Applicable SM: all
- Bottleneck type: capacity (shared memory beyond the 48KB limit)

## Principle

Historically CUDA capped shared memory at 48 KB per block. Starting with Volta (sm_70), NVIDIA
introduced a configurable unified data cache (a single L1 + shared memory pool), so the shared memory
capacity can be adjusted per kernel. Using more than 48 KB of shared memory requires two conditions:

1. **Dynamic shared memory is mandatory** (`extern __shared__`); static arrays cannot exceed 48 KB
2. **Explicit opt-in is required**: call
   `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes)` to declare
   the kernel's maximum dynamic smem usage

Total shared memory capacity per SM (carved out of the unified cache) by architecture:
- sm_70 (Volta): 96 KB (carveout settings of 0/8/16/32/64/96 KB; up to 64 KB per block with opt-in)
- sm_80 (A100): 164 KB (carveout settings of 0/8/16/32/64/100/132/164 KB)
- sm_86 / sm_89: 100 KB (carveout settings of 0/8/16/32/64/100 KB)
- sm_90 (H100): 228 KB (carveout settings of 0/8/16/32/64/100/132/164/196/228 KB)
- sm_100a (B100/B200, CC 10.0): 256 KB unified cache, same carveout settings as sm_90 (up to 228 KB)

In addition, `cudaFuncAttributePreferredSharedMemoryCarveout` sets the preferred L1/smem split
(percentage or enum value): when shared memory demand is high, the hardware reserves more for smem
and less for L1.

## Applicable Scenarios

- The kernel needs more than 48 KB of shared memory per block (large-tile GEMM, large-patch image
  processing, etc.)
- The target architecture is A100 (sm_80), H100 (sm_90), or newer
- The shared memory size must be adjusted dynamically according to the architecture's capability
- The L1/smem split ratio needs to be tuned for a specific workload

## Implementation Notes

1. Use dynamic shared memory in the kernel: `extern __shared__ float buffer[];`
2. Set the opt-in on the host:
   ```c
   cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);
   ```
   This call must complete before the kernel is first launched
3. Optional: set the L1/smem carveout preference:
   ```c
   cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
   // or use the enum: cudaSharedmemCarveoutMaxShared
   ```
4. Pass the actual size at launch: `kernel<<<grid, block, smem_bytes>>>(...);`
5. Note that the maximum per block is 1 KB smaller than the SM's total capacity (reserved for system
   use): e.g., H100 has 228 KB per SM but at most 227 KB per block
6. Query the current architecture's capability with `cudaDeviceProp.sharedMemPerMultiprocessor` and
   `sharedMemPerBlockOptin`
7. Cross-architecture compatibility: fall back to a <=48KB variant on unsupported architectures

## Code Example

```cuda
#include <cuda_runtime.h>

// Kernel using large dynamic shared memory (e.g., a 128x128 float tile = 64 KB)
__global__ void large_tile_gemm(float* C, const float* A, const float* B,
                                 int M, int N, int K) {
    extern __shared__ float smem[];

    const int TM = 128, TN = 128, TK = 16;
    float* sA = smem;                  // TM * TK = 128 * 16 = 2048 floats = 8 KB
    float* sB = smem + TM * TK;        // TK * TN = 16 * 128 = 2048 floats = 8 KB
    // The real algorithm may use larger tiles (e.g., 256x128); smem can then exceed 48 KB

    int row = blockIdx.y * TM + threadIdx.y;
    int col = blockIdx.x * TN + threadIdx.x;
    float acc[8][8] = {0.0f};

    for (int k = 0; k < K; k += TK) {
        // load sA, sB...
        __syncthreads();
        // compute...
        __syncthreads();
    }
    // store...
}

// Host side: opt-in and configure the carveout
void setup_large_tile_gemm(float* C_d, const float* A_d, const float* B_d,
                           int M, int N, int K) {
    const int TM = 128, TN = 128, TK = 16;
    size_t smem_size = (TM * TK + TK * TN) * sizeof(float);
    // = 2048*2*4 = 16384 B = 16 KB (this example is small; real large tiles exceed 48 KB)

    // With a 128x128x64 K tile: sA = 128*64*4 = 32 KB, sB = 64*128*4 = 32 KB -> 64 KB > 48 KB
    size_t large_smem = (128 * 64 + 64 * 128) * sizeof(float);  // 64 KB

    // 1. Explicit opt-in: declare the maximum dynamic smem size
    cudaError_t err = cudaFuncSetAttribute(
        large_tile_gemm,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)large_smem
    );
    if (err != cudaSuccess) {
        // Handle unsupported architectures: fall back to the small-tile variant
        printf("Large smem not supported: %s, using small tile\n",
               cudaGetErrorString(err));
        return;
    }

    // 2. Set the L1/smem carveout preference (more for shared memory)
    cudaFuncSetAttribute(
        large_tile_gemm,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100  // 100% -> cudaSharedmemCarveoutMaxShared
    );

    // 3. Launch
    dim3 block(32, 8);  // 256 threads
    dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
    large_tile_gemm<<<grid, block, large_smem>>>(C_d, A_d, B_d, M, N, K);
}
```

## Caveats

- Shared memory beyond 48 KB must be allocated dynamically; static `__shared__` arrays are size-limited
- `cudaFuncAttributeMaxDynamicSharedMemorySize` sets an upper bound; the value passed at launch must
  not exceed it
- The maximum per block is 1 KB less than the SM's total capacity (reserved for system use); query
  `cudaDeviceProp.sharedMemPerBlockOptin`
- The supported smem capacity steps differ per architecture; a carveout request is rounded up to the
  next supported setting
- A larger smem carveout means less L1 cache, which can hurt workloads that depend on L1
- The per-kernel attribute is global for that kernel; in multi-stream environments be careful that it
  is not modified concurrently

## Runtime Pitfalls

- **Opt-in smaller than the launch request** — setting `cudaFuncAttributeMaxDynamicSharedMemorySize` below the size passed in the launch makes the launch fail with `cudaErrorInvalidValue` (1). Fix/check: set the attribute to the exact maximum the kernel may request and assert every launch stays within it.
- **Opt-in above the per-block maximum** — requesting more than `prop.sharedMemPerBlockOptin` makes `cudaFuncSetAttribute` return `cudaErrorInvalidValue` (1) even though the SM nominally has more memory. Fix/check: clamp the request to `sharedMemPerBlockOptin`, not to `sharedMemPerMultiprocessor`.
- **Attribute set after a launch or on the wrong device** — the large-size opt-in is per kernel and per device, so setting it after the first launch or on device 0 while running on device 1 leaves the launch with the default limit and fails with `cudaErrorInvalidValue` (1). Fix/check: call `cudaSetDevice` and `cudaFuncSetAttribute` during initialization for every device that will run the kernel.
- **Concurrent attribute change during a launch** — another thread reconfiguring the same kernel's attribute or carveout while a launch is pending races with it, producing intermittent launch failures or a stale carveout. Fix/check: set the attributes once during initialization and never mutate them concurrently with launches.
- **Maximum carveout starves L1** — setting the preferred carveout to the maximum reduces L1 capacity for the same kernel's global loads, so a kernel that also relies on L1 slows down with no error. Fix/check: request only the carveout the shared-memory footprint needs and compare L1 hit rate and elapsed time in NCU.
- **Opt-in failure treated as a fatal setup error** — when `cudaFuncSetAttribute` fails on an older architecture the setup function returns early, so the output buffer is never filled and downstream code consumes stale data with no CUDA error. Fix/check: implement the documented small-tile fallback and assert the output was written instead of returning silently.

## References

- CUDA C++ Programming Guide §20.6.4 "Shared Memory" (Compute Capability 7.x, >48KB opt-in)
- CUDA C++ Programming Guide §20.7.3 "Shared Memory" (Compute Capability 8.x)
- CUDA C++ Programming Guide §20.8.3 "Shared Memory" (Compute Capability 9.0)
- CUDA C++ Programming Guide §20.9.3 "Shared Memory" (Compute Capability 10.0)
- CUDA Runtime API: `cudaFuncSetAttribute`
- CUDA Runtime API: `cudaFuncAttributeMaxDynamicSharedMemorySize`
- CUDA Runtime API: `cudaFuncAttributePreferredSharedMemoryCarveout`
- Source anchor: CUDA C++ Programming Guide §20.6.4 "Shared Memory". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/kernel/gemm.h`.
