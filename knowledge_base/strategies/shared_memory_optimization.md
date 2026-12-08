# shared_memory_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: occupancy (limited by shared memory)

## Principle

Each SM has a fixed shared memory capacity (up to 164KB on A100/sm_80, 228KB on H100/sm_90,
and also 228KB on B100/B200/sm_100a). The shared memory used per block determines how many
blocks can reside on an SM at the same time (i.e., occupancy). When shared memory is the
occupancy limiter (NCU shows `launch__occupancy_limit_shared_mem` as the bottleneck), reducing
the smem usage per block directly increases the number of resident blocks, improving warp
scheduling and latency hiding.

Common ways to reduce smem usage: shrink the tile size (smaller data blocks mean smaller smem
buffers), use narrower data types (float->half/int8), trim unnecessary scratch buffers (remove
debug/redundant intermediate caches), and redesign the algorithm so multiple stages share the
same smem block (see shared_memory_reuse).

## Applicable Scenarios

- NCU shows `launch__occupancy_limit_shared_mem` as the primary occupancy limiter
- The current per-block smem lets only 1-2 blocks reside per SM
- The kernel has large shared memory tiles that can be shrunk without significantly hurting
  the algorithm's efficiency
- Bandwidth-bound or latency-bound kernels (higher occupancy hides latency better)

## Implementation Notes

1. Use NCU or the occupancy calculator to confirm shared memory is the occupancy bottleneck
2. Shrink the tile size: e.g., GEMM tile 128x128 -> 64x64 cuts smem to 1/4
3. Use narrower data types: float->half (halves), int32->int8 (quarter)
4. Trim scratch buffers: remove intermediate shared arrays used only for debugging or
   replaceable by registers
5. Reorganize the data layout: remove padding or replace padding with a more compact swizzle
   pattern (also avoiding bank conflicts)
6. Verify after the change: resident block count increases, and the algorithm's compute/memory
   efficiency has not degraded significantly
7. Coordinate with bank conflict optimization: after shrinking the tile, re-evaluate bank conflicts

## Code Example

```cuda
#include <cuda_fp16.h>

// Original: 128x128 tile, 128 KB dynamic smem per block; A100 hosts one block.
constexpr int BM = 128, BN = 128, BK = 128;
__global__ void before_smem(float* out) {
    extern __shared__ float smem[];
    float* sA = smem;                  // BM * BK floats
    float* sB = smem + BM * BK;        // BK * BN floats
    out[threadIdx.x] = sA[0] + sB[0];
}
// Host: cudaFuncSetAttribute(before_smem,
//       cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * BM * BK * sizeof(float));

// Optimized: 64x64 tile with half operands, 8 KB static smem per block.
constexpr int BM2 = 64, BN2 = 64, BK2 = 32;
__global__ void after_smem(float* out) {
    __shared__ half sA[BM2][BK2];      // 64 * 32 * 2B = 4 KB
    __shared__ half sB[BK2][BN2];      // 32 * 64 * 2B = 4 KB
    out[threadIdx.x] = __half2float(sA[0][0]) + __half2float(sB[0][0]);
}

// More aggressive: trim an intermediate buffer used only once.
// Before: __shared__ float scratch[BLOCK];  // debug/intermediate results
// After:  accumulate directly in registers and reduce before writing to global.
```

## Caveats

- Shrinking the tile can reduce the data reuse factor (e.g., smaller GEMM tiles -> more global
  memory accesses); weigh the occupancy gain against the bandwidth increase
- Narrowing types (float->half) affects precision; verify numerical stability
- After reducing shared memory, occupancy may become limited by registers or warps instead;
  re-check whether the bottleneck moved
- Total smem per SM and the allocation granularity differ across architectures: A100 (164KB),
  H100 (228KB), B100/B200 (also 228KB); tune against the deployment architecture
- After cutting padding, check whether bank conflicts get worse

## Runtime Pitfalls

- **Shrunk tile with stale indices** — reducing sA/sB dimensions without updating every loop bound leaves writes past the new extent, silently corrupting the adjacent shared buffer and producing wrong outputs. Fix/check: derive all indices from one tile-constant set and validate with compute-sanitizer memcheck.
- **Narrowed buffer read through a wider type** — after switching a tile from float to half, a reinterpreted pointer that still reads float loads double-width values, giving wrong numbers or cudaErrorMisalignedAddress (716) at an odd element offset. Fix/check: change the declaration and every accessor type together, and keep shared bases aligned to the widest type used.
- **Dynamic smem above the default limit** — converting the shrunken static tile to `extern __shared__` and passing the larger size without opting in fails at launch with cudaErrorInvalidValue (1). Fix/check: `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` for every kernel variant that needs it.
- **Bank conflicts reintroduced by trimming padding** — deleting padding to save shared memory turns a conflict-free access into serialized bank accesses, so the kernel is slower despite more resident blocks. Fix/check: check bank-conflict counters and replace padding with a swizzle instead of removing it.
- **Occupancy limited elsewhere** — cutting smem raises resident blocks only if registers and thread slots allow it; otherwise the SMEM limiter disappears and the same blocks/SM are capped by registers, so there is no speedup. Fix/check: re-read `launch__occupancy_limit_*` after the change and tune the next limiter.
- **Precision regression from narrower tiles** — float-to-half shared tiles round every operand before the MMA and the final result drifts beyond tolerance, even though the kernel completes cleanly. Fix/check: keep FP32 accumulation and compare against the float-tile reference on representative inputs.

## References

- CUDA C++ Programming Guide §8.2.3 "Multiprocessor Level" (occupancy calculation)
- CUDA C++ Programming Guide §20.7.3 "Shared Memory" (Compute Capability 8.x)
- CUDA C++ Programming Guide §20.8.3 "Shared Memory" (Compute Capability 9.0)
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- Nsight Compute Profiling Guide: `launch__occupancy_limit_shared_mem` metric
- Source anchor: CUDA C++ Programming Guide §8.2.3 "Multiprocessor Level". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
