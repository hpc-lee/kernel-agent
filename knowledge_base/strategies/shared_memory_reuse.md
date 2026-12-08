# shared_memory_reuse

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: occupancy (limited by shared memory)

## Principle

Many tiled algorithms use different shared memory buffers in different stages, and the
lifetimes of these buffers do not overlap. If each stage gets its own buffer, total smem usage
is the sum of all stages; if the same memory is reused (playing different roles in different
stages), the smem peak equals only the largest stage's usage, significantly reducing per-block
smem and thereby improving occupancy.

Common reuse approaches:
- **Aliasing**: the same physical smem region is accessed through pointers of different
  types/dimensions in different code sections
- **Cross-stage reuse**: after stage A finishes, stage B directly overwrites the same smem
  region (lifetimes do not overlap)
- **Trade-off in double/multi buffering**: reducing the number of pipeline stages (3->2) saves
  1/3 of the smem but weakens latency hiding; weigh the trade-off

## Applicable Scenarios

- The kernel has multiple compute stages, each using its own shared memory buffer, but the
  lifetimes do not overlap
- Shared memory is the occupancy limiter (NCU `launch__occupancy_limit_shared_mem`)
- The algorithm has a large scratch buffer used only in a small code section
- The number of buffers (pipeline stages) can be moderately reduced without significantly
  hurting performance

## Implementation Notes

1. Analyze the lifetimes (read/write ranges) of all `__shared__` arrays in the kernel
2. Find array pairs whose lifetimes do not overlap at all and plan them as different aliases
   of the same physical memory
3. Use `extern __shared__` to dynamically allocate one large buffer and alias it through
   different pointers
4. For multi-stage algorithms, insert `__syncthreads()` between stages to ensure all writes of
   the previous stage complete before reuse
5. In multi-buffering scenarios, try reducing the stage count (e.g., 4->3) and measure the
   performance impact
6. Mind data types and alignment: when different aliases have different types, the starting
   offset must be aligned to the largest type
7. Verify correctness: ensure reuse does not accidentally overwrite live data

## Code Example

```cuda
// Two stages with disjoint lifetimes share one dynamic shared-memory region.
// Stage 1 stages an input tile and transforms it; stage 2 reuses the same
// bytes as reduction scratch. Peak smem = max(stage) = 256 floats = 1 KB,
// instead of 2 KB if each stage owned its own buffer.
constexpr int kBlock = 256;

__global__ void transform_then_reduce(const float* __restrict__ in,
                                      float* __restrict__ out,
                                      float* __restrict__ block_sums,
                                      int n, float scale)
{
    extern __shared__ float smem[];  // kBlock floats; sized at launch
    const int tid  = threadIdx.x;
    const int base = blockIdx.x * kBlock;

    // ---- Stage 1: smem acts as the input staging buffer ----
    smem[tid] = (base + tid < n) ? in[base + tid] : 0.0f;
    __syncthreads();
    const float y = smem[tid] * scale;   // last read of the stage-1 buffer
    if (base + tid < n) out[base + tid] = y;
    __syncthreads();                     // stage-1 reads finished everywhere

    // ---- Stage 2: reuse the same region as reduction scratch ----
    smem[tid] = y;                       // safe: stage-1 lifetimes have ended
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = smem[0];
}

// Host launch: transform_then_reduce<<<grid, kBlock, kBlock * sizeof(float)>>>
//   (in, out, block_sums, n, scale);
```

## Caveats

- Reuse requires that lifetimes do not overlap at all, with proper synchronization between
  stages (`__syncthreads()` or barriers)
- With aliasing, data written through one pointer is the same data read through another
  pointer; be careful not to misread
- Reducing the stage count in multi-stage pipelines weakens memory latency hiding; measure to
  decide
- If the arrays have different types (e.g., int vs. float4), watch the alignment of the start
  address
- Code readability suffers; add detailed comments explaining the reuse relationships between
  stages
- If shared memory is not the current bottleneck, keep the code clear instead of forcing reuse

## Runtime Pitfalls

- **Stage aliasing without a barrier** — reusing the same smem region in stage B without `__syncthreads()` after stage A's last read lets one warp overwrite data another still reads, producing nondeterministic results. Fix/check: barrier both after the last read and before the first write of each reused region.
- **Alias overlaps live data** — the example's stage 3 writes `s_output` through the same address as `s_input` while `compute_result` still reads `s_input`, so threads observe partially overwritten inputs and results vary with scheduling. Fix/check: size the region to hold both buffers or restructure the stage so no live data overlaps the write range.
- **Unaligned reinterpretation of the region** — aliasing the float region through a wider or differently typed pointer at an offset not aligned to that type raises cudaErrorMisalignedAddress (716) on the first vectorized access. Fix/check: align each alias offset to the largest type and put one `__align__` on the extern declaration.
- **Launch smem smaller than the largest stage** — the host passes the stage-1 byte count while a later stage uses more, so shared pointer arithmetic runs past the dynamic region and corrupts other shared state without an API error. Fix/check: launch with the max over all stages and assert the size in debug builds.
- **Fewer pipeline stages weaken latency hiding** — dropping from three stages to two frees smem but removes the buffer that overlapped loads with compute, so DRAM stalls rise and the kernel is slower. Fix/check: measure long-scoreboard stalls and elapsed cycles between stage reductions.

## References

- CUDA C++ Programming Guide §10.2.3 "__shared__"
- CUDA C++ Programming Guide §8.2.3 "Multiprocessor Level" (occupancy calculation)
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- Source anchor: CUDA C++ Programming Guide §10.2.3 "__shared__". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
