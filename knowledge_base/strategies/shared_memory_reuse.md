# shared_memory_reuse

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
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
// Original: three independent buffers, smem peak = s1 + s2 + s3
__shared__ float s_input[256];   // stage 1: input buffer
__shared__ float s_filter[128];  // stage 2: filter coefficients
__shared__ float s_output[256];  // stage 3: output buffer
// Total smem ~= (256+128+256)*4B = 2.5KB (small here, but the difference is
// significant for large kernels)

// Optimized: reuse one dynamic smem block
__global__ void reuse_smem_kernel(...) {
    extern __shared__ float smem[];

    // Stage 1: load input into smem (used as the input buffer)
    float* s_input = smem;
    s_input[threadIdx.x] = global_input[...];
    __syncthreads();

    // Process the input...
    process_input(s_input);
    __syncthreads();  // ensure all threads finish stage 1

    // Stage 2: load the filter (reuse the first 128 elements of the same smem)
    float* s_filter = smem;  // same address as s_input, directly overwritten
    if (threadIdx.x < 128) {
        s_filter[threadIdx.x] = filter_coeff[threadIdx.x];
    }
    __syncthreads();

    // Stage 3: compute results and stage them (reuse smem as the output buffer)
    float* s_output = smem;  // aliased again
    s_output[threadIdx.x] = compute_result(s_input, s_filter, threadIdx.x);
    __syncthreads();

    // Write back to global
    global_output[...] = s_output[threadIdx.x];
}
// Total smem peak ~= 256 * 4B = 1KB (saves 60%)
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
