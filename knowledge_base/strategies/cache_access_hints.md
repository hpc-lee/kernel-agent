# cache_access_hints

## Overview
- Target architecture: sm_70+ (Volta and later; some features available on sm_35+)
- Applicable SM: all
- Bottleneck type: memory bandwidth / cache efficiency (L1/L2 hit rate, cache pollution)

## Principle

The GPU cache hierarchy (L1/L2) uses LRU (Least Recently Used) or similar replacement policies by default.
For certain access patterns, however, the default policy is not optimal:

- **Streaming access (data touched only once)**: should not occupy cache space, otherwise it "pollutes" the
  cache and evicts useful data that will be reused later
- **Read-only data**: can use the read-only data cache path without polluting the general-purpose L1
- **Persistent data (accessed repeatedly)**: should be preferentially retained in L2

**Cache access hints** tell the hardware and compiler, via compiler directives, intrinsics, PTX modifiers,
or the CUDA Runtime API, how a given memory access is expected to behave, so that the hardware can adopt
a more suitable caching strategy.

Main hint mechanisms:
1. **`__ldg()` / `const __restrict__`**: read-only data cache path
2. **PTX cache operation modifiers**: `.ca` (cache-all) / `.cg` (cache-global, bypass L1) /
   `.cs` (cache-streaming) / `.lu` (last-use, hint that the data is no longer needed) / `.cv` (don't cache,
   fetch again), plus `.nc` (non-coherent) on `ld.global.nc`
3. **`cudaMemAdvise`**: set memory-region property hints (read-mostly, preferred location, etc.)
4. **L2 access policy windows**: sm_80+; set the caching policy for an address range
5. **`prefetch` / `mem_advise`**: hint that data will be accessed soon, load it ahead of time

## Applicable Scenarios

- Some data is known to be "single-use" (streamed through) and need not be cached
- Some data is known to be accessed repeatedly and should be preferentially kept in cache
- L1/L2 hit rates are low and cannot be improved by algorithm-level reordering (e.g., blocking)
- Multiple different access patterns coexist in one kernel and the default policy cannot satisfy all of them
- High-performance kernel tuning stage where fine-grained control of cache behavior is needed

## Implementation Notes

1. **Identify the access pattern**:
   - **Streaming**: data accessed only once → use `.cg` / `.cs` to bypass L1 and reduce pollution
   - **Read-only**: data is only read → use `__ldg` / the read-only cache
   - **Reuse**: data accessed many times → use `.ca` (default) or an L2 persistence window
   - **Last use**: this is known to be the final access → use `.lu` to hint the data can be discarded
2. **Use inline PTX or intrinsics**:
   - For simple cases use `__ldg`
   - When fine-grained control is needed, use inline PTX with explicit cache operators
3. **Use `cudaMemAdvise` to set memory properties**:
   - Suitable for large memory regions used across multiple kernels
4. **Tune with NCU metrics**:
   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`
   - `lts__t_sector_op_read_hit_rate.pct`
   - Compare hit rates and performance under different hints

## Code Example

```cuda
// Example 1: bypass the L1 cache (streaming data, L2 only)
// Suitable for large arrays accessed only once; avoids polluting L1
// Implemented with inline PTX .cg (cache-global: cached in L2 only, bypassing L1)
__device__ __forceinline__ float load_streaming(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];"
                 : "=f"(val)
                 : "l"(ptr));
    return val;
}

__global__ void streaming_kernel(float* out, const float* in, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // in is streaming data, accessed once; bypass L1 to avoid pollution
        float val = load_streaming(&in[tid]);
        out[tid] = val * 2.0f;
    }
}

// Example 2: read-only cache (__ldg) mixed with streaming loads
// Two kinds of data in one kernel: weights (read-only, accessed repeatedly)
// and input (streaming, single-use)
__global__ void mixed_access_kernel(float* out,
                                    const float* __restrict__ weights,  // read-only cache path
                                    const float* input,                 // streaming, bypass L1
                                    int N, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float w = weights[k];   // read-only cache path; weights accessed repeatedly
            float x;                // streaming load for input
            asm volatile("ld.global.cg.f32 %0, [%1];"
                         : "=f"(x)
                         : "l"(&input[tid * K + k]));
            sum += w * x;
        }
        out[tid] = sum;
    }
}

// Example 3: set memory-region properties with cudaMemAdvise
// For configuring the caching strategy of large regions from the host
#include <cuda_runtime.h>

void setup_memory_hints(float* streaming_data, size_t stream_size,
                        float* persistent_data, size_t persist_size) {
    // Mark streaming data: the hint tells the driver this data is streamed
    // through and need not be retained long.
    // Note: cudaMemAdvise has no direct "streaming" option; it mainly
    // affects placement in multi-GPU / UVA scenarios (read-mostly, etc.)

    // Mark persistent data as read-mostly -> caching policy tends to retain it
    cudaMemAdvise(persistent_data, persist_size,
                  cudaMemAdviseSetReadMostly, 0);

    // Mark it as accessed by the current device -> optimize data placement
    cudaMemAdvise(persistent_data, persist_size,
                  cudaMemAdviseSetAccessedBy, 0);
}

// Example 4: Prefetch hint -- move data to closer memory ahead of time
// Most useful on heterogeneous systems (multi-GPU / CPU+GPU)
void prefetch_data(float* data, size_t size, int device, cudaStream_t stream) {
    // Hint: the data will be accessed by the specified device; migrate it early.
    // Current signature (CUDA 12+): (devPtr, count, cudaMemLocation, flags, stream)
    cudaMemLocation loc = {cudaMemLocationTypeDevice, device};
    cudaMemPrefetchAsync(data, size, loc, 0, stream);
}

// Example 5: .cv load -- fetch from memory again, do not cache
// For scenarios requiring strong coherence (e.g., cross-block communication, debugging)
__device__ __forceinline__ float load_volatile(const float* ptr) {
    float val;
    asm volatile("ld.global.cv.f32 %0, [%1];"   // cv = don't cache, fetch again
                 : "=f"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

// Example 6: overview of the PTX cache operators (conceptual)
// The <op> in ld.global.<op>.f32 can be:
//   .ca - cache at all levels (default, L1+L2)
//   .cg - cache global (bypass L1, L2 only)
//   .cs - cache streaming (stream through L2, evicted first)
//   .lu - last use (hint that this is the final access; data may be discarded)
//   .cv - don't cache, fetch again (strong coherence)
//   .nc - non-coherent (read-only data cache path; valid only on ld.global.nc)
//
// Note: the supported operators vary slightly by architecture; see the PTX ISA spec
```

## Caveats

- Cache hints are **hints**, not guarantees — the hardware may ignore them
- Cache behavior differs across architectures:
  - sm_70+ L1 configuration is more flexible (L1 can be partitioned against shared memory)
  - On some older architectures the global L1 is read-only; stores do not go through L1
- **Do not overuse**: the default policy is already good in most cases; use hints only when cache
  pollution or hit-rate problems are clearly identified
- Inline PTX has **portability risk**: behavior may differ across architectures and CUDA versions
- `.cv` (volatile) significantly reduces performance; use it only when memory coherence is actually required
- **Prefer algorithm-level optimizations** (cache blocking, loop reordering, etc.); hints are just polish
  and cannot replace fundamental algorithm design
- Always validate hint effects through **actual performance measurement** — intuition can be wrong

## Runtime Pitfalls

- **Streaming hint on reused data** — applying .cg/.cs to a buffer the kernel actually reuses evicts it from L1, raising DRAM traffic and slowing the kernel with no error. Fix/check: confirm single-use before hinting and compare L1/L2 hit rates and DRAM bytes.
- **__ldg/__restrict__ on written or aliased memory** — marking a buffer const __restrict__ that the kernel or an overlapping pointer writes lets the compiler cache/reorder through the read-only path, returning stale data. Fix/check: remove __ldg/__restrict__ from any written or aliased buffer and test overlapping in/out.
- **Coherence load missing a memory clobber** — an inline-PTX .cv flag load without volatile/memory clobber is hoisted out of the spin loop by the compiler, so the flag never appears to change. Fix/check: keep volatile and the memory clobber on coherence-critical asm and verify the loop terminates.
- **Hint API unsupported or misapplied** — cudaMemAdvise/cudaMemPrefetchAsync on non-managed or non-UVA memory, and L2 policy windows on pre-sm_80 devices, fail with cudaErrorInvalidValue (1) or cudaErrorNotSupported (801); an ignored status leaves the policy unapplied. Fix/check: gate on device attributes and check every return code.
- **ld.global PTX on a non-global address** — passing a shared/local pointer through the inline `l` constraint to `ld.global` performs a global-space access on a non-global address, faulting with cudaErrorIllegalAddress (700). Fix/check: restrict PTX cache operators to known-global pointers and use __ldg for generic ones.
- **.cv used broadly** — forcing every load to refetch from memory serializes the loop and erases cache benefits. Fix/check: reserve .cv for genuine coherence needs and measure against plain loads.

## References

- PTX ISA §9.7.9.1 "Cache Operators" (`.ca`, `.cg`, `.cs`, `.lu`, `.cv`, `.nc`)
- CUDA C++ Programming Guide §6.2.3 "Device Memory L2 Access Management" (L2 cache)
- CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function" (`__ldg`)
- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (L1/L2 caching of global loads)
- CUDA Runtime API: `cudaMemAdvise`, `cudaMemPrefetchAsync`
- NVIDIA Volta Architecture Whitepaper (L1 / L2 cache architecture)
- NVIDIA Ampere Architecture Whitepaper (L2 persistence, etc.)
- Source anchor: PTX ISA §9.7.9.1 "Cache Operators". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/arch/memory.h`.
