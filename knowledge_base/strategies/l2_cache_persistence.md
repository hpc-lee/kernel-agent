# l2_cache_persistence

## Overview
- Target architecture: all
- Bottleneck type: memory bandwidth / L2 cache hit rate

## Principle

The GPU's L2 cache is the last on-chip cache shared by all SMs (40 MB on A100, 50 MB on H100,
50 MB on H200). For data sets that are accessed repeatedly across multiple kernels / iterations,
**keeping the data in L2 without eviction** can significantly reduce DRAM traffic.

**L2 cache persistence** uses CUDA APIs and hints to "anchor" specific data in the L2 cache,
giving it higher priority so it is less likely to be replaced. The main mechanisms are:

1. **`cudaMemAdvise`**: sets memory access attributes, e.g.:
   - `cudaMemAdviseSetReadMostly`: marks the data as mostly read, influencing cache policy
   - `cudaMemAdviseSetPreferredLocation`: specifies the preferred location of the data
   - `cudaMemAdviseSetAccessedBy`: marks the data as being accessed by a specific GPU

2. **L2 persistent cache (Persistent L2, sm_80+)**:
   - Query the available size via `cudaDeviceProp::persistingL2CacheMaxSize`
   - Configure the L2 access policy window with `cudaStreamSetAttribute` + `cudaStreamAttributeAccessPolicyWindow`
   - An address range in global memory can be "pinned" in L2 to reduce eviction

3. **`__ldg` / `const __restrict__`**: hint the compiler that the data is read-only,
   using the read-only data cache path (also called the texture cache / read-only cache)

## Applicable Scenarios

- Data set size close to or smaller than the L2 cache capacity, and used across many iterations
- Multiple consecutive kernels access the same data set, and the data should stay resident in L2
- Obvious "hot data" (a small portion of the data accessed at high frequency), e.g.:
  - Neural network weights / biases
  - Lookup tables
  - Coefficient matrices in iterative algorithms
- The kernel is already well optimized for L1 / shared memory, but L2 misses are still high
- Repeated loop iterations executing the same computation (e.g., training steps, multi-frame video processing)

## Implementation Notes

1. **Check L2 persistence support and size** — the relevant device properties are
   `l2CacheSize` (total L2), `persistingL2CacheMaxSize` (max set-aside), and
   `accessPolicyMaxWindowSize` (max window size):

   ```cuda
   cudaDeviceProp prop;
   cudaGetDeviceProperties(&prop, 0);
   // set-aside up to 3/4 of L2 or the max allowed, whichever is smaller
   // cast BOTH args: min(size_t, int) is an ambiguous overload under nvcc
   size_t size = min((size_t)(prop.l2CacheSize * 0.75),
                     (size_t)prop.persistingL2CacheMaxSize);
   ```

   Note the device properties do not report the CURRENT set-aside — query it with
   `cudaDeviceGetLimit(&cur, cudaLimitPersistingL2CacheSize)`, not from the device properties.

2. **Set aside the persisting L2 region (required, sm_80+)** — without this step the
   set-aside defaults to a small value (9 MB on H800 whose L2 is ~50 MB) and the access
   policy window has almost nothing to work with:

   ```cuda
   cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size);
   ```

   Note: in MIG mode the set-aside is disabled; under MPS it can only be set at MPS server
   start via the control variable `CUDA_MPS_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT`.

3. **Set memory advise hints**:
   ```cuda
   cudaMemAdvise(weights, size, cudaMemAdviseSetReadMostly, 0);
   cudaMemAdvise(weights, size, cudaMemAdviseSetAccessedBy, 0);
   ```

4. **Configure the L2 access policy window (sm_80+)**:
   - The attribute is passed as a `cudaStreamAttrValue` (CUDA 12+ signature):
     `cudaStreamSetAttribute(..., cudaStreamAttributeAccessPolicyWindow, &stream_attribute)`
   - `hitRatio < 1.0` makes the hardware randomly select that fraction of the window's
     accesses as persisting — use it to avoid thrashing when the window is larger than
     the set-aside, or when several windows compete for the same set-aside

5. **Use the read-only cache path**:
   - `const float* __restrict__` pointers
   - or the `__ldg(&data[i])` intrinsic (older architectures)

6. **Reset when done** — persisting lines outlive their use and shrink the L2 available to
   later kernels. Either set the window's `hitProp` to `cudaAccessPropertyNormal`, or call
   `cudaCtxResetPersistingL2Cache()`; relying on automatic reset is discouraged
   (undetermined timing).

7. **Verify the L2 hit rate**:
   - `ncu --metrics lts__t_sector_hit_rate.pct` to inspect the L2 hit rate
   - Compare the L2 hit rate before and after the optimization

## Code Example

```cuda
// Example 1: mark weights as read-mostly with cudaMemAdvise + boost L2 retention priority
// Suitable for weight matrices reused across neural network inference / training
#include <cuda_runtime.h>

void optimize_weights_for_l2(float* weights, size_t weight_size) {
    // Mark as "read-mostly" - the cache replacement policy favors retaining read-only data
    cudaMemAdvise(weights, weight_size, cudaMemAdviseSetReadMostly, 0);

    // Mark as accessed by the current device - helps the runtime optimize data placement
    cudaMemAdvise(weights, weight_size, cudaMemAdviseSetAccessedBy, 0);
}

// Example 2: L2 persistent access policy window (sm_80+)
// Per the CUDA C++ Programming Guide §6.2.3: set aside the persisting region
// FIRST, then attach the access policy window to the stream.
void setup_persistent_l2_window(cudaStream_t stream, void* base_ptr, size_t size) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // 1. Set aside up to 3/4 of L2 (or the max allowed) for persisting accesses.
    // Without this, the set-aside defaults to a small fraction of L2.
    size_t set_aside = min((size_t)(prop.l2CacheSize * 0.75),
                           (size_t)prop.persistingL2CacheMaxSize);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside);

    // 2. The window size must not exceed accessPolicyMaxWindowSize.
    size_t window_size = min(size, (size_t)prop.accessPolicyMaxWindowSize);

    // 3. Attach the policy window to the stream (cudaStreamAttrValue, CUDA 12+).
    cudaStreamAttrValue stream_attribute;
    stream_attribute.accessPolicyWindow.base_ptr  = base_ptr;
    stream_attribute.accessPolicyWindow.num_bytes = window_size;
    stream_attribute.accessPolicyWindow.hitRatio  = 1.0f;   // fraction receiving hitProp (random selection)
    stream_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;   // keep resident in the set-aside
    stream_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;    // do not retain on a miss

    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
}

// When the persistent phase is over, free the L2 for normal accesses:
void teardown_persistent_l2(cudaStream_t stream) {
    cudaStreamAttrValue stream_attribute;
    stream_attribute.accessPolicyWindow.num_bytes = 0;   // window size 0 disables it
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
    cudaCtxResetPersistingL2Cache();   // drop lingering persisting lines
}

// Example 3: read-only data path in the kernel (const __restrict__)
// Hints the compiler to use the read-only cache (read-only data cache / texture cache),
// an L1-level read-only cache separate from the normal L1, reducing pollution
__global__ void kernel_with_const_restrict(float* out,
                                           const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // A and B are both loaded through the read-only cache path
        // The read-only cache has its own L1 space and is not polluted by normal writes
        out[tid] = A[tid] * B[tid];
    }
}

// Example 4: explicit __ldg intrinsic (older architectures, or when the compiler
// does not apply the optimization automatically)
__global__ void kernel_with_ldg(float* out, const float* data, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // Explicitly load through the read-only cache
        float val = __ldg(&data[tid]);
        out[tid] = val * 2.0f;
    }
}
```

## Caveats

- **L2 persistence capacity is limited**: the A100 has only ~40 MB of L2; the persistent portion
  usually occupies only part of it (query via `persistingL2CacheMaxSize`; typically a fraction of the total L2)
- The persistent window is a **system-wide resource**; contention from multiple applications can reduce the actual benefit
- `cudaMemAdvise` is only a hint, not a guarantee - the driver may ignore these hints
- **Ineffective when the data is much larger than L2**: if the data set exceeds L2 capacity,
  persistence cannot keep all of the data resident
- `const __restrict__` requires the pointers to be truly non-aliased,
  otherwise it causes correctness problems
- **Written data cannot go through the read-only cache**: only read-only data can use `__ldg` / the read-only path
- To debug the L2 hit rate, use the NCU metrics `lts__t_sector_hit_rate.pct` (all accesses) and
  `lts__t_sector_op_read_hit_rate.pct` (reads) to measure hit-rate changes precisely
- **Remember the set-aside step**: the access policy window alone does almost nothing if
  `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` was not called first — the
  window only controls WHICH accesses are marked persisting, not HOW MUCH L2 they may occupy.
- **hitRatio semantics**: with `hitRatio < 1.0` the hardware randomly selects that fraction
  of the window's accesses to be persisting; use it to avoid thrashing when the window is
  larger than the set-aside or when multiple windows compete.

## Runtime Pitfalls

- **Access window larger than the supported maximum** — setting `num_bytes` beyond `cudaDeviceProp.accessPolicyMaxWindowSize` makes `cudaStreamSetAttribute` return `cudaErrorInvalidValue` (1), so no window is installed. Fix/check: clamp the window to the device maximum and check the API return value.
- **Persisting set-aside never configured** — the persisting property has no effect unless `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` reserves the set-aside, so the window is a silent no-op and the hit rate stays at baseline. Fix/check: reserve the set-aside once at initialization, using `prop.persistingL2CacheMaxSize` as the upper bound.
- **Window larger than the set-aside** — persisting lines evict one another and can thrash, so the hit rate falls below the un-hinted baseline with no error. Fix/check: keep the window within the reserved set-aside, lower `hitRatio` when the working set is larger, and verify with the NCU L2 hit-rate metrics.
- **Persisting window left installed for later kernels** — the stream attribute applies to every subsequent launch on that stream, so a buffer used once keeps occupying the set-aside and evicts the real hot data, slowing unrelated kernels. Fix/check: reset the window after the phase that needs it and call the context-level reset for the persisting lines.
- **`cudaMemAdvise` applied to plain device memory** — the advice calls target managed allocations, so applying them to a `cudaMalloc` pointer returns `cudaErrorInvalidValue` (1) and the intended residency hint never takes effect. Fix/check: use the stream access-policy window for device memory and reserve `cudaMemAdvise` for managed allocations.
- **`__restrict__` or `__ldg` on aliased or written data** — promising no aliasing lets the compiler reorder loads across stores, and reading a buffer through the read-only path after the kernel wrote it returns stale values; output is silently wrong. Fix/check: drop these annotations for buffers that may alias or are written in the same kernel, and run an in-place test.

## References

- CUDA C++ Programming Guide §6.2.3 "Device Memory L2 Access Management" (§6.2.3.1 "L2 Cache Set-Aside for Persisting Accesses", §6.2.3.2 "L2 Policy for Persisting Accesses")
- CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function" and §10.11 "Load Functions Using Cache Hints"
- CUDA C++ Programming Guide §24 "Unified Memory Programming" (`cudaMemAdvise`)
- CUDA Runtime API: `cudaMemAdvise`, `cudaStreamSetAttribute`, `cudaAccessPolicyWindow`
- NVIDIA Ampere Architecture Whitepaper: "L2 Cache Enhancements"
- CUDA C++ Best Practices Guide §10.2.2 "L2 Cache" (§10.2.2.1 "L2 Cache Access Window", §10.2.2.2 "Tuning the Access Window Hit-Ratio")
- Source anchor: CUDA C++ Programming Guide §6.2.3 "Device Memory L2 Access Management".
