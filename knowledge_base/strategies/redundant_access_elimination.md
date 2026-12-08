# redundant_access_elimination

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth (repeated reads of the same data)

## Principle

In many kernels, the same block of global memory data is read repeatedly, and these repeated
reads are unnecessary — the data could have been cached, shared, or read only once. Common
redundant access patterns:

1. **Loop-invariant loads**: reading a global variable/array element inside a loop that does
   not change outside the loop
2. **Redundant reads across threads**: multiple threads in the same warp/block reading the
   same address (e.g., broadcasting a scalar parameter)
3. **Repeated indexed access**: the same array element loaded multiple times at different
   positions without an intervening write
4. **Reloading computed intermediates**: values that could live in registers are written to
   local memory and read back (implicit redundancy caused by register spilling)

Redundant Access Elimination aims to identify and remove these unnecessary global memory
reads so that each needed datum is read from global memory only once.

Main techniques:
- **Register caching**: load invariant values into registers and reuse the registers instead
  of re-reading global memory
- **Intra-warp sharing**: one thread loads, then broadcasts via `__shfl_sync` to other threads
- **Read-only cache path**: for read-only data use `__ldg` / `const __restrict__` to take the
  read-only data cache path, improving L1-level hit rates
- **Loop-invariant hoisting**: move invariant loads inside loops to outside the loop
- **Shared memory staging**: data read by multiple threads within a block is loaded into
  shared memory once

## Applicable Scenarios

- NCU shows DRAM read traffic far exceeding the algorithmically necessary minimum
- Kernels re-read constant parameters or global scalars inside loops
- The same address is repeatedly read by multiple threads (broadcast access pattern)
- Array indices have duplicates (e.g., gather operations with repeated index values)
- Register spilling causes local memory traffic (increased local load/store)
- Pointer aliasing prevents the compiler from optimizing repeated reads (missing `__restrict__`)

## Implementation Notes

1. **Add `const __restrict__`**:
   - Lets the compiler know pointers do not alias, so repeated reads can be safely merged
   - This is the simplest, lowest-cost optimization — try it first

2. **Use the read-only cache (`__ldg`)**:
   - For read-only data, explicitly use `__ldg()` to take the read-only cache path
   - Available on sm_35+ (read-only/texture path of the L1 cache)
   - For read-only data with spatial locality, hit rates are significantly higher than for
     ordinary global loads

3. **Loop-invariant load hoisting**:
   - Identify global reads inside loops whose value does not change
   - Load them into local variables (registers) before the loop and use the locals inside
   - The compiler may do this automatically under `__restrict__`, but complex cases need
     manual rewriting

4. **Intra-warp broadcast loads**:
   - When all 32 threads of a warp read the same address, have one thread read and broadcast
     to the other 31 via `__shfl_sync`
   - Reduces 32 global reads to 1 read + 31 shuffles
   - Shuffle latency is extremely low (about 1 cycle), so the gain is significant

5. **Block-level shared memory caching**:
   - Data needed by all threads in a block (common parameters, lookup tables) is loaded into
     shared memory by one thread; other threads read from smem
   - Suitable for larger data volumes (more than warp broadcast covers) shared within a block

6. **Eliminate register spilling**:
   - Reduce register pressure so values do not spill to local memory
   - Methods: shrink live ranges, minimize variable scopes, use `__launch_bounds__`, etc.

7. **Deduplicate index arrays**:
   - For gather-like operations, if indices have many duplicates, sort and deduplicate first,
     then distribute the results (weigh dedup overhead against bandwidth savings)

## Code Example

```cuda
// ========== 1. const __restrict__ lets the compiler eliminate repeated reads ==========
// Before: A and B may alias, so the compiler must re-read memory every time
__global__ void bad_kernel(float* out, float* A, float* B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 0; k < 10; k++) {
        out[i] += A[i] * B[k];  // A[i] may be re-read every iteration
    }
}

// After: const __restrict__ guarantees no aliasing; the compiler can hoist A[i]
__global__ void good_kernel(float* __restrict__ out,
                            const float* __restrict__ A,
                            const float* __restrict__ B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float ai = A[i];  // explicit hoisting: read only once
    float sum = 0.0f;
    for (int k = 0; k < 10; k++) {
        sum += ai * B[k];
    }
    out[i] = sum;
}

// ========== 2. Warp broadcast read: 1 global read + shuffle ==========
__device__ __forceinline__ float warp_broadcast(float val, int src_lane) {
    return __shfl_sync(0xffffffff, val, src_lane);
}

__global__ void broadcast_param_kernel(float* out, const float* params,
                                       int param_idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;

    // All 32 threads need params[param_idx]; lane 0 reads, others shuffle
    float p;
    if (lane == 0) {
        p = params[param_idx];  // only 1 global read
    }
    p = __shfl_sync(0xffffffff, p, 0);  // broadcast to all threads in the warp

    if (i < n) {
        out[i] = out[i] * p;
    }
}

// ========== 3. __ldg read-only cache ==========
__global__ void read_only_kernel(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Explicitly take the read-only cache path, more efficient for read-only
        // data with spatial locality
        float val = __ldg(in + i);
        out[i] = val * 2.0f;
    }
}
// Note: under const __restrict__ pointers, the compiler usually uses the read-only
// cache automatically. __ldg is for scenarios needing explicit control.

// ========== 4. Shared memory cache for block-level common parameters ==========
__global__ void shared_param_kernel(float* out, const float* lookup_table,
                                    int table_size, int n) {
    __shared__ float s_table[64];  // lookup table shared within the block

    int tid = threadIdx.x;
    // Cooperatively load the lookup table into shared memory (once per block)
    if (tid < 64 && tid < table_size) {
        s_table[tid] = lookup_table[tid];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + tid;
    if (i < n) {
        // Look up in shared memory instead of global memory every time
        int idx = (int)out[i] % table_size;
        out[i] += s_table[idx];
    }
}
```

## Caveats

- **Correctness**: eliminating repeated reads requires that the data does not change between
  the two reads. If there are write aliases (pointers may point to the same memory), neither
  the compiler nor manual optimization can safely remove redundant reads. Use
  `const __restrict__` to state this explicitly to the compiler
- **Compiler optimization level**: modern compilers (nvcc) already do a lot of redundancy
  elimination under `__restrict__` and optimization levels. Check SASS to confirm duplicated
  load instructions really exist before optimizing manually
- **Conditions for warp broadcast**: only applies when all threads in the warp need the same
  value. Not applicable when each thread reads a different value
- **__ldg and cache policy**: `__ldg` takes the read-only cache path, but the read-only cache
  has limited capacity (usually shared with L1/texture cache). Hit rates drop when the data
  is too large
- **Shared memory cache trade-off**: caching in smem costs extra smem space and
  `__syncthreads()` overhead. Only worth it when the data is repeatedly accessed by many
  threads in the block
- **Register pressure**: caching more values in registers increases register pressure and may
  lower occupancy. Balance bandwidth savings against occupancy
- **Locality vs. redundancy**: redundant-access elimination and cache optimization (tiling,
  cache blocking) share the same goal but operate at different levels. Redundancy elimination
  removes reads that are not needed at all; cache optimization makes needed reads faster.
  Prefer redundancy elimination first
- **Working with the profiler**: compare NCU's `dram__bytes_read.sum` against the algorithm's
  theoretical minimum read traffic to estimate the redundancy ratio

## Runtime Pitfalls

- **Missing barrier after the lookup-table load** — The shared table is filled by a subset of threads and read by everyone; without `__syncthreads()` after the fill, other warps read uninitialized slots and the output is garbage. Fix/check: keep the barrier between the cooperative fill and the first lookup.
- **Shared table indexed beyond its allocation** — A table sized for the hard-coded block load but indexed with `% table_size` reads out of the shared array whenever `table_size` is larger, returning garbage or raising cudaErrorIllegalAddress (700). Fix/check: size the shared array to the runtime table size or clamp the modulus, and assert the bound at launch.
- **Full-mask shuffle in a partial warp** — `__shfl_sync(0xffffffff, ...)` with a block size below 32, or after divergence, names lanes that do not participate, which is undefined and can hang or deliver garbage in the broadcast. Fix/check: launch full warps, call the shuffle at a reconverged point, and use a mask that matches the participating lanes.
- **Hoisting a load that is actually written** — Caching `A[i]` in a register before a loop is wrong if another pointer, thread, or block writes that element during the loop, because the cached value goes stale and the result silently diverges. Fix/check: hoist only under a proven no-write guarantee (`const __restrict__`) and re-read where aliasing is possible.
- **Hoisting a volatile or atomic read** — Moving a polled flag or atomic counter load out of the spin loop caches the value, so the loop never observes the update and spins until cudaErrorLaunchTimeout (702). Fix/check: keep volatile and atomic loads inside the loop and use `__nanosleep` between polls.
- **Register caching causing spills** — Caching many invariant values raises register pressure enough to spill other values to local memory, adding more traffic than the eliminated reads saved. Fix/check: check `-Xptxas=-v` for spills and cache only values whose reuse pays for the register.

## References

- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device"
- CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function"
- PTX ISA: `ld.global.nc` instruction (read-only cache)
- NVIDIA Developer Blog: "CUDA Pro Tip: Load Data Faster with the Read-Only Data Cache"
- The CUDA Handbook, Chapter 6 "Memory"
- Source anchor: CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
