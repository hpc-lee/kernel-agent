# cp_async_pipelining

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_80+ (cp.async hardware-accelerated instructions)
- Bottleneck type: memory latency / memory bandwidth (global→shared copy path)

## Principle

The traditional global→shared copy path is: global → register → shared. Every byte passes through the
register file, threads cannot continue computing until the data arrives, and memory latency is fully
exposed.

The `cp.async` instruction family introduced with sm_80 supports **direct asynchronous global→shared
copies** that completely bypass the register file:
- The copy is executed by a dedicated hardware engine and does not occupy thread instruction slots
- Combined with `commit_group` / `wait_group`, other work can proceed while waiting for the copies
- With a multi-stage pipeline, the data loading of stage k+1 fully overlaps the compute of stage k,
  effectively hiding hundreds of cycles of global memory latency

For A100/A40 (sm_80/86) and newer architectures, this is an essential technique for high-performance GEMM.

## Applicable Scenarios

- Iterative blocked algorithms (GEMM, convolution, attention) that load one tile from global to shared
  memory per round
- The kernel is currently memory-latency-bound: NCU shows high Memory Latency / low Compute throughput
- Regular access patterns (contiguous 4/8/16-byte accesses per thread)

## Implementation Notes

1. Confirm the target architecture is sm_80+; on sm_70 only the software-emulated version of
   `cuda::memcpy_async` is available
2. Inline PTX approach:
   - `cp.async.ca.shared.global [dst], [src], 16;` — 16-byte copy (sm_80+)
   - 4/8-byte copies use `cp.async.ca.shared.global [dst], [src], 4/8;`
3. `commit_group;` marks the boundary of a group of copies; `wait_group N;` waits until all but the
   "most recent N groups" of copies complete
4. Build a multi-stage pipeline (usually 3-5 stages):
   ```
   load(tile[0])
   for k in range(K_tiles):
       load(tile[k+stages])          # asynchronously load future tiles
       wait_group(stages-1)          # wait until the current tile is ready
       compute(tile[k])              # compute overlaps with loading
   ```
5. Prefer `cuda::pipeline` (from `<cuda/pipeline>`, provided by libcu++),
   which wraps `cp.async` + barrier into a type-safe API

## Code Example

```cuda
// Multi-stage cp.async pipeline GEMM (sm_80+, 16-byte copies)
#include <cuda_pipeline.h>

#define STAGES 3
__shared__ float sA[STAGES][BLK_M][BLK_K];
__shared__ float sB[STAGES][BLK_K][BLK_N];

// Prefetch the first STAGES tiles
#pragma unroll
for (int s = 0; s < STAGES; s++) {
    __pipeline_memcpy_async(&sA[s][0][0], &A_gmem[s * BLK_M * BLK_K],
                            sizeof(float) * BLK_M * BLK_K);
    __pipeline_commit();
}

for (int k = 0; k < K_TILES; k++) {
    // Start the asynchronous load of the next tile
    if (k + STAGES < K_TILES) {
        __pipeline_memcpy_async(&sA[(k + STAGES) % STAGES][0][0],
                                &A_gmem[(k + STAGES) * BLK_M * BLK_K],
                                sizeof(float) * BLK_M * BLK_K);
        __pipeline_commit();
    }
    // Wait until the current tile is ready (the previous STAGES-1 groups may still be in flight)
    __pipeline_wait_prior(STAGES - 1);
    __syncthreads();

    // Compute using sA[k % STAGES] / sB[k % STAGES]...
    mma_compute(sA[k % STAGES], sB[k % STAGES]);
}
```

## Caveats

- Copy sizes must be aligned to 4/8/16 bytes; otherwise fall back to ordinary loads
- `__syncthreads()` or a barrier is required to make the shared memory visible to the whole block
- Multi-stage pipelines increase shared memory usage (one buffer per stage); balance against occupancy
- `cp.async` copies may complete out of order; `wait_group` only guarantees ordering between groups
  (not within a group)
- Compilation requires `-arch=sm_80` or higher; compiling for below sm_80 fails

## Runtime Pitfalls

- **Missing barrier after wait_prior** — __pipeline_wait_prior covers only the calling thread's copies, so without __syncthreads other warps read shared memory before their cp.async landed; tiles are partly stale and results vary run to run. Fix/check: barrier after the wait (or use an mbarrier stage handoff) before mma_compute.
- **Prefetch past the end of A/B** — when the K extent does not divide evenly, the k+STAGES prefetch issues cp.async beyond the allocation and the fault surfaces at the wait/sync as cudaErrorIllegalAddress (700). Fix/check: predicate the copy or use cp.async's zero-fill source-size for out-of-range rows.
- **Commit/wait group count mismatch** — issuing two commits per iteration (A and B separately) while waiting with the single-stage argument lets the consumer run before the current tile's copies finish, producing intermittent garbage. Fix/check: count commits per iteration and adjust wait_prior, or batch both copies into one commit.
- **Stage overwritten before consumption** — a ring smaller than the in-flight distance (or an accidental extra commit) lets the producer reuse a stage still being read, making results timing-dependent. Fix/check: keep STAGES at least the in-flight groups plus one and test several stage counts.
- **Dynamic smem opt-in missing** — multi-stage sA/sB buffers exceed the default per-block shared-memory limit and the launch fails with cudaErrorInvalidValue (1). Fix/check: call cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize) and pass the exact STAGES*tile bytes.
- **Unsupported cp.async size or alignment** — cp.async requires 4/8/16-byte transfers with matching alignment; an odd slice or misaligned base falls back to slower loads or faults with cudaErrorMisalignedAddress (716). Fix/check: keep rows vector-aligned and split tails into supported sizes.

## References

- CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies" (memcpy_async API and the copy-and-compute pattern)
- CUDA C++ Programming Guide §10.28 "Asynchronous Data Copies using cuda::pipeline" (single-stage and multi-stage pipeline examples)
- PTX ISA: `cp.async` instruction semantics
- CUTLASS: `include/cute/arch/copy_sm80.hpp` (the CuTe wrapper for cp.async)
