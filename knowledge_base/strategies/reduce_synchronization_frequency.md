# reduce_synchronization_frequency

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: synchronization overhead / latency (__syncthreads hotspots)

## Principle

`__syncthreads()` is a block-level barrier: after the call, every thread must reach the synchronization point before any thread proceeds. Although the hardware has optimized sync primitives, each barrier still costs tens to hundreds of cycles and stalls the instruction pipeline. If the hot loop calls `__syncthreads()` every iteration, the accumulated overhead is significant.

The core idea behind reducing synchronization frequency is "one synchronization covers multiple rounds of compute":
- **Larger tiles (k-tile)**: process multiple k-step sub-tiles between two `__syncthreads()` calls, instead of synchronizing every k steps
- **Sync hoisting**: move `__syncthreads()` out of the loop so the loop body needs no synchronization (requires no data dependencies inside the loop)
- **Fusing multi-step compute**: merge several stages that each need a barrier into a single stage, reducing the number of synchronization points

With fewer barriers, warps execute longer runs of instructions, the pipelines stay fuller, and overall throughput rises.

## Applicable Scenarios

- NCU shows `__syncthreads()`-related stalls as a hotspot (e.g., the warp stall reason `smsp__pcsamp_warps_issue_stalled_barrier` dominates)
- The hot loop calls `__syncthreads()` every iteration
- The algorithm can reduce synchronization points by enlarging tiles or reordering the computation
- Tiled algorithms whose main reason for synchronization is shared memory data exchange (GEMM, convolution, etc.)

## Implementation Notes

1. Confirm the `__syncthreads()` hotspot with Nsight Compute (warp stall reason `smsp__pcsamp_warps_issue_stalled_barrier`) or the legacy `nvprof`
2. Identify the synchronization pattern in the hot loop: is it the classic "load - sync - compute - sync"?
3. Enlarge the k-tile (GEMM/convolution, etc.):
   - Load a larger shared memory tile per iteration (e.g., k=16 -> k=64)
   - Perform multiple sub-computations within the same large tile, needing only one `__syncthreads()` at the head and one at the tail
   - The sync count drops from K/BK to roughly a quarter of the original
4. Hoist the barrier: if the iterations of the loop body have no data dependencies, move `__syncthreads()` out of the loop, before/after it
5. Reorder the computation so that multiple mergeable stages run consecutively and share one barrier
6. Validate: ensure correctness after reducing the sync count (no new data races)

## Code Example

```cuda
// Scenario: tiled GEMM with one __syncthreads per k step
// Original: K=1024, BK=16 -> 64 k steps
#define BK 16   // k-tile size

__global__ void gemm_many_sync(float* C, const float* A, const float* B,
                               int M, int N, int K) {
    __shared__ float sA[TM][BK];
    __shared__ float sB[BK][TN];
    float acc = 0.0f;

    for (int k = 0; k < K; k += BK) {
        // load the tile
        sA[threadIdx.y][threadIdx.x] = A[...];
        sB[threadIdx.y][threadIdx.x] = B[...];
        __syncthreads();   // one sync per k step (1)

        // compute a small tile
        for (int i = 0; i < BK; i++) {
            acc += sA[threadIdx.y][i] * sB[i][threadIdx.x];
        }
        __syncthreads();   // one sync per k step (2)
    }
    // total: 2 * (K/BK) = 128 barriers
}

// Optimized: enlarge the k-tile to 64, merging 4 sub-tiles per big sync
#define BK_LARGE 64   // larger k-tile

__global__ void gemm_fewer_sync(float* C, const float* A, const float* B,
                                int M, int N, int K) {
    __shared__ float sA[TM][BK_LARGE];   // more shared memory
    __shared__ float sB[BK_LARGE][TN];
    float acc = 0.0f;

    for (int k = 0; k < K; k += BK_LARGE) {
        // load the large tile (more data)
        sA[threadIdx.y][threadIdx.x] = A[...];
        // ... needs more load steps (threads < BK_LARGE)
        __syncthreads();   // one sync per large k-tile (1)

        // multiple sub-computations inside the large tile; no more barriers
        for (int i = 0; i < BK_LARGE; i++) {
            acc += sA[threadIdx.y][i] * sB[i][threadIdx.x];
        }
        __syncthreads();   // one sync per large k-tile (2)
    }
    // total: 2 * (K/BK_LARGE) = 2 * 16 = 32 barriers
    // the sync count drops to a quarter of the original
}

// More aggressive: hoist the barrier out of the loop (when iterations are independent)
// Original:
//   for (int i = 0; i < N; i++) {
//       s_data[threadIdx.x] = compute(i);
//       __syncthreads();   // sync every iteration
//       process(s_data);
//       __syncthreads();
//   }
// Optimized: if every iteration is independent, batch compute and process
// (prerequisite: multiple iterations can coexist in shared memory, or no
// cross-iteration sharing is needed)
// This pattern has limited applicability; adapt it to the algorithm
```

## Caveats

- Enlarging the tile increases shared memory usage and can lower occupancy; balance the trade-off (see shared_memory_optimization)
- Analyze data dependencies carefully before reducing barriers: the merged compute steps must not have shared reads/writes that need synchronization between them
- For dependent code, forcibly reducing synchronization causes data races and wrong results
- Weigh the gain from fewer barriers against the shared memory and register pressure from larger tiles
- Overly large k-tiles can exhaust shared memory and hurt performance instead
- Using `__syncthreads()` inside divergent branches is dangerous (all threads must reach the same synchronization point); make sure the reduced-sync version does not introduce new branch-differentiated barriers

## Runtime Pitfalls

- **Enlarged tile without a matching load loop** — Doubling BK but still writing only one column per thread leaves most of the tile uninitialized, and the wider compute loop accumulates garbage or NaN. Fix/check: load the full tile with a strided loop over BK_LARGE and confirm every element is written before the barrier.
- **Barrier removed across a true dependency** — Hoisting `__syncthreads()` out of the loop when iteration i+1 writes the tile iteration i still reads creates a data race and nondeterministic wrong output. Fix/check: prove the iterations are independent or double-buffer, and verify with compute-sanitizer racecheck.
- **Larger k-tile exceeds shared memory** — Scaling the A and B tiles can pass the default static limit (compile error) or the default dynamic limit, failing at launch with cudaErrorInvalidValue (1). Fix/check: recompute the footprint, shrink the tile, or opt in with `cudaFuncAttributeMaxDynamicSharedMemorySize`.
- **Partial k-tile boundary** — When K is not a multiple of the enlarged BK, the last iteration loads past the end of A or B (cudaErrorIllegalAddress (700)) or computes on uninitialized tile columns. Fix/check: guard the load with the matrix extent or pad K to the tile multiple.
- **Occupancy lost to the bigger tile** — The reduced barrier count is offset by fewer resident blocks from the enlarged shared-memory footprint, so the kernel runs slower with no error. Fix/check: compare achieved occupancy and runtime against the many-sync version before keeping the change.
- **Barrier left inside a divergent region** — Merging stages can move a `__syncthreads()` under an `if` whose condition varies across the block; threads that skip it never arrive and the block deadlocks. Fix/check: keep every barrier in uniform control flow and audit the reduced-sync version for thread-dependent conditions.

## References

- CUDA C++ Programming Guide §10.6 "Synchronization Functions"
- CUDA C++ Programming Guide §8.4 "Maximize Instruction Throughput"
- CUDA C++ Best Practices Guide §12.1.3 "Synchronization Instruction"
- Nsight Compute Profiling Guide: warp stall reason `smsp__pcsamp_warps_issue_stalled_barrier` (warp waiting at a CTA barrier)
