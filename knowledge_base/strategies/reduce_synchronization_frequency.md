# reduce_synchronization_frequency

## Overview
- Target architecture: all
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
// Reduce __syncthreads() frequency by widening the k-tile: the same tiled GEMM
// is instantiated with BK=16 and BK=64, so the wide tile covers four k-steps
// per barrier pair. No architecture-specific instructions.

constexpr int TM = 16;
constexpr int TN = 16;
constexpr int NT = TM * TN;  // 256 threads, one output element per thread

template <int BK>
__global__ void __launch_bounds__(NT) gemm_tiled_ktile(
    const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, int N, int K) {
    __shared__ float sA[TM][BK];
    __shared__ float sB[BK][TN];

    const int lr = threadIdx.x / TN;  // local output row
    const int lc = threadIdx.x % TN;  // local output column
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {  // assumes K % BK == 0
        // Strided load loops cover the whole enlarged tile before the barrier.
        for (int i = threadIdx.x; i < TM * BK; i += NT)
            sA[i / BK][i % BK] = A[(blockIdx.y * TM + i / BK) * K + k0 + i % BK];
        for (int i = threadIdx.x; i < BK * TN; i += NT)
            sB[i / TN][i % TN] = B[(k0 + i / TN) * N + blockIdx.x * TN + i % TN];

        __syncthreads();  // one barrier per k-tile: data ready

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk)
            acc += sA[lr][kk] * sB[kk][lc];

        __syncthreads();  // one barrier per k-tile: tile reusable
    }

    C[(blockIdx.y * TM + lr) * N + blockIdx.x * TN + lc] = acc;
}

// Host side: gemm_tiled_ktile<16> issues 2*(K/16) barriers while
// gemm_tiled_ktile<64> issues 2*(K/64) for the identical computation.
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
