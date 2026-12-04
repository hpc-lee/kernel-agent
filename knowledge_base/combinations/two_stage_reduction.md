# two_stage_reduction

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): warp_reduction_pattern -> block_reduction_pattern
- Target architecture: all
- Bottleneck type: insufficient parallelism / reduction (warp-level then block-level reduction)

## Principle
`warp_reduction_pattern` is the first stage: each warp reduces its own partial sum with `__shfl_down_sync` in 5 rounds (offsets 16, 8, 4, 2, 1), entirely in registers with no shared memory and no `__syncthreads()`. `block_reduction_pattern` is the second stage and the documented handoff: the two member documents reference each other — warp_reduction_pattern.md states the warp reduction "can serve as the first stage of a block-level reduction", and block_reduction_pattern.md builds its two-phase pattern directly on it. The handoff between the stages is lane 0 of each warp writing its result to a shared-memory slot (`sdata[warp_id]`, size = blockDim.x / 32), one `__syncthreads()`, then warp 0 reading the per-warp values and running one more `__shfl_down_sync` reduction to produce the block result. The key structural number is the synchronization count: the classic shared-memory tree needs log2(blockDim.x) barriers, while the two-stage pattern needs exactly 1-2 — one between the phases, and optionally one after warp 0 writes the final value back to `sdata[0]`.

CUTLASS's reference is `include/cutlass/reduction/thread/reduce.h` (warp/thread reduction operators) and `include/cutlass/reduction/kernel/tensor_reduce_affine_contiguous.h` (block workspace reduction).

## Applicable Scenarios
- a reduction over many elements per block
- warp shuffle reduction followed by a shared-memory block reduction
- the output count is small relative to the input
- block size and warp count are known at compile time

## Code Example
```cuda
// Two-stage block reduction: warp shuffle reduction + shared-memory combine (all archs).
// Stage 1 (warp_reduction_pattern): __shfl_down_sync, 5 rounds, no smem, no barrier.
// Stage 2 (block_reduction_pattern): lane 0 -> smem, __syncthreads, warp 0 finishes.

__device__ float warp_reduce_sum(float val) {          // warp_reduction_pattern
    unsigned int mask = 0xffffffff;
    val += __shfl_down_sync(mask, val, 16);            // 5 rounds: 16, 8, 4, 2, 1
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
    return val;                                        // result in lane 0
}

__global__ void block_reduce_two_stage(float* out, const float* in, int N) {
    __shared__ float sdata[32];                        // one slot per warp (<= 32 warps)

    int tid  = threadIdx.x;
    int wid  = tid / 32;
    int lane = tid % 32;

    // grid-stride accumulate into a per-thread partial
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x)
        sum += in[i];

    // Stage 1: warp shuffle reduction (no shared memory, no __syncthreads)
    sum = warp_reduce_sum(sum);

    // Stage 1 -> Stage 2 handoff: lane 0 of each warp writes its warp result
    if (lane == 0) sdata[wid] = sum;
    __syncthreads();                                   // exactly 1 barrier between phases

    // Stage 2: warp 0 combines the per-warp results with one more shuffle reduction
    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        float wval = (lane < num_warps) ? sdata[lane] : 0.0f;   // tail-warp guard
        wval = warp_reduce_sum(wval);
        if (lane == 0) out[blockIdx.x] = wval;         // block result
    }
    // total __syncthreads() count: 1-2 instead of log2(blockDim.x)
}
```

## References
- CUTLASS `include/cutlass/reduction/thread/reduce.h` (warp/thread reduction operators)
- CUTLASS `include/cutlass/reduction/kernel/tensor_reduce_affine_contiguous.h` (block reduction kernel)
- Member strategy docs: strategies/warp_reduction_pattern.md, strategies/block_reduction_pattern.md
