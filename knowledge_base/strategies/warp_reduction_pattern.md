# warp_reduction_pattern

## Overview
- Target architecture: all
- Bottleneck type: parallelism / latency (reduction-style operations)

## Principle

Reduction is a common parallel pattern (sum, max, min, etc.). Traditional shared-memory
reductions need many `__syncthreads()` calls, one after each round of iteration, which is costly.

Warp shuffle (`__shfl_down_sync` etc.) lets threads within a warp exchange data directly,
without shared memory or `__syncthreads()`. With warp shuffle, a reduction can be completed
efficiently inside a single warp:
- Each round moves data from higher lane IDs to lower lane IDs
- 32-thread reduction completes in log2(32) = 5 rounds
- Each round costs only 1 shuffle instruction + 1 arithmetic instruction, with very low latency

The warp-level reduction can serve as the first stage of a block-level reduction, or stand alone
when only warp-sized data needs reduction.

## Applicable Scenarios

- Reduction operations (sum, min, max, product, dot product, etc.)
- Each warp has independent data to reduce (e.g., matrix row reduction)
- The current implementation performs warp-level reduction with shared memory +
  `__syncthreads()`
- Reductions are embedded in deep loops with high shared memory pressure

## Implementation Notes

1. Use `__shfl_down_sync(mask, var, delta)` to shuffle down within the warp
2. The reduction stride starts at warpSize/2 and halves each round until 1
3. Use the full warp mask (`0xffffffff`) so all 32 threads participate
4. For partial warps (tails), handle the boundary explicitly (with `__activemask()` or manual
   control)
5. The reduction result is in lane 0; the other lanes' values are meaningless
6. Unroll the loop with `#pragma unroll`

## Code Example

```cuda
// warp-level sum reduction (result in lane 0)
__device__ float warp_reduce_sum(float val) {
    unsigned int full_mask = 0xffffffff;

    // __shfl_down_sync, starting at 16 and halving each round
    val += __shfl_down_sync(full_mask, val, 16);
    val += __shfl_down_sync(full_mask, val, 8);
    val += __shfl_down_sync(full_mask, val, 4);
    val += __shfl_down_sync(full_mask, val, 2);
    val += __shfl_down_sync(full_mask, val, 1);

    return val; // lane 0 has the full sum; other lanes hold partial sums
}

// warp-level max reduction
__device__ float warp_reduce_max(float val) {
    unsigned int full_mask = 0xffffffff;

    val = max(val, __shfl_down_sync(full_mask, val, 16));
    val = max(val, __shfl_down_sync(full_mask, val, 8));
    val = max(val, __shfl_down_sync(full_mask, val, 4));
    val = max(val, __shfl_down_sync(full_mask, val, 2));
    val = max(val, __shfl_down_sync(full_mask, val, 1));

    return val;
}

// block-level reduction (stage 1: warp reduction; stage 2: shared memory reduction)
__global__ void block_sum_reduction(float* output, const float* input, int N) {
    __shared__ float sdata[32]; // one value per warp (32 warps max)

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float sum = 0.0f;
    // grid-stride load
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }

    // warp-level reduction
    sum = warp_reduce_sum(sum);

    // lane 0 writes to shared memory
    if (lane_id == 0) {
        sdata[warp_id] = sum;
    }
    __syncthreads();

    // the last warp completes the final reduction
    int num_warps = blockDim.x / 32;
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? sdata[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            output[blockIdx.x] = val;
        }
    }
}
```

## Caveats

- The mask of `__shfl_down_sync` must include all active threads, and each thread's own bit
  must be set
- Partial warps (e.g., block size not a multiple of 32, or a tail shorter than a warp) need
  special handling
- The legacy `__shfl` family is deprecated; the `_sync` versions are mandatory
- Supported types: int, unsigned int, long, unsigned long, long long, unsigned long long,
  float, double (support varies by architecture)
- Shuffle latency is a few cycles (on the order of 5), far lower than a shared memory round
  trip plus `__syncthreads()`
- For reductions of fewer than 32 elements, a smaller width parameter can be used
- **Bandwidth-bound caveat**: for a grid-stride reduction over a large array, the kernel is
  limited by DRAM throughput and the shuffle-vs-tree choice is invisible (both ~1.0x on
  H800); the gain materializes only when the reduction's barriers/latency dominate.

## Runtime Pitfalls

- **Partial last warp** — a block size that is not a multiple of 32 leaves the final warp partially populated, and a full-mask `__shfl_down_sync` there folds undefined lane values into the sum. Fix/check: derive the mask with `__ballot_sync`/`__activemask()` or pad the block and zero-fill inactive lanes.
- **Reading the total from every lane** — only lane 0 holds the complete sum after the down-shuffle tree; other lanes keep partial sums, so storing from any lane yields wrong output. Fix/check: broadcast from lane 0 with `__shfl_sync` before storing or reusing.
- **Missing barrier before final aggregation** — the last warp reads `sdata[]` before every warp's lane 0 has stored its partial, producing a sum that varies between runs. Fix/check: `__syncthreads()` between the per-warp store and the final warp's read.
- **Floating-point order change** — the shuffle tree reassociates additions, so results can differ bitwise from a sequential reference and tolerance tests fail even though the kernel is correct. Fix/check: use an order-tolerant tolerance or accumulate in double for strict comparisons.
- **Sync shuffle under divergence** — a reduction placed after a per-lane early return calls `__shfl_down_sync` with lanes missing from the mask, which is undefined and can hang. Fix/check: run the reduction on a converged path with a mask that exactly matches the executing lanes.

## References

- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- PTX ISA: `shfl.sync.down` instruction
- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory" (bank-conflict-free partial reductions)
- NVIDIA Developer Blog: "Faster Parallel Reductions on Kepler and Maxwell"
- Source anchor: CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/reduction/thread/reduce.h`.
