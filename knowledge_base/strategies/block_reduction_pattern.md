# block_reduction_pattern

## Overview
- Target architecture: all (the warp shuffle optimization requires sm_30+)
- Bottleneck type: parallelism / latency (block-level reduction)
- Expected gain: medium (20%-2x for reduction-style kernels)

## Principle

A block-level reduction aggregates the data of all threads in a thread block into a single value. The classic implementation uses shared memory
as intermediate storage, halving the data in multiple iterations, with a `__syncthreads()` after each round.

Modern optimized block reductions use a two-phase pattern:
1. **Phase 1 (warp level)**: each warp performs its intra-warp reduction with `__shfl_down_sync`,
   producing one value per warp, with no shared memory and no `__syncthreads()` needed
2. **Phase 2 (shared memory level)**: the per-warp results are written to shared memory, and one warp
   (usually warp 0) reads all the warp results and performs one more warp reduction to obtain the final value

The two-phase reduction drastically cuts the number of `__syncthreads()` calls (from log2(blockDim.x) to 1-2),
while also reducing shared memory usage and the probability of bank conflicts.

## Applicable Scenarios

- Algorithms that need to aggregate results within a block (reduction, scan, histogram, etc.)
- The current implementation uses pure shared memory with many rounds of `__syncthreads()`
- Large block sizes (256-1024 threads) with many reduction rounds
- The reduction sits in a hot loop where synchronization overhead is significant

## Implementation Notes

1. Each thread first loads multiple data elements (grid-stride) and accumulates them into a local variable
2. Phase 1: reduce within each warp with `__shfl_down_sync`; the result lands in lane 0
3. Lane 0 writes the warp result to shared memory (size = number of warps per block)
4. `__syncthreads()` ensures all warps have written their results
5. Second warp-reduction phase: warp 0 reads the per-warp results from shared memory and performs one more warp-level reduction
6. Lane 0 writes the output (global memory or shared memory)

## Code Example

```cuda
__device__ float warp_reduce_sum(float val) {
    unsigned int mask = 0xffffffff;
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
    return val;
}

// Block-level two-phase reduction
template<int BLOCK_SIZE>
__device__ float block_reduce_sum(float val, __shared__ float* sdata) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = BLOCK_SIZE / 32;

    // Phase 1: reduce within each warp
    val = warp_reduce_sum(val);

    // Lane 0 of each warp writes to shared memory
    if (lane_id == 0) {
        sdata[warp_id] = val;
    }
    __syncthreads();

    // Phase 2: warp 0 performs the final reduction
    if (warp_id == 0) {
        float wval = (lane_id < num_warps) ? sdata[lane_id] : 0.0f;
        wval = warp_reduce_sum(wval);
        if (lane_id == 0) {
            sdata[0] = wval;
        }
    }
    __syncthreads();

    return sdata[0];
}

__global__ void reduction_kernel(float* out, const float* in, int N) {
    __shared__ float sdata[32]; // at most 32 warps (= 1024 threads)

    int tid = threadIdx.x;
    float sum = 0.0f;

    // grid-stride accumulation
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x) {
        sum += in[i];
    }

    sum = block_reduce_sum<1024>(sum, sdata);

    if (tid == 0) {
        out[blockIdx.x] = sum;
    }
}
```

## Caveats

- Shared memory usage = blockDim.x / 32 (one element per warp), far smaller than the classic implementation
- Tail warps need special handling when the block size is not a multiple of 32
- The reduction operator must be associative (floating-point summation order affects precision but not correctness)
- Min / max reductions work the same way; just replace `+` with `min()` / `max()` and adjust the initial value accordingly
- For grid-level reductions, do a block-level reduction first, then launch a small kernel to combine the per-block results,
  or use Cooperative Groups' `grid.sync()`
- A global reduction with atomics is an alternative, but atomics contend badly under high concurrency

## References

- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- CUDA C++ Programming Guide §10.6 "Synchronization Functions"
- NVIDIA Developer Blog: "Faster Parallel Reductions on Kepler"
- NVIDIA CUDA Samples: the `reduction` example
