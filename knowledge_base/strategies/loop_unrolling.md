# loop_unrolling

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: compute throughput / instruction latency / loop overhead

## Principle

Loop unrolling replicates the loop body to reduce the number of iterations, cutting loop control overhead and increasing instruction-level parallelism (ILP), giving the GPU warp scheduler more independent instructions to schedule.

CUDA C++ Programming Guide §10.40 describes the `#pragma unroll` directive in detail. The CUDA C++ Best Practices Guide §13.2 also notes that the compiler may unroll loops or use branch predication to optimize short if/switch blocks.

The benefits of loop unrolling come from three sources:

1. **Fewer loop control instructions**: the share of loop-counter increments, comparisons, and branches drops. For small loop bodies (e.g., only 2-3 instructions), loop control overhead can be over 30% of all instructions.
2. **More instruction-level parallelism (ILP)**: after unrolling, instructions from multiple iterations can be interleaved. When some instructions have latency (e.g., memory loads, floating-point ops), independent instructions from later iterations fill the latency slots.
3. **Enables further optimizations**: unrolling makes it easier for the compiler to apply constant propagation, common subexpression elimination, vectorization, etc.

By default the compiler unrolls small loops (with a known, small trip count). For large loops or loops with dynamic trip counts, the unroll factor must be specified manually. Full unrolling is only appropriate when the trip count is small and known at compile time.

## Applicable Scenarios

- Small loop bodies (< 10 instructions) where loop control overhead dominates
- Loop trip count is a compile-time constant
- Memory load latency or long-latency operations (division, transcendental functions) need more ILP to hide latency
- NCU shows IPC (instructions per cycle) below expectations, i.e., instruction scheduling efficiency is low
- The loop contains independent memory accesses that can gain request-level parallelism (memory-level parallelism) from unrolling

## Implementation Notes

1. **Full unrolling**: when the trip count is a small compile-time constant, use `#pragma unroll` (no argument) to fully unroll.

   ```cuda
   #pragma unroll
   for (int i = 0; i < 8; i++) {
       sum += arr[i];
   }
   ```

2. **Partial unrolling**: use `#pragma unroll N` to unroll N times. N is usually 2, 4, 8, or 16, chosen based on register pressure and performance measurements.

   ```cuda
   #pragma unroll 4
   for (int i = 0; i < N; i++) {
       out[i] = in[i] * scale;
   }
   ```

3. **Disable unrolling**: use `#pragma unroll 1` to disable automatic unrolling (when unrolling causes excessive register pressure).

4. **Manual unrolling with adjusted stride**: for dynamic loop bounds, manually replicate the body while increasing the stride:

   ```cuda
   for (int i = 0; i + 3 < N; i += 4) {
       out[i]   = in[i]   * s;
       out[i+1] = in[i+1] * s;
       out[i+2] = in[i+2] * s;
       out[i+3] = in[i+3] * s;
   }
   // Handle the tail
   for (int i = N - N%4; i < N; i++) {
       out[i] = in[i] * s;
   }
   ```

5. **Balance unrolling against register pressure**: unrolling increases register usage (more temporaries live at once). Check register usage with `-Xptxas=-v`; if registers spill to local memory, reduce the unroll factor.

6. **Keep memory access patterns in mind**: after unrolling, each unrolled step must still access memory in a coalesced way. Consecutive index access is usually fine, but strided access can break coalescing.

7. **Measure the effect**: the benefit of unrolling is not monotonic; the best unroll factor must be found experimentally. Common factors are 2, 4, 8; factors above 16 are rare.

## Code Example

```cuda
// Example: fully unroll a small loop
__global__ void small_loop_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float sum = 0.0f;

        // Before: the compiler may or may not unroll
        // for (int k = 0; k < 8; k++) {
        //     sum += in[i + k * N];
        // }

        // After: explicit full unrolling
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            sum += in[i + k * N];
        }
        out[i] = sum;
    }
}

// Example: partial unrolling of a large loop + more ILP/MLP
__global__ void unrolled_memcpy(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    int stride = gridDim.x * blockDim.x * 4;

    for (; i < N; i += stride) {
        // 4 independent loads increase memory-level parallelism
        // (more load requests issued at once)
        float v0 = in[i];
        float v1 = in[i + blockDim.x];
        float v2 = in[i + 2 * blockDim.x];
        float v3 = in[i + 3 * blockDim.x];

        // 4 independent stores
        out[i] = v0 * 2.0f;
        out[i + blockDim.x] = v1 * 2.0f;
        out[i + 2 * blockDim.x] = v2 * 2.0f;
        out[i + 3 * blockDim.x] = v3 * 2.0f;
    }
}

// Example: unrolling a 3x3 convolution kernel (kernel size known at compile time)
template<int KERNEL_SIZE>
__global__ void conv2d_kernel(float* out, const float* in,
                               const float* kernel, int H, int W) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int half = KERNEL_SIZE / 2;

    if (row < H && col < W) {
        float sum = 0.0f;

        #pragma unroll
        for (int ki = 0; ki < KERNEL_SIZE; ki++) {
            #pragma unroll
            for (int kj = 0; kj < KERNEL_SIZE; kj++) {
                int in_row = row + ki - half;
                int in_col = col + kj - half;
                if (in_row >= 0 && in_row < H && in_col >= 0 && in_col < W) {
                    sum += in[in_row * W + in_col] * kernel[ki * KERNEL_SIZE + kj];
                }
            }
        }
        out[row * W + col] = sum;
    }
}
```

## Caveats

- Over-unrolling increases register pressure and can cause spills to local memory, hurting performance instead
- Unrolling increases code size, which may lower the instruction cache (I-cache) hit rate
- The larger the loop body, the smaller the unrolling benefit (loop control overhead becomes a smaller share)
- Unrolling loops with conditional branches can increase the probability of branch divergence
- Partial unrolling of dynamic loop bounds requires tail (remainder iteration) handling; be careful about correctness
- `#pragma unroll` applies only to the immediately following for loop, and the trip count must be known at compile time (for full unrolling)
- Unrolling can change the order of floating-point operations (e.g., accumulation order), causing small numerical differences
- For memory-bandwidth-bound kernels, unrolling helps little because the bottleneck is not instruction count

## Runtime Pitfalls

- **Missing tail loop** — With the manual 4-way guard `i + 3 < N`, the last `N % 4` elements are never processed and the output tail keeps stale data with no error reported. Fix/check: add the scalar remainder loop (from `N - N%4` to `N`) and test sizes not divisible by the unroll factor.
- **Overrun in the multi-load unrolled copy** — The unrolled copy pattern reads `in[i + 3*blockDim.x]` under a loop guard of only `i < N`, so the final iterations touch past the allocation and raise cudaErrorIllegalAddress (700). Fix/check: guard every unrolled lane index (`i + k*blockDim.x < N`) or pad the buffers and size the grid to the unroll stride.
- **Over-unroll spills to local memory** — A high unroll factor keeps many loads and temporaries live, so the compiler spills and `-Xptxas=-v` shows local memory bytes; the added LDL/STL traffic erases the ILP gain. Fix/check: lower the factor (`#pragma unroll 4` or `#pragma unroll 1`) until spills disappear.
- **Unrolled barrier body with thread-varying trip counts** — Unrolling a loop that contains `__syncthreads()` while different threads iterate a different number of times lets some warps skip a barrier instance, which is undefined and shows up as a hang or corrupted shared data. Fix/check: keep barriers outside thread-dependent trip counts or restructure so every thread executes every unrolled barrier.
- **Reordered floating-point accumulation** — Unrolling changes the summation order, so results differ from the reference in the last bits and exact comparisons fail even though the math is correct. Fix/check: compare with a tolerance, or use a fixed reduction order or compensated summation where reproducibility is required.
- **`#pragma unroll` on a runtime trip count** — When the loop bound is a kernel argument, the directive is ignored or only partially applied, so the expected ILP never appears and performance stays flat. Fix/check: inspect the SASS for replicated bodies and use an explicit factor or manual unrolling when the bound is dynamic.

## References

- CUDA C++ Programming Guide §10.40 "#pragma unroll" (syntax and semantics of the unroll directive)
- CUDA C++ Best Practices Guide §13.2 "Branch Predication" (automatic unrolling and predication by the compiler)
- CUDA C++ Best Practices Guide §11.2 "Hiding Register Dependencies" (ILP and latency hiding)
- CUDA C++ Best Practices Guide §10.2.7.1 "Register Pressure" (register pressure and optimization tradeoffs)
