# multiple_accumulators

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: instruction latency / serial dependency chain (a single accumulator yields low throughput)

## Principle

GPU floating-point/integer units are pipelined: each instruction has a multi-cycle latency, but a new instruction can be issued every cycle. With a single accumulator, every addition depends on the result of the previous one, forming a serial dependency chain that uses only a fraction of the compute throughput each cycle.

Using multiple independent accumulators **breaks the serial dependency chain**, letting several independent accumulation pipelines execute in parallel and fully utilizing the pipeline depth of the execution units. For example:
- One float accumulator: long critical path; the FMA unit is used once every 4 cycles (assuming a 4-cycle latency)
- Four independent accumulators: four independent chains interleave, keeping the FMA unit busy every cycle — up to 4x the throughput

This technique fundamentally exploits **instruction-level parallelism (ILP)**: it exposes more independent instructions to the compiler/hardware so the pipelines stay full.

## Applicable Scenarios

- Compute-intensive kernels (many multiply-accumulate / FMA operations)
- A single long dependency chain (e.g., an `acc += a[i] * b[i]` loop)
- NCU shows low execution-unit utilization (SM throughput < 50%) but a modest instruction count
- Spare registers (more accumulators use more registers)
- Inner loops dominated by multiply-accumulate (dot products, GEMM, convolution)

## Implementation Notes

1. Identify the serial accumulation variable in the hot loop (typically `acc` in GEMM, `sum` in dot products)
2. Split the single accumulator into multiple independent ones (e.g., 2, 4, or 8)
3. Accumulate per group in the loop and merge every k steps:
   ```
   acc[0] += a[i+0] * b[i+0];
   acc[1] += a[i+1] * b[i+1];
   ...
   acc[3] += a[i+3] * b[i+3];
   ```
4. After the loop, add all accumulators to get the final result
5. Combine with `#pragma unroll` so the compiler can schedule the independent instructions well
6. Accumulator count: 4-8 is usually enough (matching the FMA pipeline depth); more adds register pressure
7. For tiled algorithms such as GEMM, unroll along both dimensions (an MxN accumulator matrix of output elements)

## Code Example

```cuda
// Scenario: dot product -- the classic single-accumulator bottleneck
// Original: one accumulator, long critical path
__global__ void dot_single(float* result, const float* a, const float* b, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * 1024 + tid;

    float sum = 0.0f;  // single accumulator
    for (int i = idx; i < N; i += gridDim.x * 1024) {
        sum += a[i] * b[i];  // every add depends on the previous result
    }
    // write back + reduction...
}

// Optimized: 4 independent accumulators, breaking the dependency chain
__global__ void dot_multi_acc(float* result, const float* a, const float* b, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * 1024 + tid;

    // 4 independent accumulators
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int stride = gridDim.x * 1024;

    int i = idx;
    #pragma unroll 4
    for (; i + 3 * stride < N; i += 4 * stride) {
        sum0 += a[i + 0 * stride] * b[i + 0 * stride];
        sum1 += a[i + 1 * stride] * b[i + 1 * stride];
        sum2 += a[i + 2 * stride] * b[i + 2 * stride];
        sum3 += a[i + 3 * stride] * b[i + 3 * stride];
    }
    // Tail: fewer than four full strides remain; fold into one chain.
    for (; i < N; i += stride)
        sum0 += a[i] * b[i];

    // final merge
    float total = sum0 + sum1 + sum2 + sum3;
    // write back...
}

// Scenario: GEMM micro-kernel -- a 4x4 accumulator matrix
__device__ void gemm_micro_kernel(float* C, const float* A, const float* B,
                                   int K, int stride) {
    // 4x4 output elements, one accumulator each
    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };
    float a_frag[4], b_frag[4];

    #pragma unroll
    for (int k = 0; k < K; k++) {
        // load 4 A elements and 4 B elements
        for (int i = 0; i < 4; i++) a_frag[i] = A[k + i * stride];
        for (int j = 0; j < 4; j++) b_frag[j] = B[k * stride + j];

        // 16 independent FMA operations; the compiler schedules them freely
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[i][j] += a_frag[i] * b_frag[j];
            }
        }
    }
    // write back the 4x4 output tile
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            C[i * stride + j] = acc[i][j];
}
```

## Caveats

- More accumulators consume more registers and can lower occupancy; balance the trade-off (see algorithmic_register_reduction)
- If the loop is already fully unrolled and the compiler already performs ILP scheduling, manual unrolling may gain little
- More accumulators are not always better: beyond the FMA pipeline depth (usually 4-8) the marginal gain diminishes while register pressure rises
- `#pragma unroll` matters: without unrolling, the compiler may fail to schedule multiple accumulators as parallel instructions
- Floating-point addition is not associative; multiple accumulators can differ from a single one by a tiny amount (usually negligible)
- Integer computations benefit too (INT32 add/mul, bitwise ops): anywhere a serial dependency chain exists

## Runtime Pitfalls

- **Forgetting to merge all accumulators** — Writing back or reducing only `sum0` while `sum1` through `sum3` still hold valid partial sums silently undercounts the result with no runtime error. Fix/check: merge every accumulator into the final value and unit-test the merge against a single-accumulator reference.
- **Missing tail iteration** — The loop guard `i + 3*stride < N` stops before the last elements, and without the remainder loop those inputs are never accumulated. Fix/check: add a scalar tail loop from the stopping index to N and test sizes not divisible by the stride multiple.
- **Accumulator array pushed to local memory** — Indexing `acc[i][j]` with runtime loop variables prevents the compiler from keeping the tile in registers, so the array lives in local memory and each FMA becomes a load/store pair. Fix/check: fully unroll both loops so indices are compile-time constants and confirm zero local memory in `-Xptxas=-v`.
- **Register pressure from extra accumulators** — Splitting into many accumulators plus a large unroll factor can cross the register budget, cutting occupancy or spilling values so the kernel is slower than the single-accumulator version. Fix/check: compare register counts and occupancy with `-Xptxas=-v` before and after the change.
- **Numerical drift from a different summation order** — Merging several partial sums changes the floating-point addition order, so results differ from the reference in the last bits and exact comparisons fail. Fix/check: use tolerance-based validation or a deterministic tree merge when bitwise reproducibility matters.
- **No ILP gain without unrolling** — Multiple accumulators in a loop the compiler does not unroll remain serialized across iterations, so throughput does not improve and the extra registers buy nothing. Fix/check: pair the split with `#pragma unroll` and verify the SASS interleaves the independent FFMA chains.

## References

- CUDA C++ Programming Guide §8.4 "Maximize Instruction Throughput"
- CUDA C++ Best Practices Guide §11.2 "Hiding Register Dependencies" (instruction-level parallelism, ILP)
- CUDA C++ Programming Guide §8.1 "Overall Performance Optimization Strategies"
- PTX ISA: `fma` instruction; SASS: FFMA
