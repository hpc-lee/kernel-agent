# latency_chain_break

## Overview
- Members (in application order): multiple_accumulators -> instruction_reordering -> fma_conversion
- Target architecture: all
- Applicable SM: all
- Bottleneck type: dependency latency (a long serial arithmetic chain leaves the pipelines idle between dependent operations)

## Principle
A dependency-bound kernel has enough warps and enough work, but each warp's next instruction
waits on the previous one: the classic example is a reduction or dot product with a single
accumulator, where every add depends on the previous add and the loop runs at the latency of
one FMA rather than at the issue rate. The pipeline is busy only while useful instructions
are independent.

`multiple_accumulators` breaks the chain first: use four (or eight) partial accumulators and
assign consecutive iterations to them round-robin, so the FMAs issue independently and the
final combine is a short tree. The chain length drops from N to N/4, and the four chains
cover the FMA latency between issues. The accumulator count is a tuning parameter: enough to
hide the pipeline latency, not so many that register pressure or the final combine becomes
the new bottleneck.

`instruction_reordering` then moves the loads ahead of the arithmetic: issue the next
iteration's loads before consuming the current values, so the memory latency overlaps the
FMA work instead of adding to it. The compiler can do this when the loop body is unrolled
and the pointers are `__restrict__`; otherwise hoist the loads manually into a small
register window.

`fma_conversion` folds a multiply followed by an add into one FMA. That removes an
instruction from the chain and, more importantly, shortens the dependency path: the product
is no longer a separate value that must be materialized before the add. Use `fmaf()` or
`__fmaf_rn()` when the fused rounding is acceptable (it usually is, and it is often more
accurate than separate multiply and add).

The recipe is verified with the NCU stall reasons: `stall_wait` and `stall_short_scoreboard`
should fall while issue efficiency (`smsp__issue_active`) rises.

## Applicable Scenarios
- a reduction, dot product, convolution, or scan with a single serial accumulator
- NCU shows dependency or short-scoreboard stalls and low issue efficiency despite adequate
  occupancy
- the loop body is a chain of arithmetic operations on the same value
- there is enough independent work per thread to fill several accumulator chains

## Code Example
```cuda
// Before: one accumulator, one dependent FMA per element.
__global__ void dot_serial(float* out, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (; i < n; i += stride)
        acc += a[i] * b[i];          // serial chain: each add waits on the last
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// After: four independent chains, loads hoisted, multiply-add fused.
__global__ void dot_four_way(float* out, const float* __restrict__ a,
                             const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // [multiple_accumulators] four chains; [instruction_reordering] the
    // four loads are issued before the four FMAs consume them.
    for (; i + 3 * stride < n; i += 4 * stride) {
        float a0 = a[i],               b0 = b[i];
        float a1 = a[i + stride],      b1 = b[i + stride];
        float a2 = a[i + 2 * stride],  b2 = b[i + 2 * stride];
        float a3 = a[i + 3 * stride],  b3 = b[i + 3 * stride];

        // [fma_conversion] one rounded multiply-add per term
        acc0 = fmaf(a0, b0, acc0);
        acc1 = fmaf(a1, b1, acc1);
        acc2 = fmaf(a2, b2, acc2);
        acc3 = fmaf(a3, b3, acc3);
    }
    for (; i < n; i += stride) acc0 = fmaf(a[i], b[i], acc0);

    // short combine tree: 3 adds instead of a serial tail
    float acc = (acc0 + acc1) + (acc2 + acc3);
    // One partial per thread; a block reduction turns these into the dot product.
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
```

## References
- Member strategy docs: strategies/multiple_accumulators.md, strategies/instruction_reordering.md, strategies/fma_conversion.md
- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (FMA and instruction throughput)
- CUDA C++ Best Practices Guide §12.4 "Instruction-Level Parallelism" (independent chains)
- PTX ISA: `fma.rn.f32`
