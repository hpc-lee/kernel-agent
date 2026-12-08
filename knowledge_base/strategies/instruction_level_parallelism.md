# instruction_level_parallelism

## Overview
- Target architecture: all (all architectures benefit; deeper-pipelined architectures benefit more)
- Applicable SM: all
- Bottleneck type: compute throughput / latency (a single dependency chain cannot fill the pipeline slots)

## Principle

GPU arithmetic pipelines (FP32 FMA, FP64, Tensor Core, etc.) are deeply pipelined: an instruction takes multiple clock cycles from issue to write-back (typically 4-16 cycles depending on the architecture and instruction type). If the code is a strictly serial dependency chain (each step waits for the previous one), most pipeline slots are idle and achieved throughput is far below peak.

Instruction-level parallelism (ILP) keeps multiple independent computation streams in flight simultaneously by reordering instructions, so that every pipeline stage always has valid work. For example, splitting one accumulator into four independent partial-sum variables and combining them at the end lets four FMA instructions occupy different pipeline stages at the same time, approaching 4x throughput.

ILP and TLP (thread-level parallelism) are two complementary dimensions of latency hiding: TLP hides latency by switching warps, while ILP fills pipeline slots with independent instructions within a single warp. When occupancy is already at its limit but compute throughput is still not saturated, ILP is the primary optimization lever.

## Applicable Scenarios

- Inner loops accumulate into a single variable (e.g. dot products, reductions), with each step depending on the previous result
- NCU shows low `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active` and the "Wait" warp stall reason dominates (`smsp__pcsamp_warps_issue_stalled_wait`: warp stalled waiting on a fixed-latency execution dependency)
- Loops with few instructions but long dependency chains
- TLP is already exhausted (high occupancy) but compute throughput is still below peak
- Multiple similar independent computations can be laid out side by side

## Implementation Notes

1. Identify dependency chains: find long "each step depends on the previous result" chains in inner loops (common in accumulation and multiply-accumulate)
2. Unroll the loop and split accumulators:
   - Unroll N times with `#pragma unroll N`
   - Split the single accumulator into N independent variables (e.g. `sum0, sum1, ..., sumN-1`)
   - Do an N-way reduction after the loop
3. Reorder instructions: hoist loads ahead of their consumers so memory access overlaps computation
4. Increase independent in-flight operations:
   - GEMM: process multiple MMA tiles per warp (e.g. 2x2 or 4x2 subtile combinations)
   - Dot product: accumulate 4-8 independent partial sums per iteration
5. Keep the compiler from merging the independent variables back into one: use `volatile` or an explicit `#pragma unroll` to guarantee the unrolling
6. Balance the unroll factor against register usage: more unrolling consumes more registers, so trade ILP against occupancy

## Code Example

```cuda
// Before: single accumulator, long dependency chain, ILP = 1
__device__ float dot_product_bad(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];   // each step depends on the previous sum
    }
    return sum;
}

// After: 4-way partial sums, ILP ~ 4
__device__ float dot_product_ilp4(const float* a, const float* b, int n) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int i = 0;

    #pragma unroll
    for (; i + 3 < n; i += 4) {
        sum0 += a[i + 0] * b[i + 0];   // 4 independent FMAs
        sum1 += a[i + 1] * b[i + 1];   // that can all be in flight
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }

    // Tail handling
    for (; i < n; i++) {
        sum0 += a[i] * b[i];
    }

    return sum0 + sum1 + sum2 + sum3;
}

// GEMM: each warp computes 2x2 MMA tiles to raise ILP
// (schematic: interleave mma00, mma01, mma10, mma11 within the same warp)
__device__ void warp_gemm_ilp(...) {
    wmma::fragment<...> c00, c01, c10, c11;   // 4 independent accumulators
    wmma::fill_fragment(c00, 0.0f);
    wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c10, 0.0f);
    wmma::fill_fragment(c11, 0.0f);

    for (int k = 0; k < K_TILES; k++) {
        // load a_tile_k, b_tile_k ...
        wmma::mma_sync(c00, a0, b0, c00);   // 4 independent MMAs
        wmma::mma_sync(c01, a0, b1, c01);   // filling the Tensor Core pipeline
        wmma::mma_sync(c10, a1, b0, c10);
        wmma::mma_sync(c11, a1, b1, c11);
    }
}
```

## Caveats

- ILP unrolling increases register pressure: excessive unrolling can cause register spilling and hurt performance instead
- The unroll factor should match the pipeline depth: FP32 FMA is about 4-6 stages, FP64 about 8-16, Tensor Core deeper
- Changing the summation order of floating-point values slightly changes numerical results (usually within IEEE error bounds)
- The compiler already performs some ILP optimization at `-O3`, but is conservative with code that has side effects or pointer aliasing; explicit unrolling is more reliably beneficial
- When using `#pragma unroll`, watch loop boundary alignment; handle the residual tail loop separately
- ILP vs. occupancy is a trade-off: if more ILP causes register spilling and lower occupancy, the net effect may be negative; confirm with actual NCU profiling

## Runtime Pitfalls

- **Unrolled loop without a scalar tail** — when `n` is not a multiple of the unroll factor, the remaining elements are never accumulated and the dot product is silently wrong. Fix/check: keep the residual loop after the unrolled body and test lengths one below and one above each multiple.
- **Partial sums not all combined** — returning only the first accumulator or folding the tail into a different variable loses part of the result with no CUDA error. Fix/check: combine every accumulator in the final expression and verify against a small hand-computed case.
- **Split accumulators change the summation order** — the multi-way reduction differs in the low bits from the serial version, so bitwise tests fail and ill-conditioned sums drift beyond tolerance. Fix/check: use tolerance-based comparisons and pin a deterministic reduction order when reproducibility matters.
- **Multi-way strided access guarded by a single bound** — a loop guarded only by `i < N` while the body touches `i + k * blockDim` writes past the array on the final group and raises `cudaErrorIllegalAddress` (700). Fix/check: check every lane's index or process a group base that is fully in range with per-lane predicates.
- **`volatile` used to stop the compiler re-merging accumulators** — each update becomes a local-memory load and store, which removes the ILP the transformation was meant to add and can make the kernel slower than the scalar version. Fix/check: keep accumulators in separate named variables with `#pragma unroll` and inspect SASS for independent FFMAs.
- **Unroll factor beyond the register budget** — more independent loads and partial sums raise live registers until the compiler spills, so the ILP gain is offset by local-memory traffic. Fix/check: compare register counts and local-memory bytes with `-Xptxas=-v`, and reduce the unroll factor until spilling stops.

## References

- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (native instruction throughputs and strategies for maximizing instruction throughput, including unrolling and independent partial sums)
- CUDA C++ Programming Guide §8.4 "Maximize Instruction Throughput"
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics" (TLP vs. ILP trade-off: with enough exposed ILP, latency can be covered even at low occupancy)
- Source anchor: CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/array.h`.
