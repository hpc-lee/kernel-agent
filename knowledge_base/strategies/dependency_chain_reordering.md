# dependency_chain_reordering

## Overview
- Target architecture: all
- Bottleneck type: instruction latency / critical path length (compute-intensive)
- Expected gain: low-medium (shortening the critical path yields 5%-25%, typically via tree reduction)

## Principle

Each GPU arithmetic instruction has a fixed latency (e.g., roughly 4 cycles for FP32 FMA). When instructions form a serial dependency chain, the total latency is chain length x per-instruction latency, and throughput becomes limited by latency rather than by the number of execution units. By **reordering instructions**, long serial chains can be converted into shorter, more numerous parallel sub-chains (tree shapes), shortening the critical path and improving throughput.

Typical cases:
- **Reduction**: sequential accumulation `((((a+b)+c)+d)+...)` -> tree (pairwise) accumulation `(a+b)+(c+d)+(e+f)+...`; the critical path drops from N steps to logN steps
- **Dot product / GEMM**: multiple accumulators (see multiple_accumulators) are a form of instruction reordering
- **Polynomial evaluation**: Horner's rule (serial) vs. Estrin's scheme (tree-parallel)
- **Complex expression expansion**: split a long expression into parallel sub-expressions and combine them

The core idea is **trading more parallelism for a shorter dependency chain** — keep more execution units busy instead of letting one long chain serially occupy a few units.

## Applicable Scenarios

- Compute-intensive kernels with long serial dependency chains (accumulation, scan, polynomial evaluation)
- NCU shows low execution-unit utilization but a non-trivial instruction count (insufficient latency hiding)
- The algorithm itself can be reordered (associativity and distributivity of addition/multiplication)
- Enough registers are available for intermediate results (tree shapes need more temporaries)

## Implementation Notes

1. Identify serial dependency chains in the hot code (consecutive dependent arithmetic instructions)
2. Use associativity (addition, multiplication) and distributivity to reorder long chains into tree shapes
3. Reduction: use the pairwise (tree reduction) pattern
   - Halve the data set each round, adding pairs in parallel
   - The operand count halves per round, but the number of rounds is logN
   - The critical path drops from O(N) to O(logN)
4. Combine with `#pragma unroll` and multiple accumulators so the compiler can schedule freely
5. For non-associative operations (floating-point addition is not strictly associative), evaluate the precision impact
6. Scan algorithms: Brent-Kung / Sklansky structures (Kogge-Stone-style adders)

## Code Example

```cuda
// Scenario: Reduction (sum)
// Original: sequential accumulation (serial chain) -- per-thread accumulation
float sum_sequential(float* data, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += data[i];  // every step depends on the previous one
    }
    return sum;
}

// Optimized: tree reassociation (tree reduction) -- multiple accumulators
float sum_tree(float* data, int N) {
    // 8 independent accumulators (8-way parallel accumulation)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 0.0f};

    int i = 0;
    #pragma unroll 8
    for (; i + 7 < N; i += 8) {
        acc[0] += data[i + 0];
        acc[1] += data[i + 1];
        acc[2] += data[i + 2];
        acc[3] += data[i + 3];
        acc[4] += data[i + 4];
        acc[5] += data[i + 5];
        acc[6] += data[i + 6];
        acc[7] += data[i + 7];
    }
    // handle the tail
    for (; i < N; i++) acc[0] += data[i];

    // Tree merge: 8 -> 4 -> 2 -> 1
    // Critical path: log2(8) = 3 steps (instead of a serial chain plus the merge)
    // Note: the loop body has 8 independent additions, issuable in parallel
    // Merge phase:
    acc[0] += acc[4]; acc[1] += acc[5];
    acc[2] += acc[6]; acc[3] += acc[7];
    // 4 -> 2
    acc[0] += acc[2]; acc[1] += acc[3];
    // 2 -> 1
    acc[0] += acc[1];
    return acc[0];
}

// Scenario: polynomial evaluation
// Original: Horner's rule (serial) -- p(x) = a0 + x*(a1 + x*(a2 + x*a3))
float poly_horner(float x, float* coeff, int degree) {
    float result = coeff[degree];
    for (int i = degree - 1; i >= 0; i--) {
        result = result * x + coeff[i];  // every step depends on the previous FMA
    }
    return result;
}

// Optimized: Estrin's scheme (tree-parallel evaluation, suited to large degrees)
// Core idea: split the polynomial into left and right halves, evaluate in
// parallel, then combine. E.g., degree=7: p(x) = L(x) + x^4 * R(x)
float poly_estrin(float x, float* coeff, int degree) {
    // (simplified) compute x^2, x^4, x^8... as tree nodes
    float x2 = x * x;
    float x4 = x2 * x2;
    // ...
    // merge level by level
    // (a real implementation is more involved and pays off for large degrees)
    return 0.0f;  // illustration only
}

// Scenario: block-level tree reduction (reduce to a single value)
__shared__ float s_sum[512];
__device__ float block_reduce_tree(float val) {
    int tid = threadIdx.x;
    s_sum[tid] = val;
    __syncthreads();

    // Tree reduction: halve each round
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];  // s/2 independent additions per round
        }
        __syncthreads();
    }
    // Critical path: log2(512) = 9 steps x (FMA latency + __syncthreads),
    // instead of 512 sequential steps
    return s_sum[0];
}
```

## Caveats

- Tree shapes need more registers for intermediates (accumulator arrays); watch register pressure
- Floating-point addition is not strictly associative; reordering can change results slightly (typically at the last-ULP level)
- The gain depends on the original chain length: the longer the chain, the larger the gain; short chains (< 8 steps) gain little
- At `-O3` the compiler does some automatic reordering, but for complex long chains manual reordering usually works better
- Instruction reordering is a micro-optimization; apply it after algorithm-level and memory-access-level optimizations
- For memory-bandwidth-bound kernels, instruction-level optimizations help little (compute is not the bottleneck)
- Essentially the same idea as multiple_accumulators: both shorten the critical path by adding parallelism

## References

- CUDA C++ Programming Guide §8.4 "Maximize Instruction Throughput"
- CUDA C++ Best Practices Guide §11.2 "Hiding Register Dependencies" (instruction-level parallelism, ILP)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions" (warp-level tree reduction implementations)
