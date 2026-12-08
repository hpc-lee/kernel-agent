# dead_work_elimination

## Overview
- Members (in application order): algorithmic_changes -> redundant_computation_elimination -> stream_compaction
- Target architecture: all
- Applicable SM: all
- Bottleneck type: high-level inefficiency (the kernel performs work that does not contribute to the result)

## Principle
`algorithmic_changes` removes work at the top of the funnel: if the operator computes a dense
result but only a transform-domain subset is needed, or a direct convolution can be replaced
by an FFT/Winograd formulation, the whole class of operations disappears before any
micro-optimization. This is the largest lever and the only one that changes the asymptotic
cost; do it first so the later steps operate on less work.

`redundant_computation_elimination` then removes the work that remains duplicated: hoist
loop-invariant expressions, memoize repeated subexpressions, and share values across threads
with shuffles or shared memory so each distinct result is computed once. The test is whether
two lanes or two loop iterations compute the same value; if they do, one of the computations
is dead work.

`stream_compaction` removes the lanes that have no useful work: mark the active elements,
prefix-sum the marks, and pack the active elements (or their indices) so the downstream kernel
processes only useful data. It comes last because compaction itself costs a pass; applying it
before the first two steps would compact work that the algorithm change was about to remove
anyway.

The order is deliberate: algorithmic change (what work exists) -> redundant-computation
removal (which of the remaining computations are duplicates) -> compaction (which remaining
lanes are active). Each step should be measured; if the algorithmic change already removed
most of the work, the later steps may not pay for their overhead.

## Applicable Scenarios
- NCU shows high instruction or memory activity but low useful FLOP/s or low achieved
  efficiency
- the kernel computes values that are later discarded, masked out, or never observed
- the operator has a cheaper equivalent formulation (FFT/Winograd/Strassen/radix sort)
- a large fraction of elements are inactive (zeros, padding, masked lanes)

## Code Example
```cuda
// Remove dead work in three steps.
// 1) algorithmic_changes: if the operator is a dense convolution and only a
//    downsampled result is needed, replace it with the transform-domain
//    algorithm (FFT/Winograd) instead of computing every output sample.
// 2) redundant_computation_elimination: hoist the shared scale and the
//    per-block base offset out of the inner loop.
// 3) stream_compaction: compute only the active indices.

// Stage 1: mark and compact the active indices (one atomicAdd per warp).
__global__ void compact_active(const float* in, int* idx, int* count, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const bool keep = (i < n) && (in[i] > 0.0f);
    const unsigned ballot = __ballot_sync(0xffffffffu, keep);
    const int rank = __popc(ballot & ((1u << lane) - 1));
    const int cnt = __popc(ballot);

    int base = 0;
    if (lane == 0 && cnt > 0) base = atomicAdd(count, cnt);
    base = __shfl_sync(0xffffffffu, base, 0);
    if (keep) idx[base + rank] = i;
}

// Stage 2: compute only the active elements; the scale is hoisted.
__global__ void compute_active(const float* in, float* out, const int* idx,
                               int count, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    const int i = idx[j];
    out[i] = scale * sqrtf(in[i]);   // one useful square root per active item
}

// Host: cudaMemsetAsync(count, 0, ...); compact_active<<<...>>>(...);
//       copy count back; compute_active<<<ceil(count/256), 256>>>(...);
```

## References
- Member strategy docs: strategies/algorithmic_changes.md, strategies/redundant_computation_elimination.md, strategies/stream_compaction.md
- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device" (remove work before optimizing it)
- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (`__ballot_sync` for compaction)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions" (`__shfl_sync` for the warp base)
