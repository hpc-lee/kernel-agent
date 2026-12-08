# instruction_footprint_trim

## Overview
- Members (in application order): loop_fusion_optimization -> constant_memory_usage -> loop_unrolling
- Target architecture: all
- Applicable SM: all
- Bottleneck type: instruction cache (the hot path's instruction footprint exceeds the instruction cache, so fetch stalls starve issue)

## Principle
An instruction-cache-bound kernel has enough warps and enough memory bandwidth, but the
instruction stream is too large for the L0/L1 instruction cache: each new basic block evicts
another, and the front end stalls on fetch even though the execution units are ready. The
recipe shrinks the *static* footprint of the hot path before touching its arithmetic.

`loop_fusion_optimization` merges adjacent loops that walk the same data, so the index math,
the bounds checks, and the loop-control instructions exist once instead of twice. Fusion also
lets the compiler keep the shared operands in registers across what used to be a loop
boundary, removing reload instructions from both bodies.

`constant_memory_usage` moves large read-only tables and coefficients out of the instruction
stream: a 256-entry table addressed by a runtime index otherwise occupies registers or is
reloaded from global memory with a long address sequence, while `__constant__` gives the
compiler one `ld.const` instruction and a dedicated cache. Constants that are small and
scalar should stay as immediates; the win applies to tables and per-launch parameters.

`loop_unrolling` is applied last and *selectively*: unroll only the single hottest inner loop,
and only after fusion has removed the duplicate bodies. Unrolling a cold loop, or unrolling
the whole kernel, increases the footprint and makes the bottleneck worse. The test is
mechanical: compare `ptxas -v` code size and the NCU instruction-cache metrics
(`inst_fetch_throughput`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` for the table loads)
before and after each step, and keep the unroll factor only while fetch stalls fall.

## Applicable Scenarios
- high warp occupancy but low issue efficiency, with NCU showing instruction-fetch or
  instruction-cache stalls
- the kernel has several small loops over the same arrays, or a large branchy decision tree
  on the hot path
- a lookup table or coefficient array is read from global memory on every iteration
- the hot loop is short enough that a small unroll factor is affordable

## Code Example
```cuda
// Trim the static footprint of a hot elementwise pass:
// fuse the two loops, move the coefficient table to constant memory,
// and unroll only the fused inner loop.
#define N 4096
__constant__ float c_coeff[256];   // [constant_memory_usage]

__global__ void __launch_bounds__(256)
trimmed_pass(float* __restrict__ out, const float* __restrict__ in,
             const int* __restrict__ idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // [loop_fusion_optimization] one loop body computes both results:
    // the index math and the loop-control instructions are emitted once.
    float x = in[i];
    float y = x * x + 1.0f;
    out[i] = y * c_coeff[idx[i] & 255];
}

// Host: cudaMemcpyToSymbol(c_coeff, host_table, sizeof(host_table));

// The grid-stride form keeps one body for all iterations; unroll only the
// hot inner loop (factor 4), never the cold tail:
__global__ void __launch_bounds__(256)
trimmed_grid_stride(float* __restrict__ out, const float* __restrict__ in,
                    const int* __restrict__ idx, int n) {
    const int stride = gridDim.x * blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll 4
    for (; i < n; i += stride) {
        float x = in[i];
        out[i] = (x * x + 1.0f) * c_coeff[idx[i] & 255];
    }
}
```

## References
- Member strategy docs: strategies/loop_fusion_optimization.md, strategies/constant_memory_usage.md, strategies/loop_unrolling.md
- CUDA C++ Programming Guide §5.4 "Maximize Instruction Throughput" (instruction cache and fetch behavior)
- CUDA C++ Programming Guide §10.2.5.1 "Constant Memory" (`__constant__` and the constant cache)
- CUDA C++ Best Practices Guide §12.1 "Arithmetic Instructions" (loop unrolling and code size)
