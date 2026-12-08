# hierarchical_tiling

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency (underused memory hierarchy)

## Principle

GPUs have a multi-level memory hierarchy: registers -> shared memory -> L1 cache -> L2 cache -> global memory, with each level differing from the next by about an order of magnitude in capacity and latency. Hierarchical tiling partitions the problem data into tiles that fit each memory level, so that data is reused as much as possible in the fastest storage and accesses to higher-latency levels are reduced.

A typical three-level tiling scheme:

1. **Register tiling**: each thread holds a small tile (e.g. 4x4 or 8x8) in registers and reuses it. Register access latency is about 1 cycle.

2. **Shared memory tiling**: each block loads a larger tile into shared memory, shared by all threads of the block. Shared memory latency is about 10-20 cycles.

3. **L2 / Global tiling**: grid-level tiling; each block processes one global tile, reusing overlapping data between neighboring blocks through the L2 cache.

The core of hierarchical tiling is the locality principle of compute vs. memory access: the more inner (smaller) a tile is, the higher its data reuse rate and the faster the storage should be; outer tiles handle the interaction with the next memory level.

## Applicable Scenarios

- Matrix operations (GEMM, matrix transpose, convolution) with O(N^3) compute / O(N^2) memory traffic
- Multi-dimensional stencil computations
- The current implementation uses only a single level of tiling (e.g. shared memory only), with insufficient register reuse
- Memory bandwidth or latency is the main bottleneck
- NCU shows heavy global memory traffic and low shared memory utilization

## Implementation Notes

1. **Register tiling**:
   - Each thread processes an MxN set of output elements (e.g. 4x4, 8x8)
   - Data lives in local variables (registers)
   - Use `#pragma unroll` to unroll inner loops
2. **Shared memory tiling**:
   - Each block loads a KxK tile into shared memory
   - Use double buffering or cp.async pipelines to overlap loading and compute
   - Watch out for bank conflicts (padding, transposed access patterns)
3. **Global / L2 tiling**:
   - Choose appropriate grid size and tile dimensions
   - Exploit the spatial locality of the L2 cache
   - Consider L2 reuse when neighboring blocks share data
4. **Tile size selection**:
   - Register tile: limited by the register count, usually 4x4 to 16x16
   - Shared memory tile: limited by shared memory, usually 32x32 to 128x128
   - Global tile: adjusted to the problem size and L2 capacity
5. **Nest from the outermost to the innermost level**: the outermost loop is over K tiles (global->shared), the middle is the MMA/warp tile, and the innermost is the thread tile (registers)

## Code Example

```cuda
// Simplified hierarchical tiling GEMM example
#define BM 128   // block M tile
#define BN 128   // block N tile
#define BK 32    // block K tile
#define TM 8     // thread M tile (registers)
#define TN 8     // thread N tile (registers)

__global__ void hierarchical_gemm(float* C, const float* A, const float* B,
                                   int M, int N, int K) {
    __shared__ float sA[BM][BK];
    __shared__ float sB[BK][BN];

    int tid = threadIdx.x;
    int tx = tid % (BN / TN);  // thread position along N
    int ty = tid / (BN / TN);  // thread position along M

    // C tile in registers (TM x TN = 8 x 8 = 64 elements per thread)
    float c_reg[TM][TN] = {0};

    int a_row = ty * TM;
    int b_col = tx * TN;

    for (int k = 0; k < K; k += BK) {
        // Load A tile into shared memory
        for (int i = tid; i < BM * BK; i += blockDim.x) {
            int r = i / BK;
            int c = i % BK;
            sA[r][c] = A[(blockIdx.y * BM + r) * K + k + c];
        }
        // Load B tile into shared memory
        for (int i = tid; i < BK * BN; i += blockDim.x) {
            int r = i / BN;
            int c = i % BN;
            sB[r][c] = B[(k + r) * N + blockIdx.x * BN + c];
        }
        __syncthreads();

        // Register-level M x N x K tile computation
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            // Each thread loads one row of A and one column of B (vectorized)
            float a_vec[TM];
            float b_vec[TN];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                a_vec[i] = sA[a_row + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; j++)
                b_vec[j] = sB[kk][b_col + j];

            // Outer-product accumulation (TM x TN FMAs)
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    c_reg[i][j] += a_vec[i] * b_vec[j];
        }
        __syncthreads();
    }

    // Write the register tile back to global memory
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int row = blockIdx.y * BM + a_row + i;
            int col = blockIdx.x * BN + b_col + j;
            if (row < M && col < N) {
                C[row * N + col] = c_reg[i][j];
            }
        }
    }
}
```

## Caveats

- An overly large register tile lowers occupancy (too many registers per thread)
- An overly large shared memory tile can cause bank conflicts or lower occupancy
- Tile sizes need careful tuning; the optimal values differ by architecture
- More tiling levels mean more complexity and harder debugging
- Watch synchronization between levels (`__syncthreads()` etc.)
- On sm_80+, `cp.async` can further accelerate data movement into shared memory
- On sm_90+, TMA (Tensor Memory Accelerator) can perform multi-dimensional tile transfers in hardware

## Runtime Pitfalls

- **Edge tiles loaded without bounds checks** — the shared-memory loads index A and B directly, so a matrix dimension that is not a tile multiple reads past the allocation and raises `cudaErrorIllegalAddress` (700). Fix/check: predicate every global load on the row and column bounds and fill shared memory with zero otherwise, as is already done for the output store.
- **Block shape does not match the tile-to-thread mapping** — the kernel derives thread coordinates from a flat thread index assuming a specific block shape; launching with another shape leaves output tiles uncomputed or maps threads outside their tile, silently producing wrong results. Fix/check: assert the launch shape against the mapping used to compute the coordinates, and validate a small output against a reference.
- **Missing barrier before reusing a shared tile** — the next K-iteration overwrites the shared tiles while some warps are still reading them, giving intermittent incorrect accumulations with no CUDA error. Fix/check: keep `__syncthreads()` after the compute and before the next load, and after the load before the compute.
- **Register tile exceeds the register budget** — a large per-thread accumulator tile plus the load vectors spills to local memory, and the kernel runs far below the compute peak with no error. Fix/check: check `-Xptxas=-v` register and local-memory usage, reduce the thread tile, or add `__launch_bounds__` and re-measure.
- **Column access into a row-major shared tile causes bank conflicts** — reading a tile column with a stride that is a multiple of the bank count maps many lanes to the same bank, so shared-memory stalls dominate with no error. Fix/check: pad the leading dimension or swizzle the tile layout, and confirm the change with the NCU shared-memory metrics.

## References

- CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies"
- CUDA C++ Programming Guide §20.4.3 "Shared Memory" (bank organization and access patterns)
- CUDA C++ Best Practices Guide §11.4 "Effects of Shared Memory" (shared memory optimization)
- CUDA C++ Best Practices Guide §10 "Memory Optimizations"
- CUTLASS library: production-quality hierarchical tiling (thread block tile / warp tile / instruction tile)
- Source anchor: CUDA C++ Programming Guide §10.27 "Asynchronous Data Copies". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
