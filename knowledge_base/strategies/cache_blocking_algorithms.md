# cache_blocking_algorithms

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth / cache efficiency (L1/L2 cache hit rate)

## Principle

Cache blocking (also called tiling) is the classic cache optimization technique. Its core idea is:
partition a large dataset into small tiles that fit into the fast caches (shared memory / L1 / L2),
so that the data in each tile can be **reused**, reducing the number of accesses to global memory.

A naive algorithm (e.g., the triple-loop GEMM) performs O(N³) global memory accesses, because every
inner iteration re-reads data. With blocking:
- once a tile is loaded from global memory into shared memory / L1, it can be reused across many
  compute iterations
- global memory traffic drops from O(N³) to O(N³ / sqrt(cache_size))
- the ratio of compute to memory accesses (arithmetic intensity) improves significantly

Cache blocking is the **first-priority optimization** for memory-bandwidth-bound kernels; almost every
high-performance GPU kernel (GEMM, convolution, attention, FFT, etc.) is built on blocked algorithms.

## Applicable Scenarios

- Memory-bandwidth-bound kernels: NCU shows DRAM throughput near peak while Compute throughput is low
- Data has **temporal locality**: the same data is accessed multiple times (e.g., rows of A and columns
  of B in matrix multiplication)
- Multi-dimensional loop nests whose inner loops traverse large datasets
- Typical applications: GEMM, convolution, matrix transpose, stencil, sparse MV, attention score computation, etc.

## Implementation Notes

1. **Determine the blocking dimensions**:
   - 2D blocking: GEMM (M, N, K tiles), convolution (OH, OW, KH, KW tiles)
   - 1D blocking: vector reduction, 1D stencil
2. **Choose the tile size**:
   - Must fit the shared memory size (typically 48 KB default, up to 164 KB per SM on sm_80, 228 KB per
     SM on sm_90, depending on architecture)
   - Consider warp alignment, bank conflicts, etc.
   - Common tiles: 32×32, 64×64, 128×128, etc. (powers of two, convenient for vectorization)
3. **Triple-loop blocking template (GEMM example)**:
   ```
   for m_tile in range(0, M, BM):
       for n_tile in range(0, N, BN):
           for k_tile in range(0, K, BK):
               load A[m_tile:m_tile+BM, k_tile:k_tile+BK] → shared
               load B[k_tile:k_tile+BK, n_tile:n_tile+BN] → shared
               compute C[m_tile:m_tile+BM, n_tile:n_tile+BN] += A_tile * B_tile
   ```
4. **Use shared memory as a manually managed cache**:
   - On GPUs, cache blocking is usually done explicitly with `__shared__`
   - Use `__syncthreads()` to keep the block consistent
5. **Multi-level blocking**:
   - Level 1: global → shared (block level)
   - Level 2: shared → register (warp/thread level, i.e., register tiling)
6. **Choose an appropriate tile shape**:
   - "Fat" tiles (large BM, small BK) vs "thin" tiles (small BM, large BK)
   - Adjust according to the A/B reuse ratio and the memory bandwidth characteristics

## Code Example

```cuda
// Basic blocked GEMM: C = A * B
// Uses shared memory for cache blocking
// Naive version O(N^3) global accesses → blocked version O(N^3 / BK) global accesses

#define BM 64   // tile size along M
#define BN 64   // tile size along N
#define BK 8    // tile size along K
#define TM 8    // M elements handled per thread (register tiling)
#define TN 8    // N elements handled per thread

__global__ void gemm_blocked(float* C, const float* A, const float* B,
                             int M, int N, int K) {
    __shared__ float sA[BM][BK];
    __shared__ float sB[BK][BN];

    int tx = threadIdx.x;  // 0..BN/TN - 1
    int ty = threadIdx.y;  // 0..BM/TM - 1

    int row = blockIdx.y * BM + ty * TM;
    int col = blockIdx.x * BN + tx * TN;

    float c[TM][TN] = {0.0f};  // C sub-tile in registers

    // Iterate over all K tiles
    for (int k = 0; k < K; k += BK) {
        // Load a tile of A into shared memory
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            int a_row = blockIdx.y * BM + ty * TM + i;
            int a_col = k + tx;
            if (a_row < M && a_col < K) {
                sA[ty * TM + i][tx] = A[a_row * K + a_col];
            } else {
                sA[ty * TM + i][tx] = 0.0f;
            }
        }

        // Load a tile of B into shared memory
        #pragma unroll
        for (int i = 0; i < BK / blockDim.y; i++) {
            int b_row = k + ty + i * blockDim.y;
            int b_col = blockIdx.x * BN + tx * TN;
            if (b_row < K && b_col < N) {
                sB[ty + i * blockDim.y][tx * TN + 0] = B[b_row * N + b_col + 0];
                sB[ty + i * blockDim.y][tx * TN + 1] = B[b_row * N + b_col + 1];
                // ... TN elements in total
            }
        }
        __syncthreads();

        // Compute: sA * sB → c (accumulate in registers)
        // BK outer iterations; each loads one row/column from shared memory
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[TM];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                a[i] = sA[ty * TM + i][kk];
            }
            float b[TN];
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                b[j] = sB[kk][tx * TN + j];
            }
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    c[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }

    // Write back the result
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            if (row + i < M && col + j < N) {
                C[(row + i) * N + col + j] = c[i][j];
            }
        }
    }
}
```

## Caveats

- **Tile size selection is critical**: too small means more global traffic and less benefit; too large
  means shared memory is insufficient and occupancy drops. Find the optimal balance point.
- **Bank conflicts**: blocking can introduce bank conflicts in the shared memory access pattern;
  combine with padding / swizzle techniques to resolve them
- **Boundary handling**: when M/N/K are not multiples of the tile size, handle the boundaries
  (masking / zero-padding)
- **Register tiling**: shared memory blocking alone is not enough; block at the register level too,
  otherwise shared memory bandwidth becomes the new bottleneck
- **Prefetch / double buffering**: use multi-stage pipelines (e.g., cp.async) to further hide memory latency
- The optimal blocking parameters (tile size, shape) are **strongly architecture-dependent** and must be
  tuned for the target GPU

## Runtime Pitfalls

- **Missing barrier before the next tile load** — removing the second __syncthreads lets the next iteration overwrite sA/sB while slower warps still read them, so the GEMM result becomes nondeterministic. Fix/check: keep a barrier after compute before reusing the buffers (or double-buffer) and run racecheck.
- **Edge tile leaves stale shared data** — on a K/M/N boundary the loader skips out-of-range elements without writing zeros, so compute multiplies values left over from the previous tile or uninitialized smem and edge outputs are wrong/NaN. Fix/check: zero-fill every skipped sA/sB element and test non-multiple dimensions.
- **Grid omits one block dimension** — launching with only ceil(N/BN) blocks leaves blockIdx.y at 0, so only the first BM rows of C are written and the rest keeps prior contents. Fix/check: launch dim3(ceil(N/BN), ceil(M/BM)) and validate a full-output checksum.
- **Oversized tiles and shared-memory limits** — enlarging BM/BN past the static shared-memory limit is a compile error; switching to dynamic smem past the default cap fails the launch with cudaErrorInvalidValue (1). Fix/check: opt in via cudaFuncSetAttribute and keep the tile within the device limit.
- **Register-tile spills** — the c[TM][TN] accumulators plus a[]/b[] exceed the register budget, so ptxas spills and the blocked kernel can be slower than the naive one. Fix/check: inspect ptxas -v spill counts and NCU local-memory traffic, and shrink TM/TN until spills disappear.
- **Shared-memory access becomes the bottleneck** — the sA/sB layout produces bank conflicts and scalar smem reads, so shared bandwidth replaces global bandwidth as the limiter. Fix/check: pad or swizzle the tiles and check shared bank-conflict and smem throughput metrics.

## References

- CUDA C++ Programming Guide §6.2.4 "Shared Memory"
- "The CUDA Handbook" by Nicholas Wilt (detailed blocking algorithms)
- Volkov & Demmel, "Benchmarking GPUs to Tune Dense Linear Algebra" (SC 2008)
- CUTLASS documentation: Tile / Threadblock / Warp blocking hierarchy
- BLIS paper: "BLIS: A Framework for Rapidly Instantiating BLAS Functionality"
  (blocking methodology from the CPU side; equally applicable on GPUs)
- Source anchor: CUDA C++ Programming Guide §6.2.4 "Shared Memory". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
