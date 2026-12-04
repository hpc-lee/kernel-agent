# register_tiling_gemm

## Overview
- Target architecture: all (register tiling is a general technique for GEMM-like algorithms, applicable to all architectures)
- Bottleneck type: compute throughput / memory bandwidth (too many shared memory loads; operands not reused enough)

## Principle

In matrix multiply C = A x B + C, each A element is reused by B's entire row (N B elements)
and each B element is reused by A's entire column (M A elements). If operands are reloaded
from shared memory every time, shared memory bandwidth quickly becomes the bottleneck.

The core idea of register tiling: **keep a subtile of the output tile resident in registers
and reuse it across multiple iterations in the K dimension, reducing shared memory access
count**. Specifically, each warp computes an M_sub x N_sub subtile of C; after loading one
column of A (M_sub x 1) and one row of B (1 x N_sub) into registers, they pair with all MxN
multiply-accumulates for the current K step.

For example, a warp computing a 64x64 C tile reads only 64 A elements and 64 B elements from
shared memory per K step (128 reads total), yet performs 64 x 64 = 4096 FMAs. Each operand
element is reused 64 times, and counting both operand loads the reuse ratio improves from
roughly "2 reads per FMA" (no register tiling) to "1 read per 32 FMAs" — reducing shared
memory traffic by 64x (about two orders of magnitude).

Register tiling also brings natural ILP (instruction-level parallelism) benefits — multiple
independent accumulators can be in flight in the pipeline at the same time.

Source anchor: CUDA C++ Best Practices Guide §10.2.3 "Shared Memory". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/warp/mma_tensor_op.h`.

## Applicable Scenarios

- Compute-intensive kernels with a matrix-multiply shape: GEMM / convolution / attention
- The current implementation reloads all operands from shared memory for every MMA step
- NCU shows shared memory throughput near its limit, or a high stall share from the
  L1/Shared unit
- Tensor Cores (WMMA / MMA) are already used, but output subtile expansion has not been done

## Implementation Notes

1. Determine the per-warp output subtile shape (M_sub x N_sub):
   - Small tiles (e.g., 16x16): low register usage, high flexibility, but low reuse ratio
   - Large tiles (e.g., 64x64 or 128x128 / CTA): high reuse ratio, large register usage
   - Typical configuration: sm_80 GEMM often uses m32n32 or m64n32 per warp; a CTA-level
     128x128 output tile is partitioned among multiple warps
2. Organize accumulators:
   - Pre-allocate M_sub x N_sub fragments (or scalar variables) in registers
   - Initialize to zero with `wmma::fill_fragment` or scalar initialization
3. Data reuse in the K loop:
   - Each iteration loads one column of A (M_sub elements) and one row of B (N_sub elements)
   - Execute `C[i][j] += A[i] * B[j]` for all (i, j) combinations
   - Tensor Core version: load A and B fragments, issue mma_sync for all output positions
4. Typical tiling hierarchy (outer to inner):
   - Global memory tile (CTA level, e.g., 128x128xK)
   - Shared memory tile (CTA level, e.g., 128x8 or 8x128)
   - Register tile (warp level, e.g., 32x32 or 64x32)
5. Balance register pressure:
   - Larger output tiles use more registers and may lower occupancy
   - Verify occupancy stays in a reasonable range with NCU's
     `sm__warps_active.avg.pct_of_peak_sustained_active`
6. Combine with `#pragma unroll` on the inner K loop so the compiler can schedule
   instruction-level parallelism

## Code Example

```cuda
// Register-tiled GEMM: C = A * B with A (MxK) and B (KxN) row-major.
// A 256-thread block computes a 64x64 output tile. Each thread keeps a 4x4
// accumulator subtile in registers, so every K step needs only 4 A values +
// 4 B values from shared memory for 16 FMAs (16x operand reuse per thread).
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int THREADS = (BM / TM) * (BN / TN);  // 16 x 16 = 256

__global__ void __launch_bounds__(THREADS)
gemm_register_tiled(const float* __restrict__ A,
                    const float* __restrict__ B,
                    float* __restrict__ C,
                    int M, int N, int K)
{
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x % (BN / TN);   // thread column within the tile
    const int ty = threadIdx.x / (BN / TN);   // thread row within the tile
    const int row0 = blockIdx.y * BM + ty * TM;
    const int col0 = blockIdx.x * BN + tx * TN;

    // Per-thread output subtile lives in registers for the whole K loop.
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Cooperative global -> shared staging of the K-slice.
        for (int idx = threadIdx.x; idx < BM * BK; idx += THREADS) {
            const int r = idx / BK, c = idx % BK;
            const int gr = blockIdx.y * BM + r, gc = k0 + c;
            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        for (int idx = threadIdx.x; idx < BK * BN; idx += THREADS) {
            const int r = idx / BN, c = idx % BN;
            const int gr = k0 + r, gc = blockIdx.x * BN + c;
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        // Each K step: load TM + TN operands, issue TM*TN independent FMAs.
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a_reg[TM], b_reg[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a_reg[i] = As[ty * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();  // tile can be overwritten on the next k0 iteration
    }

    // Write the register subtile back to global memory.
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + i;
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = col0 + j;
            if (col < N) C[row * N + col] = acc[i][j];
        }
    }
}
```

## Caveats

- Register tiling increases register usage and may cause register spilling or lower occupancy;
  check per-thread register usage with `-Xptxas -v`
- The output tile shape must match Tensor Core instruction shapes (e.g., multiples of 16x16);
  mismatches make boundary handling complex and hurt performance
- Unroll the K loop moderately: too much unrolling increases code size and register pressure,
  too little hurts ILP
- Shared memory -> register loads must be aligned, consecutive accesses, otherwise bank
  conflicts or misalignment penalties may occur
- Accumulators in registers must eventually be written back to shared/global memory; account
  for write-back overhead in overall performance
- The optimal tile size varies by architecture and precision: the best configurations for
  A100 and H100 differ; tune via autotuning or reference CUTLASS

## Runtime Pitfalls

- **Fragment spill from the per-warp subtile** — M_SUB x N_SUB accumulators plus operand fragments exceed the register ceiling (accumulator fragments are especially large), so ptxas spills and local-memory traffic appears. Fix/check: shrink the subtile and re-check spill bytes with `-Xptxas=-v`.
- **Misaligned fragment loads** — `wmma::load_matrix_sync` requires a 32-byte-aligned mptr and an ldm that is a multiple of 16 bytes; a shared tile with a 4-byte-aligned base or an odd leading dimension raises cudaErrorMisalignedAddress (716) at the next sync. Fix/check: declare the shared arrays with `__align__(32)` and pad the leading dimension.
- **Partial tiles read past the buffer** — tiles whose M/N/K are not multiples of the 16x16x16 fragment shape make `load_matrix_sync` read beyond the shared or global tile, yielding garbage or cudaErrorIllegalAddress (700). Fix/check: zero-pad shared tiles to fragment multiples and mask the final tile.
- **Fragment layout mismatch** — loading a col-major B matrix with a row_major fragment (or storing with the wrong mem_*_major) silently computes a transposed product, so the kernel runs clean but fails numerical comparison. Fix/check: match the fragment layout to the stored layout and validate one 16x16 tile against a reference.
- **Shared tile rewritten before all warps consume it** — with several warps loading fragments from the same sA/sB, a missing barrier before the next K step lets one warp overwrite the tile another is still reading, giving intermittent wrong results. Fix/check: `__syncthreads()` after the mma step or double-buffer the K tiles.
- **Code bloat from full K unroll** — fully unrolling the K loop multiplies fragment liveness and instruction footprint, so ptxas spills or the instruction cache thrashes. Fix/check: unroll moderately (e.g. `#pragma unroll 2/4`) and watch spill bytes and instruction-fetch stalls.

## References

- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory" (overall shared memory and register
  reuse strategy)
- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions" (WMMA fragments and
  multi-fragment parallelism)
- CUTLASS: `include/cutlass/gemm/threadblock/` directory
  (MmaCore, MmaPipeline and other classes as register tiling implementation references)
- CUTLASS: `include/cute/tensor.hpp` (register tile abstraction in CuTe TiledMMA)
