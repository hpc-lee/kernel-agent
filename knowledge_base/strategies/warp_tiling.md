# warp_tiling

## Overview
- Target architecture: all (warp tiling is a general hierarchical tiling technique for GEMM/convolution)
- Applicable SM: all
- Bottleneck type: compute throughput / shared memory bandwidth (work distribution and data reuse among warps within a CTA)

## Principle

In tiled matrix multiplication, a CTA (thread block) is responsible for one large output tile
(e.g., 128x128). This large tile is further split into smaller warp tiles, and each warp computes
one of the sub-tiles independently. This is **warp tiling** -- partitioning the output space at
warp granularity.

Warp tiling serves three key purposes:
1. **Sharing A/B operands**: warps in the same row share the A tile's column data; warps in the
   same column share the B tile's row data, reducing duplicate shared memory reads
2. **Improving ILP**: MMA operations of different warp tiles are independent, so the scheduler
   can switch between warps and hide the latency of a single MMA instruction
3. **Matching hardware granularity**: Tensor Cores work at warp granularity (`mma.sync` is a
   warp-level instruction, `wgmma.mma_async` is warpgroup-level); the warp tile size should align
   with the hardware granularity

A typical layout: CTA output 128x128, 8 warps arranged as 2x4 (2 rows, 4 columns), each warp
handling a 64x32 output. On each K step, warps in the same row share the same A data and warps
in the same column share the same B data.

## Applicable Scenarios

- GEMM / convolution / attention and other matrix-multiply-shaped kernels
- A CTA contains multiple warps and the output tile must be partitioned to maximize data reuse
- Register tiling is already used, but the CTA-level warp layout is not yet optimized
- NCU shows shared memory bank conflicts or high shared-load throughput

## Implementation Notes

1. Decide the CTA output tile size (M_TILE x N_TILE):
   - Typical: 128x128 or 128x256 on sm_80; 128x128 ~ 256x128 on sm_90+
   - Larger -> higher operand reuse, but more shared memory usage
2. Decide the warp grid (WARP_ROWS x WARP_COLS):
   - Total warps = WARP_ROWS x WARP_COLS = CTA size / 32
   - 128 threads (4 warps) -> 2x2 or 1x4 or 4x1
   - 256 threads (8 warps) -> 2x4 or 4x2 or 1x8
3. Each warp's output tile size:
   - warp_M = M_TILE / WARP_ROWS
   - warp_N = N_TILE / WARP_COLS
   - Must be an integer multiple of the Tensor Core shape (e.g., a multiple of 16)
4. Warp ID to coordinate mapping:
   ```
   warp_id = threadIdx.x / 32;
   warp_row = warp_id / WARP_COLS;   // row index, corresponds to the M direction
   warp_col = warp_id % WARP_COLS;   // column index, corresponds to the N direction
   ```
5. Cooperative shared memory loading:
   - All warps' threads jointly load the A and B shared memory tiles
   - Each warp reads the A rows and B columns it needs from shared memory
   - Warps in the same row read the same A row data (implicitly shared through shared memory)
6. Combine with register tiling: inside each warp, further expand into register sub-tiles (e.g.,
   2x2 MMA fragments per warp), forming the three-level tiling
   "CTA tile -> warp tile -> register tile"

## Code Example

```cuda
#include <mma.h>
using namespace nvcuda;

// Configuration example: CTA 128x128 output, 8 warps, 2 rows x 4 columns
// Each warp handles a 64x32 output tile
#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 32
#define WARP_ROWS 2
#define WARP_COLS 4
#define WARP_M (BLOCK_M / WARP_ROWS)   // 64
#define WARP_N (BLOCK_N / WARP_COLS)   // 32
#define MMA_M 16
#define MMA_N 16
#define MMA_K 16

// register tile per warp: WARP_M/MMA_M x WARP_N/MMA_N
// = 4 x 2 = 8 MMA fragments
#define REGMMA_M (WARP_M / MMA_M)   // 4
#define REGMMA_N (WARP_N / MMA_N)   // 2

__global__ void warp_tiled_gemm(
    const half* A, const half* B, float* C,
    int M, int N, int K
) {
    __shared__ half sA[BLOCK_K][BLOCK_M];
    __shared__ half sB[BLOCK_K][BLOCK_N];

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warp_row = warp_id / WARP_COLS;   // 0..WARP_ROWS-1
    int warp_col = warp_id % WARP_COLS;   // 0..WARP_COLS-1

    // each warp holds REGMMA_M x REGMMA_N accumulator fragments
    wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float>
        c_frag[REGMMA_M][REGMMA_N];

    #pragma unroll
    for (int i = 0; i < REGMMA_M; i++)
        #pragma unroll
        for (int j = 0; j < REGMMA_N; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    // main K loop
    for (int k_tile = 0; k_tile < K; k_tile += BLOCK_K) {
        // all threads cooperatively load the A/B shared memory tiles
        // ... (load sA and sB) ...
        __syncthreads();

        // inner K loop: for each K step, load the A and B fragments and
        // run the MMA on all register tiles
        #pragma unroll
        for (int k = 0; k < BLOCK_K; k += MMA_K) {
            wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major>
                a_frag[REGMMA_M];
            wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::row_major>
                b_frag[REGMMA_N];

            // load the A fragments this warp needs (REGMMA_M of them)
            #pragma unroll
            for (int i = 0; i < REGMMA_M; i++) {
                int a_m = warp_row * WARP_M + i * MMA_M;
                wmma::load_matrix_sync(a_frag[i], &sA[k][a_m], BLOCK_M);
            }

            // load the B fragments this warp needs (REGMMA_N of them)
            #pragma unroll
            for (int j = 0; j < REGMMA_N; j++) {
                int b_n = warp_col * WARP_N + j * MMA_N;
                wmma::load_matrix_sync(b_frag[j], &sB[k][b_n], BLOCK_N);
            }

            // outer-product MMA: REGMMA_M * REGMMA_N independent mma_sync calls
            #pragma unroll
            for (int i = 0; i < REGMMA_M; i++)
                #pragma unroll
                for (int j = 0; j < REGMMA_N; j++)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }

    // write back: store the register-tile results to global memory
    int c_m_base = blockIdx.y * BLOCK_M + warp_row * WARP_M;
    int c_n_base = blockIdx.x * BLOCK_N + warp_col * WARP_N;
    #pragma unroll
    for (int i = 0; i < REGMMA_M; i++)
        #pragma unroll
        for (int j = 0; j < REGMMA_N; j++)
            wmma::store_matrix_sync(
                &C[(c_m_base + i * MMA_M) * N + (c_n_base + j * MMA_N)],
                c_frag[i][j], N, wmma::mem_row_major);
}
```

## Caveats

- The warp grid shape (WARP_ROWS x WARP_COLS) affects the A/B reuse ratio and the shared memory
  access pattern; tune it to the problem shape (M/N ratio): M-dominated problems want more rows,
  N-dominated problems want more columns
- The warp tile size must be an integer multiple of the MMA shape, otherwise boundary handling
  gets complicated
- The A/B layout in shared memory affects bank conflicts: whether A is stored column-major or
  row-major must match the warp row/column access pattern; pad when necessary
- The thread-to-data mapping must keep loads coalesced (consecutive threads access consecutive
  global memory)
- Warp tiling and register tiling are hierarchical: the best results come from using both;
  doing only one is unlikely to reach peak performance
- The optimal configuration is architecture-dependent: the best warp tile sizes differ between
  sm_80 (A100), sm_90a (H100/H200), and sm_100a (B100/B200); benchmark the candidate
  warp-tile shapes on each architecture

## Runtime Pitfalls

- **Warp grid does not match block size** — when `blockDim.x/32` differs from `WARP_ROWS * WARP_COLS`, some sub-tiles are never computed or `warp_row` runs past `BLOCK_M`, leaving uninitialized output or raising cudaErrorIllegalAddress (700). Fix/check: static-assert the warp-grid product against the launch block size.
- **Warp tile not a multiple of the MMA shape** — `warp_M`/`warp_N` that are not integer multiples of the WMMA shape make `load_matrix_sync` read outside the intended sub-tile (garbage operands, silent wrong results) or trap with cudaErrorMisalignedAddress (716) when stride alignment breaks. Fix/check: assert divisibility and pad the shared tile when the problem dimension does not divide evenly.
- **Wrong leading dimension passed to `wmma`** — passing `BLOCK_M`/`BLOCK_N` when the actual shared-memory stride includes padding makes loads and stores read the wrong elements, silently corrupting C or faulting with cudaErrorMisalignedAddress (716). Fix/check: pass the real stride constant used to declare the tile.
- **Missing barriers around the shared tile** — overwriting `sA`/`sB` for the next K tile before all warps finish the current `load_matrix_sync`/MMA races and yields nondeterministic wrong output. Fix/check: keep the `__syncthreads()` after cooperative loads and before the next stage's writes.
- **Output coordinates from the wrong block index** — mapping `c_m_base`/`c_n_base` to `blockIdx.y`/`blockIdx.x` inconsistently with the grid layout sends `store_matrix_sync` outside the C allocation and raises cudaErrorIllegalAddress (700). Fix/check: derive both bases from the same grid mapping and bounds-check the store.
- **Store stride not equal to C's row stride** — `store_matrix_sync` with a leading dimension other than `N` writes rows at wrong offsets and corrupts neighboring rows with no CUDA error. Fix/check: always pass the actual row stride of C.

## References

- CUDA C++ Programming Guide §10.24 "Warp Matrix Functions"
  (the basis of warp-level MMA operations)
- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory"
  (shared memory tiling and bank-conflict optimization)
- CUTLASS: `include/cutlass/gemm/threadblock/mma_pipelined.h`
  (reference for CTA-level warp tiling)
- CUTLASS: `include/cute/arch/mma_sm80.hpp`, `mma_sm90.hpp`
  (TiledMMA warp/register tiling parameters per architecture)
- Source anchor: CUDA C++ Programming Guide §10.24 "Warp Matrix Functions". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/warp/mma_tensor_op.h`.
