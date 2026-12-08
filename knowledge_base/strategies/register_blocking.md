# register_blocking

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency / shared memory bandwidth

## Principle

Registers are the fastest storage level on the GPU, with near-zero-cycle latency and the
highest bandwidth. If a data element is read repeatedly during computation (for example, in
GEMM a thread computes multiple elements of the output matrix and the same row of A is used
many times), keeping it in registers eliminates the repeated loads entirely — reducing both
shared memory accesses and instruction count.

The idea of **register blocking / register tiling**:
- Each thread loads multiple data elements into registers at once (typically one row/column/
  block of its output tile)
- Loop iterations use the register values directly, without re-reading from shared/global memory
- The typical pattern is "each thread outputs TMxTN elements", where each thread holds TM row
  elements of A and TN column elements of B, so only K/TILE_K loads are needed across the K loop

Register blocking is usually combined with shared memory blocking: shared memory solves data
reuse at the thread block level, register blocking solves reuse within a single thread.
Their combination is the standard recipe for high-performance GEMM/convolution.

## Applicable Scenarios

- Each thread outputs multiple result elements (output tile per thread) and operands are read
  repeatedly during computation
- Shared memory blocking is already in use, but shared memory bandwidth or latency is still a
  bottleneck
- High compute-to-memory ratio with modest register pressure (the kernel does not suffer a
  sharp occupancy drop from too many registers)
- NCU shows `short_scoreboard` or shared memory throughput becoming the bottleneck

## Implementation Notes

1. **Determine the per-thread output tile size**: common choices are 4x4, 8x8, 8x4, i.e., each
   thread computes TMxTN elements of the output matrix. The larger TM and TN, the higher the
   register reuse, but also the more registers consumed.
2. **Declare register arrays**: use local arrays (placed in registers automatically if not too
   large) or multiple scalar variables for result accumulators and intermediate operands.
   E.g., `float Cacc[TM][TN] = {0};`
3. **Load TM elements of A and TN elements of B per K iteration**: one row of A maps to TM
   output rows and one column of B maps to TN output columns, then perform TM*TN multiply-
   accumulates.
4. **Combine with shared memory**: A and B tiles live in shared memory; each thread reads its
   TM A-row elements and TN B-column elements from shared memory into registers.
5. **`#pragma unroll`**: unroll both the inner K loop and the TMxTN multiply-accumulate loop
   to eliminate loop overhead and let the compiler schedule instructions better.
6. **Write back at the end**: write the TMxTN results to global memory after the loop.
7. **Size the GEMM subtile hierarchy**: choose a per-warp output subtile (e.g. 16x16 for low
   register use, 32x32 or 64x32 for higher reuse) and partition a CTA tile such as 128x128
   among the warps. A warp computing a 64x64 subtile reads only 64 A elements and 64 B
   elements per K step for 4096 FMAs, so each operand is reused about 64 times.
8. **Tensor-core variant**: load the A/B fragments for the subtile and issue `mma.sync` for
   every output position; the register tile is the accumulator fragment. Keep enough
   independent accumulators in flight to hide MMA latency.

## Code Example

```cuda
// GEMM with register blocking (each thread outputs TM x TN elements)
#define TILE_K 32
#define TM 8   // output rows per thread
#define TN 8   // output columns per thread
#define TILE_M (32)   // block rows = 32 / TM = 4 thread rows
#define TILE_N (32)   // block cols = 32 / TN = 4 thread cols

__global__ void gemm_regblock(float* C, const float* A, const float* B,
                              int M, int N, int K) {
    // Per-thread output start position
    int row = blockIdx.y * TILE_M + threadIdx.y * TM;
    int col = blockIdx.x * TILE_N + threadIdx.x * TN;

    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sB[TILE_K][TILE_N];

    // Accumulators in registers
    float c[TM][TN] = {0.0f};
    float a[TM];
    float b[TN];

    for (int k = 0; k < K; k += TILE_K) {
        // Cooperatively load the FULL shared tiles with a grid-stride sweep over
        // the tile elements (all 16 threads cover all TILE_M*TILE_K and
        // TILE_K*TILE_N elements; out-of-range positions are zero-padded).
        // (Real implementations assign contiguous 16-byte chunks per thread
        // for coalescing; this linear sweep is correct but not optimal.)
        for (int i = threadIdx.y * blockDim.x + threadIdx.x;
             i < TILE_M * TILE_K; i += blockDim.x * blockDim.y) {
            int r = i / TILE_K, cc = i % TILE_K;
            int gr = blockIdx.y * TILE_M + r, gc = k + cc;
            sA[r][cc] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        for (int i = threadIdx.y * blockDim.x + threadIdx.x;
             i < TILE_K * TILE_N; i += blockDim.x * blockDim.y) {
            int r = i / TILE_N, cc = i % TILE_N;
            int gr = k + r, gc = blockIdx.x * TILE_N + cc;
            sB[r][cc] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        // K-direction iteration: read shared into registers, then TM*TN FMAs
        #pragma unroll
        for (int i = 0; i < TILE_K; i++) {
            // Load TM A elements into registers
            #pragma unroll
            for (int m = 0; m < TM; m++)
                a[m] = sA[threadIdx.y * TM + m][i];

            // Load TN B elements into registers
            #pragma unroll
            for (int n = 0; n < TN; n++)
                b[n] = sB[i][threadIdx.x * TN + n];

            // TM x TN multiply-accumulate
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    c[m][n] += a[m] * b[n];
        }
        __syncthreads();
    }

    // Write back TM x TN results
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            if (row + m < M && col + n < N)
                C[(row + m) * N + col + n] = c[m][n];
}
```

## Caveats

- **Register usage and occupancy**: the larger TMxTN, the more registers per thread. Past a
  threshold, the number of resident warps per SM drops, occupancy falls, and performance may
  suffer. Use `--ptxas-options=-v` to check register usage and NCU to check Achieved Occupancy.
- **Register spilling**: if the local arrays are too large, the compiler spills them to local
  memory (i.e., global memory), which hurts performance. Watch for "spilled bytes" in the
  ptxas output.
- **Cooperation with shared memory**: register blocking is usually a second-level optimization
  on top of shared memory blocking, not used alone. Use it standalone only when the data is
  small enough to fit entirely in registers.
- **Complexity of load assignment**: the shared memory load scheme in the example above is
  simplified; high-performance implementations have each thread load consecutive bytes
  (e.g., 16 bytes) to ensure coalescing and avoid bank conflicts — the load pattern needs
  careful design.
- **FP16/BF16 WMMA/Tensor Core**: if the target is Tensor Cores, use `wmma` or `mma` PTX
  instructions; register blocking then shows up as fragments (A fragment / B fragment /
  C fragment).

## Runtime Pitfalls

- **Accumulator tile spills to local memory** — the TMxTN `c` array plus the `a[]`/`b[]` operand arrays push past the per-thread register ceiling, so ptxas spills them and the kernel slows sharply with local load/store traffic. Fix/check: compile with `-Xptxas=-v` and watch spill stores/loads and stack frame, then shrink TM/TN or split the tile.
- **Occupancy collapse from an oversized tile** — raising TM/TN for more reuse raises registers per thread until fewer warps are resident, so latency hiding fails even though shared loads dropped. Fix/check: cap with `__launch_bounds__` and verify achieved occupancy plus `cudaOccupancyMaxActiveBlocksPerMultiprocessor` against the smaller-tile version.
- **Shared tile overwritten while still being read** — omitting the second `__syncthreads()` before the next k iteration lets fast warps refill sA/sB while slow warps still consume them, producing intermittently wrong C with no API error. Fix/check: barrier after the TMxTN loop (or double-buffer the tiles) and test with compute-sanitizer racecheck.
- **Stale or out-of-range tile loads at the edges** — the simplified cooperative load indexes `sA[threadIdx.y * TM + threadIdx.x][threadIdx.x]`, which runs past TILE_M and reads A beyond K on a partial tile, silently corrupting sA and C. Fix/check: use one linear load index over the tile with bounds guards and zero-fill the holes.
- **Misaligned vector loads in the tile copy** — converting the sA/sB fill to float4 while the tile base or K offset is not 16-byte aligned raises cudaErrorMisalignedAddress (716) at the next synchronization. Fix/check: align the shared arrays and K strides, or fall back to scalar loads for unaligned edges.

## References

- CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread"
- CUDA C++ Best Practices Guide §10.2.7 "Registers"
- Programming Massively Parallel Processors, Chapter 18 "Numerical Considerations" (floating-point behavior)
- CUTLASS: threadblock_swizzle + thread / warp tile design
- Source anchor: CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
