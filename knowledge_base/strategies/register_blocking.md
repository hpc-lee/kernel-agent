# register_blocking

## Overview
- Target architecture: all
- Bottleneck type: memory latency / shared memory bandwidth
- Expected gain: medium-high (typically 1.3x-2x; stacks even better with shared memory blocking)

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

## Code Example

```cuda
// GEMM with register blocking (each thread outputs TM x TN elements)
#define TILE_K 32
#define TM 8      // output rows per thread
#define TN 8      // output columns per thread
#define TILE_M (32)  // block rows = 32 / TM = 4 thread rows
#define TILE_N (32)  // block cols = 32 / TN = 4 thread cols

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
        // Cooperatively load the shared tile (each thread loads TM A elements
        // + TN B elements). Note: real implementations need finer load
        // assignment for coalescing; simplified here.
        if (threadIdx.y * TM + threadIdx.x < TILE_M &&
            k + threadIdx.x < K)
            sA[threadIdx.y * TM + threadIdx.x][threadIdx.x] =
                A[(row + threadIdx.x) * K + k + threadIdx.x];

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

## References

- CUDA C++ Programming Guide §10.39 "Maximum Number of Registers per Thread"
- CUDA C++ Best Practices Guide §10.2.7 "Registers"
- Programming Massively Parallel Processors, Chapter 18 "Numerical Considerations" (floating-point behavior)
- CUTLASS: threadblock_swizzle + thread / warp tile design
