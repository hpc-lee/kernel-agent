# shared_memory_latency_blocking

## Overview
- Target architecture: all
- Bottleneck type: memory latency / memory bandwidth
- Expected gain: high (2x-10x for compute-intensive kernels)

## Principle

Global memory latency is hundreds of cycles, while shared memory latency is only a few cycles
and on the same order as the register file. If each data element is used multiple times,
reading it from global memory repeatedly wastes most cycles waiting on memory.

The core idea of **shared memory blocking / tiling**:
- Load a tile of data from global memory into on-chip shared memory in one pass
- All subsequent repeated accesses to that tile go through shared memory, dropping latency
  from hundreds of cycles to a few
- DRAM accesses drop from O(N^3) (typical GEMM) to O(N^2/TILE), with latency and bandwidth
  pressure reduced proportionally

This is one of the most classic and highest-return techniques in CUDA optimization, and
nearly every compute-intensive kernel relies on it.

## Applicable Scenarios

- High compute-to-memory ratio (high arithmetic intensity) with clear data reuse
  (GEMM, convolution, stencil)
- Spatial locality: data in a small region is accessed multiple times by threads of the same
  thread block
- NCU shows `long_scoreboard` stalls dominating; Memory Throughput is not high but latency is
- Regular access patterns that can be partitioned into tiles

## Implementation Notes

1. **Choose the tile size**: based on shared memory capacity and compute needs (common:
   32x32, 64x64, 128x128). Larger tiles give more data reuse but use more shared memory,
   possibly lowering occupancy.
2. **Allocate `__shared__` buffers**: declare `__shared__ float sTile[TILE_M][TILE_K];` in
   the kernel
3. **Cooperate on the load**: threads of the block copy one global memory tile into shared
   memory together; each thread copies several consecutive bytes to ensure coalesced access
4. **`__syncthreads()` synchronization**: barrier once after the load so every thread sees
   the full tile before computing
5. **Advance tile by tile in a loop**: outer loop moves tile by tile; each round is
   load -> sync -> compute -> sync (also needed before overwriting on write-back)
6. **Boundary handling**: when the data dimensions are not divisible by the tile size, the
   tail elements need conditional checks or padding

## Code Example

```cuda
// Basic GEMM with shared memory blocking (C = A * B)
#define TILE_M 32
#define TILE_N 32
#define TILE_K 32

__global__ void gemm_shared(float* C, const float* A, const float* B,
                            int M, int N, int K) {
    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;

    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sB[TILE_K][TILE_N];

    float sum = 0.0f;

    for (int k = 0; k < K; k += TILE_K) {
        // Cooperatively load A's tile (TILE_M x TILE_K)
        if (row < M && k + threadIdx.x < K)
            sA[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0f;

        // Cooperatively load B's tile (TILE_K x TILE_N)
        if (k + threadIdx.y < K && col < N)
            sB[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * N + col];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();  // wait for the tile load to finish

        // Compute on shared memory (low latency)
        #pragma unroll
        for (int i = 0; i < TILE_K; i++)
            sum += sA[threadIdx.y][i] * sB[i][threadIdx.x];

        __syncthreads();  // wait until all reads finish before overwriting shared next round
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

// Launch: blockDim = (TILE_N, TILE_M)
dim3 block(TILE_N, TILE_M);
dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
gemm_shared<<<grid, block>>>(C, A, B, M, N, K);
```

## Caveats

- **Bank conflicts**: shared memory is organized in banks; improper access patterns cause
  bank conflicts and serialization. Watch row/column direction in 2D array access; pad a
  column when necessary to avoid conflicts.
- **`__syncthreads()` placement**: once after the load and once after the compute; all
  threads in the block must reach the same synchronization point. Calling `__syncthreads()`
  inside a conditional branch is undefined behavior (may deadlock).
- **Tile size vs. occupancy trade-off**: more shared memory means fewer resident blocks per
  SM. Use NCU's Achieved Occupancy to check whether occupancy drops too much from shared
  memory limits.
- **Bounds-check overhead**: `if (row < M)` checks inside tiles can introduce branches.
  Negligible when the data size far exceeds the tile; near boundaries consider padding the
  input data to avoid branches.
- **Read-only data optimization**: if the tile is read-only, combine with `__ldg()` or
  texture memory to further improve load bandwidth.

## References

- CUDA C++ Programming Guide §10.2.3 "__shared__"
- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory"
- Programming Massively Parallel Processors, Chapter 5 "Performance Considerations"
- CUTLASS: tile-based GEMM architecture design
