# double_buffering

## Overview
- Target architecture: all
- Bottleneck type: memory latency (latency exposed by serialized load-then-compute)

## Principle

In tiled algorithms, the standard flow is: **load tile → compute tile → load next tile → compute next
tile**. Loading and computing are serialized; the compute units are idle during the load, and memory
latency is fully exposed.

**Double buffering (ping-pong buffering)** uses two independent buffers (usually two copies of the tile
in shared memory) to overlap loading and computing in time:
- While the compute units work on buffer A, the load units read the next tile into buffer B
- After buffer A is consumed, switch to buffer B for compute, while the tile after that is loaded
  into buffer A
- The two buffers alternate, creating a "ping-pong" effect; load latency is hidden by compute

Double buffering is a concrete form of prefetching (see prefetching_strategies); it differs in that it
specifically targets tile loading at the shared memory level and needs space for two buffers.

## Applicable Scenarios

- Tiled kernels: GEMM, convolution, stencil, FFT, and other per-tile workloads
- The current implementation serializes tile loading and computing (load first, then compute within
  each iteration)
- NCU shows high `long_scoreboard` stalls and there is still spare shared memory
- Memory latency is the dominant bottleneck, and the compute-to-load ratio is suitable (compute volume
  is enough to cover the load time)

## Implementation Notes

1. **Allocate two shared memory buffers**: turn the single tile buffer into two, i.e.,
   `__shared__ float sTile[2][TILE_M][TILE_K];`
2. **Load the first tile into buffer 0 initially**
3. **Enter the main loop, alternating reads/writes on the two buffers**:
   ```
   load(buffer[1-buf])     // asynchronously load the next tile into the other buffer
   __syncthreads()
   compute(buffer[buf])    // compute the current buffer (the other one is loading meanwhile)
   __syncthreads()
   buf = 1 - buf           // switch buffers
   ```
4. **Handle the tail**: the last tile has no "next" tile to load; compute it directly
5. **Make sure load and compute truly overlap**: the load instructions must be issued before the
   compute, and the compute volume must be large enough. If compute finishes quickly but the load has
   not arrived, double buffering gains little.

## Code Example

```cuda
// Double-buffered GEMM: same tiled structure as shared_memory_tiling.md, but the
// next tile's loads are issued BEFORE computing on the current tile, so the
// global loads of tile t+1 overlap the shared-memory compute of tile t.

#define TILE_SIZE 32

__global__ void matmul_double_buffer(float* C, const float* A, const float* B,
                                     int M, int N, int K) {
    __shared__ float sA[2][TILE_SIZE][TILE_SIZE];
    __shared__ float sB[2][TILE_SIZE][TILE_SIZE];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    // Load tile 0 into buffer 0
    int a_col = tx, b_row = ty;
    sA[0][ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
    sB[0][ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

    for (int t = 0; t < num_tiles; t++) {
        int cur = t & 1;        // buffer holding tile t
        int nxt = cur ^ 1;      // buffer receiving tile t+1

        // --- 1. Issue the loads of tile t+1 FIRST (into the other buffer) ---
        // These are global loads; the memory transactions are in flight while
        // the threads below compute on the already-resident tile t.
        if (t + 1 < num_tiles) {
            int a_c = (t + 1) * TILE_SIZE + tx;
            int b_r = (t + 1) * TILE_SIZE + ty;
            sA[nxt][ty][tx] = (row < M && a_c < K) ? A[row * K + a_c] : 0.0f;
            sB[nxt][ty][tx] = (b_r < K && col < N) ? B[b_r * N + col] : 0.0f;
        }

        // --- 2. Compute on tile t (buffer cur) ---
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += sA[cur][ty][k] * sB[cur][k][tx];
        }

        // --- 3. Barrier before the next iteration overwrites the buffer ---
        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}
```

## Caveats

- **Shared memory usage doubles**: double buffering needs twice the shared memory space. If the original
  implementation is already close to the shared memory limit, double buffering may lower occupancy and
  end up counterproductive. Use NCU to confirm how Achieved Occupancy changes.
- **Load/compute balance**: the effect of double buffering depends on whether the compute can fully cover
  the load time.
  - If compute time > load time: fully hidden; the gain approaches 2x (load time eliminated)
  - If compute time < load time: partially hidden; the gain equals the compute/load time ratio
- **Relation to cp.async**: on sm_80+, `cp.async` is a stronger technique than pure software double
  buffering — the copy is performed by a dedicated hardware engine and does not occupy warp instruction
  slots. Double buffering works on all architectures; cp.async is the architecture-specific enhancement.
- **Multi-stage pipelines**: double buffering is a 2-stage pipeline. If shared memory and the
  compute/load ratio allow, extend to 3, 4, or more stages (see the multi-stage pipeline example in
  cp_async_pipelining) to hide latency even deeper.
- **Synchronization points are mandatory**: `__syncthreads()` is required before switching buffers;
  otherwise some threads may still be reading old data while others start writing new data, causing a
  race condition.
- **Bank conflicts still matter**: each of the two buffers can have bank conflicts on its own; consider
  both when designing the access pattern.
- **The gain depends on the load path being the cheap part**: with plain `ld.global` loads
  through registers, the overlap hides *load latency* but the loads still occupy warp issue
  slots and registers. The technique pays off most when combined with `cp.async` (sm_80+,
  loads bypass registers entirely) or a hardware async copy path.
- **Issue order matters**: the loads of tile t+1 must appear BEFORE the compute of tile t in
  program order, otherwise the compiler may sink them and the overlap disappears (inspect the
  SASS to confirm). A manual register-mediated double buffer alone often yields ~1.0x because
  `nvcc -O3` already software-pipelines the single-buffer loop; combine with `cp.async`
  for real gains.

## Runtime Pitfalls

- **Missing barrier between reading and overwriting a tile** — warps still reading buffer A while other warps start loading the next tile into it produce intermittent wrong sums with no CUDA error. Fix/check: place `__syncthreads()` after the compute of a buffer and before the first write to that same buffer, and after the load before its compute.
- **Tail tile not zero-filled** — the last K-tile is usually partial; loading it with an unguarded index reads past A or B and raises `cudaErrorIllegalAddress` (700) or feeds garbage into the accumulator. Fix/check: predicate every load on the tile bounds and write 0.0f otherwise.
- **Doubled tiles cut residency** — the second buffer doubles per-block shared memory, so fewer blocks fit per SM and latency hiding can drop below the single-buffer version; with dynamic tiles the launch also fails with `cudaErrorInvalidValue` (1) when the doubled request exceeds the opt-in. Fix/check: compute twice the tile bytes, set the opt-in accordingly, and compare Achieved Occupancy before and after.
- **cp.async loads without a wait group** — if the loads are converted to `cp.async`, a plain `__syncthreads()` does not wait for the asynchronous copies, so compute reads unarrived data and produces intermittent wrong results. Fix/check: issue `cp.async.commit_group` and `cp.async.wait_group` before the compute instead of relying on the barrier alone.
- **Load/compute imbalance exposes the pipeline** — when the compute of a tile is shorter than its load, the next buffer arrives late and the kernel shows the same stalls as the single-buffer version with no error. Fix/check: compare first-iteration and steady-state stall reasons in NCU, and add pipeline stages or restructure the tile if compute cannot cover the load.
- **Bank conflicts replicated in both buffers** — the two buffers preserve the same conflicting access pattern, so stalls scale with the doubled traffic and consume the overlap gain. Fix/check: pad the leading dimension of both arrays or apply the same swizzle to both.

## References

- CUDA C++ Best Practices Guide §10.2.3 "Shared Memory" (double buffering optimization)
- "Programming Massively Parallel Processors", Chapter 6 "Performance Considerations"
- CUTLASS: pipelined threadblock tile iterator (multi-stage double/multi-buffer implementation)
- CUDA C++ Programming Guide §6.2.4 "Shared Memory"
- Source anchor: CUDA C++ Best Practices Guide §10.2.3 "Shared Memory". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/collective/sm80_mma_multistage.hpp`.
