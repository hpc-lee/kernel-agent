# prefetching_strategies

## Overview
- Target architecture: all (software prefetch); sm_80+ has hardware-accelerated cp.async
- Applicable SM: all
- Bottleneck type: memory latency

## Principle

GPUs hide memory latency through massive warp switching (TLP, Thread-Level Parallelism):
when a warp stalls waiting for a memory operation, the SM switches to another runnable warp.
But when the number of warps is insufficient (low occupancy) or the access pattern is irregular
(random access, pointer chasing), TLP cannot cover the full latency.

**Prefetching** is the idea of **issuing load instructions early so that memory latency
overlaps with computation**:
- **Software prefetch**: several instructions before the data is actually used, load the data
  into registers or shared memory, so it is ready when the computation needs it
- **next-tile prefetch**: in tiled algorithms, start loading the next tile while the current
  tile is still being computed — compute and load overlap in time
- **Hardware prefetch**: GPU L1/L2 caches have some hardware prefetch capability (mainly for
  consecutive strides), but it is of limited use for irregular patterns and needs explicit
  software prefetch as a complement

Prefetching does not reduce the total amount of memory traffic; it moves latency to the front
and overlaps it with useful computation, thereby reducing stalls from long-latency memory access.

## Applicable Scenarios

- NCU shows a high `long_scoreboard` stall share while Memory Throughput is not high
  (latency-bound rather than bandwidth-bound)
- Irregular or random memory access (graph algorithms, hash table lookups, sparse matrices),
  where hardware prefetch fails
- Occupancy is insufficient to hide all latency (low Achieved Occupancy)
- Tiled kernels where the current tile's compute can overlap with the next tile's load
- Loops where the addresses accessed by the next iteration are known in advance

## Implementation Notes

1. **Identify prefetch opportunities**: in loops or computation flows, find data that is
   "needed next, but whose address is known now". The address must be computable at the
   current point, otherwise prefetching is impossible.
2. **Granularity of software prefetch**:
   - **Register-level prefetch**: preload the global memory data needed by the next loop
     iteration into a register variable; the current iteration uses the old value, the next
     iteration directly uses the ready register
   - **Shared-memory-level prefetch**: load the next tile into shared memory first; when the
     current tile's compute finishes, switch immediately without waiting
   - **L2 prefetch**: for extremely irregular access, use PTX `prefetch.global.L2` (via
     inline assembly) to pull data into L2, not necessarily into registers
3. **Build a "sliding window" in the loop**:
   ```
   load(tile[0])
   for i in range(N-1):
       load(tile[i+1])   # prefetch the next
       compute(tile[i])  # compute the current (load already in flight)
   compute(tile[N-1])
   ```
4. **Use `__ldg` for read-only data**: `__ldg()` routes loads through the read-only data
   cache path, which does not contend with normal L1 loads.
5. **Control the prefetch distance**: prefetching too early wastes registers/cache; too late
   and it does not arrive in time. Generally use the minimum distance that covers the memory
   latency (tens to hundreds of instructions).
6. **Combine with dedicated threads/channels**: in more complex scenarios, use dedicated
   load threads or the cp.async hardware async copy engine for prefetching, fully decoupled
   from compute threads (see cp_async_pipelining).

## Code Example

```cuda
// Example 1: register-level software prefetch in a loop
// For a strided array access where compute and load can overlap
__global__ void prefetch_demo(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initial prefetch: load the first element first
    float curr = in[idx];

    // Grid-stride loop: every block covers a disjoint index range.
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) {
        int next_idx = i + stride;
        if (next_idx < N) {
            // Prefetch the next element (issue the load, don't use it yet)
            float next = in[next_idx];
            // Compute on curr (the load of next is in flight in the background)
            out[i] = curr * 2.0f + 1.0f;
            // Slide
            curr = next;
        } else {
            out[i] = curr * 2.0f + 1.0f;
            break;
        }
    }
}

// Example 2: next-tile prefetch (tiled matrix-vector multiply)
#define TILE 128
__global__ void tiled_prefetch(float* y, const float* A, const float* x, int N) {
    __shared__ float s_x_tile[2][TILE];  // double buffer: current + next
    int tid = threadIdx.x;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    // Prefetch tile 0
    s_x_tile[0][tid] = (tid < N) ? x[tid] : 0.0f;
    __syncthreads();

    int buf_idx = 0;
    for (int k = 0; k < N; k += TILE) {
        // Prefetch the next tile (while computing the current tile, the other buffer loads)
        int next_k = k + TILE;
        if (next_k < N) {
            s_x_tile[1 - buf_idx][tid] = (next_k + tid < N) ? x[next_k + tid] : 0.0f;
            // Note: this only issues the load; real "overlap" needs enough compute
            // in practice it should be interleaved with a sufficient amount of work
        }

        // Compute on the current tile
        #pragma unroll
        for (int j = 0; j < TILE; j++) {
            if (row < N)
                sum += A[row * N + k + j] * s_x_tile[buf_idx][j];
        }

        __syncthreads();
        buf_idx = 1 - buf_idx;  // switch buffer
    }

    if (row < N) y[row] = sum;
}
```

## Caveats

- **Prefetching increases register pressure**: holding an extra copy of "prefetched data"
  means more registers, which can lower occupancy and reduce the latency hiding from TLP.
  This is a trade-off.
- **The prefetch distance must be right**: too short and the data has not arrived when
  needed — prefetch is useless; too long and the data may be evicted from the limited L1
  cache, or register usage becomes too high.
- **The compiler may prefetch automatically**: with `-O3`, nvcc may automatically software
  pipeline regular loops. For irregular accesses (pointer jumps, indirect addressing) the
  compiler cannot help, and hand-written prefetch is needed.
- **Do not prefetch too much**: prefetch instructions themselves occupy instruction issue
  slots; excessive prefetching crowds out compute instructions. A prefetch/compute ratio of
  about 1:10 or less is typical.
- **Relationship with hardware mechanisms**:
  - For consecutive access, GPU L2 hardware prefetch is already working; software prefetch
    yields limited gains
  - For random access, software prefetch is clearly effective, but the hit rate depends on
    address prediction accuracy
  - On sm_80+, prefer `cp.async` — a hardware async copy that is stronger than pure software
    prefetch

## Runtime Pitfalls

- **Prefetch distance reads past the end** — Issuing `in[idx + distance]` without a bound check (common when the window is unrolled) makes the final iterations read beyond the allocation and raise cudaErrorIllegalAddress (700). Fix/check: guard `idx + distance < N` on every prefetch or pad the buffer to the prefetch distance.
- **Consuming an uninitialized prefetch register** — A prefetch guarded by `if (next_idx < N)` that skips the assignment leaves the register undefined, and the next iteration accumulates garbage into the output with no error. Fix/check: initialize the prefetch register to a neutral value or make the guard cover the consumer as well.
- **Uninitialized shared-memory tail** — Predicating the next-tile load with `if (next_k + tid < N)` and no else branch leaves the buffer tail unwritten while the compute loop still reads it, producing NaN or garbage. Fix/check: zero-fill the tile or use a ternary so out-of-range lanes write a neutral value.
- **Prefetch loop advancing by blockDim instead of the grid stride** — Starting from `blockIdx.x * blockDim.x + threadIdx.x` and stepping by `blockDim.x` makes every block traverse the same overlapping index range, so each element is written once per block and any non-idempotent update is applied repeatedly. Fix/check: step by `gridDim.x * blockDim.x` and bound the loop with `idx < N`.
- **Prefetch register pressure** — Holding a full next-tile copy in registers or increasing the prefetch distance raises register usage, which can cut occupancy and remove more latency hiding than the prefetch adds. Fix/check: measure `-Xptxas=-v` registers and achieved occupancy before and after adding the prefetch.
- **`__ldg` on data the kernel later writes** — Routing a prefetch through the read-only cache for a buffer the same kernel writes returns stale values (the path is non-coherent), so the output is silently wrong. Fix/check: use `__ldg` only for buffers never written in the kernel and drop `const __restrict__` from written pointers.

## References

- CUDA C++ Best Practices Guide §10.2.2 "L2 Cache" (L2 cache behavior, persistence, and hit-rate tuning)
- CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function" (__ldg)
- PTX ISA: `prefetch.global.L1` / `prefetch.global.L2` instructions
- The CUDA Handbook, Chapter 9 "Memory Optimizations"
- Volta Tuning Guide: "Memory Latency Hiding"
- Source anchor: CUDA C++ Best Practices Guide §10.2.2 "L2 Cache". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/transform/threadblock/predicated_tile_iterator.h`.
