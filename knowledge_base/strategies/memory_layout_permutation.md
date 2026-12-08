# memory_layout_permutation

## Overview
- Target architecture: all (TMA swizzle modes are architecture-specific; the layout concept is universal)
- Applicable SM: all
- Bottleneck type: memory latency / shared-memory bank conflicts / L2 bandwidth (layout mismatch with the hot access pattern)

## Principle

A layout is the mapping from logical indices to physical addresses. Performance is determined by whether that mapping matches the access pattern:

- In global memory, a layout decides which addresses a warp touches per instruction. Row-major storage with column-wise warp access fetches one useful element per 32-byte sector; a column-major or tiled layout makes the same access coalesced and consumes full L2 lines.
- In shared memory, a layout decides the bank index. A row-major `float tile[32][32]` read down a column maps all lanes to the same bank; a transposed, tiled, or swizzled layout spreads them across banks.

Layout permutation changes the storage order itself: AoS to SoA (or the reverse), row-major to column-major, NCHW to NHWC, and flat arrays to tiled/blocked layouts. It differs from padding and swizzling:

- **Padding** keeps the logical layout and inserts dummy elements at row boundaries.
- **Swizzling** keeps the logical array and applies an invertible address permutation (e.g. XOR) at access time.
- **Layout permutation** changes the data structure's storage order, usually at the producer or at the global-to-shared copy, so every consumer must index with the new layout.

The permutation is applied once at the boundary (host-side packing, a transpose kernel, or the load phase) and amortized over all subsequent reads. Row-major, column-major, NHWC/NCHW, and composed/swizzled layouts are all index maps: the producer applies the map once, and the consumer inverts it. TMA descriptors on sm_90+ encode the same layout and swizzle mode, so the host descriptor and the kernel's indexing must agree.

## Applicable Scenarios

- A warp accesses a multidimensional array along a dimension that is not contiguous in the current layout.
- NCU reports low global-memory coalescing, low L2 line utilization, or shared-memory bank conflicts tied to a known access path.
- Different consumers need different dimensions: one stage reads rows, the next reads columns.
- Data is produced in AoS form but consumed field-wise (or vice versa).
- A tiled or blocked layout removes repeated re-fetches of the same L2 lines.

## Implementation Notes

1. Identify the hot access path and the dimension that must be contiguous for a warp; choose the layout from that path, not from the source format.
2. Apply the permutation at the cheapest boundary: host packing, a dedicated transpose kernel, or the global-to-shared copy.
3. Update every access path — loads, stores, atomics, vectorized accesses, and epilogue writes — to the new index formula. One missed path corrupts data.
4. Keep the physical pitch explicit and pass it to every consumer; do not assume `rows * cols`.
5. For vectorized access, ensure the innermost dimension is contiguous and the base pointer is aligned to the vector width.
6. For shared memory, combine the permutation with padding or swizzling only when a single layout cannot remove all conflicts; verify with `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu.sum`.
7. For TMA, the `CUtensorMap` global dims/strides and the swizzle mode in the smem layout must describe the same permutation.

## Code Example

```cuda
// Example 1: AoS → SoA conversion, eliminating bank conflicts of array-of-structs access
//
// AoS layout (conflicts):
//   struct Particle { float x, y, z, w; };
//   __shared__ Particle particles[1024];
//   Thread tid reads particles[tid].x → addresses are 16 bytes apart
//   (stride of 4 words): banks 0, 4, 8, ..., 28 repeat every 8 threads
//   → 4-way bank conflict
//
// SoA layout (conflict-free):
//   __shared__ float px[1024], py[1024], pz[1024], pw[1024];
//   Thread tid reads px[tid] → consecutive access, no conflict

// Global memory stores AoS; shared memory stores SoA
struct ParticleAoS {
    float x, y, z, w;
};

__global__ void soa_optimized_kernel(ParticleAoS* particles_in, int N) {
    __shared__ float sx[1024];   // SoA: x coordinates in a separate array
    __shared__ float sy[1024];   // SoA: y coordinates in a separate array
    __shared__ float sz[1024];   // SoA: z coordinates in a separate array
    __shared__ float sw[1024];   // SoA: w coordinates in a separate array

    int tid = threadIdx.x;

    // global (AoS) → shared (SoA) conversion
    if (tid < 1024 && tid < N) {
        ParticleAoS p = particles_in[tid];
        sx[tid] = p.x;   // consecutive writes, no conflicts
        sy[tid] = p.y;
        sz[tid] = p.z;
        sw[tid] = p.w;
    }
    __syncthreads();

    // Compute: access by field, consecutive and conflict-free
    // Each thread accesses sx[i], sy[i], sz[i], sw[i] → distinct banks
    for (int i = tid; i < 1024; i += blockDim.x) {
        float x = sx[i];
        float y = sy[i];
        float z = sz[i];
        float w = sw[i];
        // ... compute ...
        sx[i] = x * 2.0f;
    }
    __syncthreads();

    // shared (SoA) → global (AoS) write-back
    if (tid < 1024 && tid < N) {
        particles_in[tid].x = sx[tid];
        particles_in[tid].y = sy[tid];
        particles_in[tid].z = sz[tid];
        particles_in[tid].w = sw[tid];
    }
}

// Example 2: 2D tiled layout (Z-order block storage) for 2D local access
// In a plain row-major layout, reading tile[ty][tx] with 32 threads of a warp on the same row
// has no conflicts, but for algorithms that frequently access neighborhoods (e.g., stencil),
// row-major has poor 2D locality
// A tiled layout stores data in small contiguous blocks, improving cache utilization
// and bank balance
#define TILE 16   // each micro-block is 16x16

__device__ __forceinline__ int tiled_index(int row, int col, int major_tile) {
    int block_row = row / TILE;
    int block_col = col / TILE;
    int inner_row = row % TILE;
    int inner_col = col % TILE;
    return (block_row * major_tile + block_col) * TILE * TILE
           + inner_row * TILE + inner_col;
}
```

## Caveats

- Every consumer must use the new index formula; a mismatch is a correctness bug, not a performance bug.
- The permutation itself costs a pass over the data; it pays only when the data is read more than once or the layout unlocks coalescing.
- Vectorized loads require alignment and a contiguous innermost dimension; a permuted layout can invalidate `float4` accesses.
- Padding changes the pitch and therefore the size calculation; padding and permutation can interact.
- TMA descriptors wrap the layout and swizzle; changing one side without the other reads the wrong addresses.
- Layout conversion can increase peak memory if the old and new buffers coexist.

## Runtime Pitfalls

- **One access path not updated** — a load, store, or epilogue still uses the old row-major index while the rest of the kernel uses the permuted layout. The kernel often runs without a CUDA error and produces wrong results; add a small-shape reference test that compares every element.
- **Vectorized access through a permuted layout** — a `float4` load whose 16-byte alignment no longer holds raises `cudaErrorMisalignedAddress (716)`. Keep vector groups contiguous in the physical layout or fall back to scalar accesses.
- **Pitch not passed to all consumers** — a callee assumes `rows * cols` while the producer allocated padded rows; reads land in the wrong row and can run past the allocation, raising `cudaErrorIllegalAddress (700)`.
- **TMA descriptor and smem swizzle disagree** — the TMA engine writes a swizzled tile while the kernel reads it as linear (or the reverse); the data is silently scrambled or the copy faults. Build both from the same layout and swizzle description, and keep the OOB fill mode consistent.
- **In-place permutation** — converting AoS to SoA in the same buffer overwrites elements that have not been read yet. Use a separate destination or a tiled in-place transpose with a barrier.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (coalescing) and §9.1 "Shared Memory" (bank conflicts)
- CUTLASS `include/cute/layout.hpp` (`Layout`, `make_layout`, `composition`), `include/cute/swizzle.hpp` (`Swizzle`, `make_swizzle`)
- CUTLASS `include/cutlass/layout/matrix.h` (`RowMajor`, `ColumnMajor`) and `include/cutlass/layout/tensor.h` (`TensorNHWC`, `TensorNCHW`)
- CUTLASS `include/cute/arch/copy_sm90_tma.hpp` (TMA descriptor and smem swizzle interaction)
