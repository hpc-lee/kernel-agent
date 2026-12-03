# shared_memory_layout_permutation

## Overview
- Target architecture: all
- Bottleneck type: shared memory bandwidth / latency (shared memory bank conflicts)
- Expected gain: medium to high (most bank conflicts can be eliminated depending on the layout)

## Principle

Bank conflicts originate from a mismatch between the **linear layout of data in shared memory** and
the **thread access pattern**. Memory layout permutation changes the storage order of data in shared
memory (dimension reordering, transposed storage, interleaved storage, etc.) so that the most
frequent, most critical access paths are free of bank conflicts.

Differences from padding / swizzling:
- **Padding**: only adds a few dummy elements at dimension boundaries; the logical layout is unchanged
- **Swizzling**: the address mapping is an invertible permutation; logically it is still the same
  array, only the physical positions change
- **Layout permutation**: redesigns the storage layout at the data-structure level, usually a
  **semantic** change - e.g., row-major to column-major, or Array-of-Structs (AoS) to
  Struct-of-Arrays (SoA)

Common layout permutation strategies:
1. **Dimension reordering**: put the most frequently accessed dimension in the contiguous direction
   (e.g., NCHW ↔ NHWC for convolution)
2. **AoS ↔ SoA conversion**: array of structs vs. struct of arrays; choose based on the access pattern
3. **Transposed storage**: for data that is usually read transposed, store it transposed directly
4. **Tiled layout**: store 2D data in small contiguous blocks to improve 2D locality

## Applicable Scenarios

- Multidimensional data structures stored in shared memory (2D matrices, arrays of structs, multidimensional feature maps, etc.)
- The bottleneck access pattern is known, and re-layout can eliminate the conflicts
- Data can be rearranged at load time (the permutation happens during the global → shared copy phase)
- Common in kernels with regular multidimensional access: convolution, GEMM, image processing, particle simulation, etc.

## Implementation Notes

1. **Analyze the hot access path**: determine which shared memory access path is the performance bottleneck
2. **Choose the right layout transform**:
   - Row-major access dominated → row-major layout
   - Column-major access dominated → column-major layout
   - 2D local access → tiled layout
   - Struct fields accessed separately → SoA layout
3. **Apply the layout transform during the load phase**: permute during global → shared,
   amortizing the rearrangement cost with the global memory bandwidth advantage
4. **Make sure every access path is adapted to the new layout**: one missed index is a bug
5. **Verify the bank conflict metrics with NCU**

## Code Example

```cuda
// Example 1: AoS → SoA conversion, eliminating bank conflicts of array-of-structs access
//
// AoS layout (conflicts):
//   struct Particle { float x, y, z, w; };
//   __shared__ Particle particles[1024];
// Thread tid reads particles[tid].x → addresses are 16 bytes apart
// (stride of 4 words): banks 0, 4, 8, ..., 28 repeat every 8 threads
// → 4-way bank conflict
//
// SoA layout (conflict-free):
//   __shared__ float px[1024], py[1024], pz[1024], pw[1024];
// Thread tid reads px[tid] → consecutive access, no conflict

// Global memory stores AoS; shared memory stores SoA
struct ParticleAoS {
    float x, y, z, w;
};

__global__ void soa_optimized_kernel(ParticleAoS* particles_in, int N) {
    __shared__ float sx[1024];  // SoA: x coordinates in a separate array
    __shared__ float sy[1024];  // SoA: y coordinates in a separate array
    __shared__ float sz[1024];  // SoA: z coordinates in a separate array
    __shared__ float sw[1024];  // SoA: w coordinates in a separate array

    int tid = threadIdx.x;

    // global (AoS) → shared (SoA) conversion
    if (tid < 1024 && tid < N) {
        ParticleAoS p = particles_in[tid];
        sx[tid] = p.x;  // consecutive writes, no conflicts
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

#define TILE 16  // each micro-block is 16x16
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

- Layout permutation usually costs extra rearrangement at the **load/store phase**;
  make sure the benefit exceeds the cost
- After changing the layout, **every access path** must update its indexing, which easily introduces bugs
- AoS→SoA conversion increases shared memory usage (more separate arrays), which can affect occupancy
- Tiled layouts increase index computation complexity; the impact is small for compute-bound kernels,
  but may offset part of the benefit for memory-bound kernels
- Not mutually exclusive with padding / swizzling; they can be combined (e.g., permute first, then pad)
- If the access pattern changes dynamically (e.g., sparse matrices), a static layout permutation may be ineffective

## References

- CUDA C++ Best Practices Guide Chapter 10 "Memory Optimizations"
- NVIDIA Developer Blog: "An Efficient Matrix Transpose in CUDA C/C++"
- CUTLASS documentation: Layout and Tile design
- GPU Gems 3: "Fast N-Body Simulation with CUDA" (SoA vs AoS comparison)
