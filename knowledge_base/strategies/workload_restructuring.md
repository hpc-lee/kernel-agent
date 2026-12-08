# workload_restructuring

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency (poor access patterns)

## Principle

In memory-latency-bound kernels, the quality of the access pattern has a huge impact on
performance. The GPU's memory controllers are most efficient with sequential, aligned, coalesced
accesses; random, strided, or misaligned accesses waste bandwidth and add latency.

Workload restructuring improves poor access patterns by reorganizing the data layout and the
computation order:

- **Coalescing**: ensure consecutive threads in a warp access consecutive memory addresses
- **AoS -> SoA conversion**: turn an Array of Structures into Structures of Arrays so that each
  field's accesses become sequential
- **Data layout permutation**: adjust matrix row/column storage order, add padding to avoid bank
  conflicts
- **Loop order restructuring**: change the loop nesting so the innermost loop accesses
  consecutive memory
- **Transpose optimization**: transpose through shared memory tiles to avoid non-sequential
  writes

## Applicable Scenarios

- NCU shows low memory bandwidth utilization (DRAM utilization far below peak)
- Low global memory throughput with high L2 hit rate (sign of many fragmented accesses)
- The data structure is AoS (each element is a struct) and usually only a few fields are accessed
- Matrix transpose, column access of 2D arrays, and other non-sequential access patterns
- Sparse / irregular data access

## Implementation Notes

1. **Analyze the access pattern**:
   - Check the address pattern of every global memory access (whether it is sequential within a
     warp)
   - Use NCU metrics such as `dram__throughput`, `l1tex__throughput`
2. **AoS -> SoA**:
   - Split the struct array into multiple independent arrays
   - Each array stores one field, so accesses become sequential
3. **Loop order adjustment**:
   - Make sure the innermost loop accesses consecutive memory
   - For 2D arrays, access rows consecutively (row-major storage)
4. **Tiled transpose**:
   - Implement an efficient matrix transpose with a shared memory tile
   - Read sequentially, write to shared memory (conflict-free), then write back sequentially
5. **Padding**:
   - Add padding columns to shared memory tiles to avoid bank conflicts
   - Align global memory data to 128 bytes
6. **Data permutation preprocessing**:
   - If the data arrives in a bad layout, permute it once (weigh the permutation cost against
     the downstream speedup)

## Code Example

```cuda
// Example 1: AoS -> SoA conversion
// AoS pattern (bad: each thread touches one struct; accesses across threads are
// non-sequential)
struct ParticleAoS {
    float x, y, z;
    float vx, vy, vz;
    float mass;
};
__global__ void aos_kernel(ParticleAoS* particles, int N, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        particles[i].x += particles[i].vx * dt;  // non-sequential access
        particles[i].y += particles[i].vy * dt;
    }
}

// SoA pattern (good: each array's accesses are sequential)
struct ParticlesSoA {
    float* x;
    float* y;
    float* z;
    float* vx;
    float* vy;
    float* vz;
    float* mass;
};
__global__ void soa_kernel(ParticlesSoA p, int N, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        p.x[i] += p.vx[i] * dt;  // sequential access
        p.y[i] += p.vy[i] * dt;  // sequential access
    }
}

// Example 2: matrix transpose (shared memory tile + padding)
#define TILE 32
__global__ void transpose_shared(float* out, const float* in, int M, int N) {
    __shared__ float tile[TILE][TILE + 1];  // +1 padding to avoid bank conflicts

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    // read: sequential row access
    if (x < N && y < M) {
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    }
    __syncthreads();

    // write: write rows sequentially after the transpose
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    if (x < M && y < N) {
        out[y * M + x] = tile[threadIdx.x][threadIdx.y];
    }
}

// Example 3: loop order adjustment (sequential inner loop)
// Bad: the inner loop strides over rows (column access on row-major data)
__device__ float sum_column_major(const float* matrix, int M, int N) {
    float sum = 0.0f;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)  // inner: column access -> non-sequential
            sum += matrix[j * N + i];
    return sum;
}

// Good: swapped loop order; the inner loop walks a row sequentially
__device__ float sum_row_major(const float* matrix, int M, int N) {
    float sum = 0.0f;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)  // inner: sequential within a row
            sum += matrix[i * N + j];
    return sum;
}
```

## Caveats

- AoS -> SoA changes the code structure and can require substantial refactoring
- SoA can lower cache hit rates in some scenarios (if the fields accessed together are not
  co-located)
- Padding increases memory usage
- Data permutation has preprocessing cost; it only pays off when the data is reused many times
- Optimizing access patterns for 3D and higher-dimensional data is more complex and needs
  careful analysis
- Use the `__restrict__` qualifier to help the compiler optimize the memory accesses

## Runtime Pitfalls

- **Layout mismatch between host and kernel** — converting to SoA on the device while the host still fills or reads an AoS buffer makes the kernel interpret fields as unrelated arrays and usually faults with cudaErrorIllegalAddress (700). Fix/check: convert at a single boundary and keep matching SoA field counts and sizes on both sides.
- **Missing field allocation in SoA** — one field array left unallocated or sized for the wrong element count is dereferenced in the kernel and raises cudaErrorIllegalAddress (700). Fix/check: check every `cudaMalloc` return and allocate all field arrays from the same element count.
- **Transpose grid rounded down** — launching `M/TILE` by `N/TILE` blocks ignores the remainder, so the last rows and columns are never written and the output is silently incomplete. Fix/check: use ceiling division for the grid and keep the per-element bounds guards.
- **Unpadded transpose tile** — a `tile[TILE][TILE]` shared buffer makes the strided write-back hit the same banks, and the transpose runs far below expected bandwidth with no error. Fix/check: pad the leading dimension by one element and confirm bank-conflict metrics in NCU.
- **Loop swap that breaks coalescing** — swapping loops so the inner loop is sequential per thread makes consecutive threads stride by a row, so warp accesses remain uncoalesced and performance does not improve. Fix/check: judge coalescing by the addresses of consecutive lanes, not by consecutive iterations of one thread.
- **Dynamic shared tile above the default limit** — a large padded tile requested as dynamic shared memory beyond the default per-block limit fails the launch with cudaErrorInvalidValue (1). Fix/check: opt in with `cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` and size the launch against the device maximum.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (global memory access patterns)
- CUDA C++ Programming Guide §6.2.14.1 "Texture Memory" (shared memory bank structure context)
- CUDA C++ Best Practices Guide §10 "Memory Optimizations"
- CUDA C++ Best Practices Guide §10.2.3.1 "Shared Memory and Memory Banks" (bank conflicts)
- CUDA Samples: the `matrixTranspose` example
- Source anchor: CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses". CUTLASS/CuTe implements the corresponding structure in `include/cute/layout.hpp`.
