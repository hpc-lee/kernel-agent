# access_pattern_swizzling
## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: shared memory bandwidth / latency (shared memory bank conflicts)
## Principle
A bank conflict arises when the shared memory addresses accessed by threads in a warp collide on the bank dimension.
**Swizzling (address perturbation / interleaved mapping)** is a more general bank-conflict elimination technique than padding:
it applies an invertible permutation to shared memory addresses, mapping logical addresses to physical ones,
so that common conflicting access patterns (stride-32, diagonal accesses, rectangular transpose accesses)
are spread uniformly across the banks at the physical level.
Typical swizzling schemes include:
- **XOR swizzle**: `address ^= (row >> some_bits)` — XOR the high bits of the row number into the column address,
so that the same column of different rows lands in different banks
- **Z-order / Morton swizzle**: interleave the bits of 2D coordinates into a 1D address,
preserving spatial locality while spreading bank accesses
- **Diagonal mapping**: particularly effective for transpose-like operations
Swizzling is an **invertible mapping** — swizzle on write, inverse-swizzle on read.
As long as reads and writes use the same mapping rule, data consistency is unaffected.

## Applicable Scenarios
- Shared memory access patterns more complex than simple stride-32 (e.g., irregular 2D access, transpose, stencil)
- Static padding cannot cover all access directions (e.g., both row reads and column reads are needed)
- Kernels with bidirectional access: matrix transpose, FFT, image convolution (stencil), histogram reduction
- Multiple different access patterns sharing the same shared memory buffer, where a single padding scheme cannot satisfy all of them
## Implementation Notes
1. **Choose the swizzle scheme**: decide between XOR, Morton, or a custom permutation based on the access pattern
2. **Address mapping functions**: write a pair of `swizzle(row, col) -> (phys_row, phys_col)` and its inverse
3. **Swizzle on write, use the same mapping on read** (the same buffer is read and written)
4. **XOR swizzle example**: `phys_col = col ^ (row & MASK)`,
where the number of bits in MASK depends on the number of banks and the data width
5. **Verify the bank-conflict metric**: `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu.sum`
## Code Example
```cuda
// XOR swizzle to eliminate shared memory bank conflicts
// Idea: XOR the column index with the low bits of the row number, so that the same
// column of different rows lands in different banks
#define TILE_DIM 32
#define SWIZZLE_MASK 0x1F // 5 bits, corresponding to 32 banks (4-byte floats)
__device__ __forceinline__ int swizzle_col(int row, int col) {
return col ^ (row & SWIZZLE_MASK);
}
__global__ void transpose_swizzled(float* out, const float* in, int N) {
__shared__ float tile[TILE_DIM][TILE_DIM];
int bx = blockIdx.x * TILE_DIM;
int by = blockIdx.y * TILE_DIM;
int tx = threadIdx.x;
int ty = threadIdx.y;
// Write to shared memory: row-wise writes (no conflict), but use the swizzled column address
#pragma unroll
for (int i = 0; i < TILE_DIM; i += blockDim.y) {
int row = by + ty + i;
int col = bx + tx;
if (row < N && col < N) {
int phys_col = swizzle_col(ty + i, tx);
tile[ty + i][phys_col] = in[row * N + col];
}
}
__syncthreads();
// Read from shared memory: read along the transposed coordinates, using the same swizzle
// The original tile[tx][ty+i] access would conflict; swizzle now spreads it across banks
#pragma unroll
for (int i = 0; i < TILE_DIM; i += blockDim.y) {
int row = bx + ty + i;
int col = by + tx;
if (row < N && col < N) {
int phys_col = swizzle_col(tx, ty + i);
out[row * N + col] = tile[tx][phys_col];
}
}
}
// ========== Morton / Z-order swizzle example ==========
// Suitable for accesses with 2D locality; maps (x, y) to a Morton code
__device__ __forceinline__ int morton_encode(int x, int y) {
// Simplified version: interleave only the low 5 bits (32x32 tile)
int z = 0;
#pragma unroll
for (int i = 0; i < 5; i++) {
z |= ((x >> i) & 1) << (2 * i);
z |= ((y >> i) & 1) << (2 * i + 1);
}
return z;
}
```
## Caveats
- The swizzle mapping function itself costs a little compute (usually small, 1-2 instructions); weigh it against the benefit
- **Reads and writes must use exactly the same mapping**, otherwise data is misplaced
- For reduction/accumulation patterns (e.g., histograms), only the write side conflicts; swizzle only the write side
- Morton encoding suits power-of-two tile sizes; non-power-of-two sizes need extra boundary handling
- Swizzling can break spatial locality within a warp — if the original consecutive accesses could be
optimized by broadcast / multicast, swizzling may lose that optimization
- All modern architectures have 32 banks, with successive 32-bit words mapped to successive banks;
effective conflict behavior still varies slightly by architecture,
so swizzle parameters must be tuned for the target architecture
## Runtime Pitfalls
This technique fails at run time in the following ways; each rule maps to a recurring failure mode:

- **Apply the swizzle identically on every access path** — store, load, and
any read-modify-write (Principle: swizzle on write, same mapping on read).
One access that forgets `swizzle_col(...)` hits the wrong physical slot:
wrong results at best, an index past the tile at worst.
- **Keep swizzle inputs inside their designed domain**: `col ^ (row & MASK)`
is only in-bounds for tile-local `row`/`col` of the dimensions the mask
was built for. Global coordinates (e.g. `by * TILE_DIM + ty`) fed where
tile-local ones are expected index outside the `__shared__` array.
- **A swizzle does NOT change the row pitch**, so it cannot by itself cause
a misaligned address (unlike padding — see bank_conflict_padding.md
Caveats). `misaligned address` here is almost always vector access through
the swizzled buffer: XOR-ing low column bits scrambles physical adjacency,
so a swizzled row cannot load as one `float4`. Keep the XOR above the
vector-group bits (e.g. `col ^ ((row & 0x7) << 2)` for `float4`) or make
the buffer scalar-only.
- **Morton/Z-order assumes power-of-two tiles** (see Caveats): other tile
dimensions make the bit-interleave emit out-of-range addresses; use an
XOR swizzle instead.
## References
- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Shared Memory)
- NVIDIA Developer Blog: "An Efficient Matrix Transpose in CUDA C/C++"
- CUTLASS: `include/cute/swizzle.hpp` (a general-purpose swizzle operator library)
- "Demystifying GPU Microarchitecture through Microbenchmarking" (Wong et al., ISPASS 2010)
- Source anchor: CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses". CUTLASS/CuTe implements the corresponding structure in `include/cute/swizzle.hpp`.
