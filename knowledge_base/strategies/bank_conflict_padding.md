# bank_conflict_padding

## Overview
- Target architecture: all
- Bottleneck type: shared memory bandwidth / latency (shared memory bank conflicts)

## Principle

GPU shared memory is divided into 32 independent banks, each of which can serve one
32-bit word per cycle. If threads in the same warp access
different addresses in the same bank, a **bank conflict** occurs: the accesses are serialized
and performance degrades linearly (conflict count = number of threads accessing the same bank).

**Padding** is the simplest and most direct way to eliminate bank conflicts: insert a few "useless" padding elements
between the dimensions of a shared memory array to change the address mapping, so that threads that would have
landed on the same bank are spread across different banks. The common practice is to add 1 to the column dimension
of a 2D array (`[rows][cols+1]`), which shifts the starting address of each row by one position on the bank dimension.

On 32-bank architectures, conflicts are worst when the access stride is a multiple of 32; padding breaks this alignment.

## Applicable Scenarios

- 2D arrays in shared memory are accessed by column (thread tid corresponds to the column index), producing stride-32 aligned accesses
- NCU / ncu reports high "Shared Memory Bank Conflicts" metrics (ideally close to 0)
- Kernels that access shared memory by column or non-contiguously: 2D matrix transpose, stencil, histogram, etc.
- The access pattern is regular, so conflicts can be predicted and eliminated with static padding

## Implementation Notes

1. **Analyze the access pattern**: determine the address offsets among the shared memory accesses of the threads in a warp,
   and find which accesses land in the same bank.
2. **Compute the padding size**:
   - On 32-bank architectures, `cols + 1` is usually enough to break stride-32 alignment
   - More generally, the padding should be coprime with the number of banks (gcd(padding, banks) = 1)
   - For 4-byte floats, 32 banks × 4 bytes = 128 bytes per bank phase
3. **Modify the shared memory declaration**:
   - `__shared__ float smem[ROWS][COLS]` -> `__shared__ float smem[ROWS][COLS + PAD]`
4. **Update all indexing**: both reads and writes use the padded dimensions; watch out for out-of-bounds accesses
5. **Verify the conflicts are gone**: `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu.sum`

## Code Example

```cuda
// Matrix transpose: shared memory padding eliminates bank conflicts
// Without padding: threads in a warp write smem[tid][0..31] -> all land in bank 0 -> 32-way conflict

#define TILE_DIM 32
#define PAD 1  // add 1 column of padding

__global__ void transpose_padded(float* out, const float* in, int N) {
    __shared__ float tile[TILE_DIM][TILE_DIM + PAD];  // +PAD eliminates bank conflicts

    int bx = blockIdx.x * TILE_DIM;
    int by = blockIdx.y * TILE_DIM;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Read global -> shared (row reads, no conflict)
    #pragma unroll
    for (int i = 0; i < TILE_DIM; i += blockDim.y) {
        int row = by + ty + i;
        int col = bx + tx;
        if (row < N && col < N) {
            tile[ty + i][tx] = in[row * N + col];  // row-wise write, no bank conflict
        }
    }
    __syncthreads();

    // Transposed shared -> global output
    // Note: reads tile[tx][ty+i], i.e., column-wise reads
    // Without padding, threads in a warp read tile[tid][ty] -> all in bank 0 -> 32-way conflict
    // With PAD=1, address = (ty+i)*(TILE_DIM+1) + tx -> bank addresses are offset, no conflict
    #pragma unroll
    for (int i = 0; i < TILE_DIM; i += blockDim.y) {
        int row = bx + ty + i;
        int col = by + tx;
        if (row < N && col < N) {
            out[row * N + col] = tile[tx][ty + i];  // column-wise read, padding eliminates the conflict
        }
    }
}
```

## Caveats

- Padding increases shared memory usage (usually only slightly), which can affect occupancy
- Do not over-pad — `+1` or a `+PAD` that is coprime with the bank count is enough
- **3D arrays** need more careful analysis; padding may be needed on multiple dimensions
- If the access pattern changes dynamically at runtime (e.g., sparse access), static padding may be ineffective
- Watch out for out-of-bounds: indexing ranges grow after padding; do not write past the padded region
- The number of banks is 32 on all modern architectures, but effective conflict behavior can vary with
  the architecture, so the padding strategy should be tuned for the target architecture
- **Padding vs. vectorized access — hard conflict**: a `+1`-element row pad makes row *i*
  start at a 4-byte-odd offset, so any `float4`/16-byte vectorized read or write into the
  padded array traps at run time with `CUDA error: misaligned address`. If the kernel also
  uses vectorized shared-memory accesses, EITHER pad by a multiple of the vector width
  (`+4` floats for `float4`; `+8` if 32-byte spans are used) — accepting a weaker conflict
  pattern than coprime padding — OR abandon stride padding and use an XOR/index swizzle that
  permutes columns inside a row while keeping every row 16-byte aligned (this preserves full
  vectorization and is the mechanism the swizzle-based layouts use; see
  `tma_swizzle_bank_conflicts` for that variant).

## Runtime Pitfalls

- **Indexing still uses the unpadded stride** — declaring `tile[ROWS][COLS+PAD]` but computing flat offsets with COLS (or handing the buffer to code that assumes stride COLS) reads and writes different elements, silently corrupting the tile. Fix/check: derive every index from the declared second dimension and grep for stale COLS constants.
- **Allocation size not updated for the pad** — for extern __shared__ tiles the launch still allocates ROWS*COLS elements (or the reverse), so padded writes run past the block's shared allocation and corrupt neighboring data (cudaErrorIllegalAddress (700)). Fix/check: compute the allocation from the padded footprint and pass the same size at launch.
- **Padding breaks vector alignment** — a PAD that is not a multiple of the vector width (e.g., +1 float) makes row starts 132-byte offsets, so reinterpreting a row as float4 faults with cudaErrorMisalignedAddress (716). Fix/check: vectorize only along the unpadded axis or use a PAD multiple of the vector width.
- **Pad not coprime with the bank count** — PAD values that share a factor with the bank count leave the effective stride conflicting, so runtime and the conflict metric barely move. Fix/check: require gcd(COLS+PAD, banks) == 1 and verify l1tex__data_bank_conflicts_pipe_lsu.sum drops.
- **Only one dimension padded in 3D** — padding the innermost dimension fixes only that access direction; strided reads in the other dimensions still conflict, so the kernel stays slow. Fix/check: profile each access direction and pad/permute the dimension that is actually strided.
- **Extra smem drops occupancy** — the padded array can cross the threshold for another resident block, so fewer warps offset the conflict gain and total time increases. Fix/check: query occupancy with the padded size before committing and keep PAD minimal.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Shared Memory) (bank layout and conflict mechanism)
- NVIDIA Developer Blog: "Using Shared Memory in CUDA C/C++"
- CUDA C++ Best Practices Guide §10.2.3.1 "Shared Memory and Memory Banks"
- Source anchor: CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/layout/matrix.h`.
