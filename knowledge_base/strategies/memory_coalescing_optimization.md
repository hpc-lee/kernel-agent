# memory_coalescing_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth (inefficient global memory access)

## Principle

Global memory accesses are coalesced per warp: when the 32 threads of a warp access global memory
at the same time, the hardware tries to merge their requests into the fewest memory transactions,
based on 128-byte cache lines (32-byte sectors).

In the ideal case, threads in a warp access consecutive, aligned addresses and the 32 4-byte
requests merge into 1 128-byte transaction, achieving 100% bandwidth efficiency.

If the access pattern is not contiguous (strided access, random indexing, AoS layouts, etc.), then:
- Requests spread across multiple cache lines and the number of transactions multiplies
- Only a few bytes of each transaction are actually used, sharply reducing effective bandwidth
- In the worst case (fully random), 32 threads generate 32 transactions and effective bandwidth drops to 1/32

Optimizing coalescing means making the warp's accesses fall within the same contiguous, aligned
address range so that each memory transaction's bytes are maximally utilized.

## Applicable Scenarios

- NCU shows high DRAM utilization but low effective bandwidth (low sector utilization)
- Memory access patterns are strided, transposed, or use indirect indexing
- AoS (Array of Structures) layout makes per-field access non-contiguous
- 2D/3D arrays are accessed column-major or misaligned
- Random index access (gather/scatter)

## Implementation Notes

1. **Identify uncoalesced access**: compare NCU's `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`
   against `dram__bytes_read.sum` to compute the effective byte ratio
2. **Make access patterns contiguous**:
   - Reorder loops (loop interchange) so the innermost loop walks the contiguous memory direction
   - Route strided access through shared memory (first coalesce into smem,
     then read out in the desired pattern)
   - Use a transpose kernel to rearrange the data layout
3. **AoS → SoA conversion**: split an array of structs into separate arrays, one per field, stored contiguously
4. **Alignment**: make sure the starting address is aligned to a 128-byte boundary (`cudaMalloc` already
   guarantees this, but watch out for custom offsets)
5. **Use shared memory as an intermediary**: for access patterns that cannot be made contiguous directly,
   read the data into shared memory in a coalesced way, then access it in shared memory in any pattern
   (at the cost of smem bandwidth and bank conflicts)
6. **Texture memory as a helper**: for accesses with good 2D spatial locality but not strictly contiguous,
   the texture cache can improve efficiency

## Code Example

```cuda
// ========== Uncoalesced column-major access ==========
// Each thread accesses A[threadIdx.x][col]; addresses are not contiguous within a warp
__global__ void col_access_bad(float* A, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    if (row < rows && col < cols) {
        float val = A[col * rows + row];  // column-major: not contiguous within a warp
        // ...
    }
}

// ========== Coalesced row-major access ==========
__global__ void row_access_good(float* A, int rows, int cols) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        float val = A[row * cols + col];  // row-major: contiguous within a warp
        // ...
    }
}

// ========== Strided access via a shared memory intermediary ==========
// Goal: each thread needs to read a column of data (strided rows), but direct
// reads would not coalesce
// Approach: coalesce the whole tile into smem, then read column-wise from smem
#define TILE 32
__global__ void strided_via_smem(float* out, const float* in,
                                 int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];  // +1 to avoid bank conflicts

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    // Coalesced load: read row-wise (the contiguous direction is along columns)
    int row_in = by * TILE + ty;
    int col_in = bx * TILE + tx;
    if (row_in < rows && col_in < cols) {
        tile[ty][tx] = in[row_in * cols + col_in];
    }
    __syncthreads();

    // Read column-wise from smem (use padding to resolve any bank conflicts)
    int row_out = by * TILE + tx;
    int col_out = bx * TILE + ty;
    if (row_out < rows && col_out < cols) {
        float val = tile[tx][ty];  // note the row/column swap here
        out[row_out * cols + col_out] = val;
    }
}
```

## Caveats

- **Cache line size differences**: L1 lines are 128 bytes and L2 lines are 128 bytes; requests are
  serviced at 32-byte sector granularity. Exact behavior depends on the architecture and configuration
- **Sector utilization**: NCU's sector utilization metrics (e.g.,
  `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`)
  are the key indicator of coalescing efficiency; the ideal value is close to 1.0
- **Shared memory bank conflicts**: after routing through smem, a conflicting access pattern will
  discount performance; use padding or swizzling to resolve it
- **Compiler optimization**: the compiler may coalesce automatically in simple cases, but complex
  index patterns must be rewritten manually
- **More coalescing is not always better**: if the data reuse rate is low, the extra bytes brought
  in by a fully coalesced request may waste bandwidth; judge based on the access pattern
- **Indirect indexing (gather)**: for fully random index access, coalescing optimization helps
  little; consider sorting/bucketing or using a sorted index array instead

## Runtime Pitfalls

- **Missing barrier after the smem transpose load** — The shared-memory intermediary writes `tile[ty][tx]` and then reads `tile[tx][ty]`; dropping the `__syncthreads()` between them lets warps read slots other warps have not written, giving nondeterministic output. Fix/check: keep the barrier between the coalesced load and the strided read, and verify with compute-sanitizer racecheck.
- **Uninitialized smem for out-of-range tile elements** — When the bounds guard skips a `tile` write, that slot holds garbage that the transposed read consumes for valid output elements. Fix/check: zero-fill the tile before the load or predicate the read with the same bounds.
- **Bank conflicts after the layout change** — Removing the `+1` padding (or swizzle) makes the column-wise read hit one bank for all threads in a row, so the kernel slows down with no error. Fix/check: keep the padding or swizzle and confirm with NCU's shared-memory bank-conflict counters.
- **Misaligned vectorized load** — Switching to `float4` loads through a pointer offset that is not 16-byte aligned (an offset base or a packed AoS field) raises cudaErrorMisalignedAddress (716) at the first access. Fix/check: align the base to 16 bytes and keep the thread index times the vector width a multiple of the alignment.
- **Permutation error from loop interchange** — Swapping the row and column index to get coalescing without swapping them consistently in the store writes results to the wrong elements, or past the array (cudaErrorIllegalAddress (700)). Fix/check: verify the read and write index maps form a consistent bijection and test against a small reference matrix.
- **Reinterpreting an AoS buffer as SoA** — Pointing the rewritten kernel at separate field arrays while the host still allocates one interleaved struct array makes each load read adjacent fields as a different array, producing garbage and likely reading past the allocation. Fix/check: convert the layout on the host and keep the element type and stride in one shared declaration.

## References

- CUDA C++ Best Practices Guide §10.2.1 "Coalesced Access to Global Memory"
- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses"
- NVIDIA Developer Blog: "How to Access Global Memory Efficiently in CUDA C/C++ Kernels"
- NCU Metrics: `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `dram__bytes_read.sum`
- Source anchor: CUDA C++ Best Practices Guide §10.2.1 "Coalesced Access to Global Memory". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/transform/threadblock/predicated_tile_iterator.h`.
