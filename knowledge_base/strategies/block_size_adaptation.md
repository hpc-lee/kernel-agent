# block_size_adaptation

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: occupancy (shared memory / register limited; relieved by reshaping the block)

## Principle

The total shared memory and register usage of a CUDA kernel per block = per-thread resources × block size + fixed overhead. When shared memory is the occupancy bottleneck, adjusting the block shape (total thread count or dimension layout) changes the total smem usage so that the SM can fit one more resident block.

Typical strategies:
- **Shrink the total thread count per block**: e.g., 256->128 threads/block halves total smem at fixed per-thread smem, possibly doubling the number of resident blocks
- **Reshape the dimensions**: change a 1D block(256) into a 2D block(16,16) or (32,8) to match the shared memory layout of a 2D tile and reduce padding waste
- **Match hardware granularity**: the block size should be a multiple of 32 (warp size), and the total thread count should avoid landing on register-allocation boundaries

Note: blocks that are too small have insufficient per-block work granularity, and too few warps can hurt latency hiding; blocks that are too large lower occupancy. The optimum is usually between 128-512 threads.

## Applicable Scenarios

- Shared memory or registers are the occupancy limiting factor
- The current block size leaves the SM at a "just short of one more resident block" critical point
- 1D blocks handling 2D data waste memory on padding
- The algorithm is insensitive to block shape and can be adjusted flexibly

## Implementation Notes

1. Use NCU or the occupancy API to confirm the current resident block count and the limiting factor at the current block size
2. Try different block sizes (128, 192, 256, 384, 512, 768, 1024) and compute the corresponding occupancy with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
3. If shared memory is the bottleneck, try shrinking the block so that per-block smem decreases, allowing one more resident block
4. For 2D algorithms, try different 2D block shapes (e.g., 32×8 vs 16×16 vs 8×32) to find the best smem + bank conflict combination
5. For algorithms with halo regions (e.g., stencil), smaller blocks have a higher halo fraction (larger boundary overhead); weigh accordingly
6. Measure the end-to-end performance of each configuration and pick the best combination (highest occupancy != highest performance)

## Code Example

```cuda
// Scenario: shared memory is the occupancy limiter.
// Before: block size 256, 256B of shared memory per thread -> 64KB per block ->
//         A100 (164KB shared/SM) fits only 2 blocks/SM (164KB / 64KB = 2.56)

#define BLOCK_SIZE 256
__global__ void kernel_256(float* out, const float* in, int N) {
    extern __shared__ float s_data[];  // 64KB per block: dynamic shared memory (see host code)
    // ...
}

// After: shrink the block to 128 threads; per-block shared memory halves to 32KB:
//        164KB / 32KB = 5.12 -> 5 blocks/SM (instead of 2)

#define BLOCK_SIZE_SMALL 128
__global__ void kernel_128(float* out, const float* in, int N) {
    extern __shared__ float s_data[];  // 32KB per block
    int idx = blockIdx.x * BLOCK_SIZE_SMALL + threadIdx.x;
    // grid-stride loop keeps the total amount of work unchanged
    for (int i = idx; i < N; i += gridDim.x * BLOCK_SIZE_SMALL) {
        // ...
    }
}

// Host side (256B shared per thread; above the 48KB static limit, so dynamic shared memory):
//   cudaFuncSetAttribute(kernel_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
//   kernel_256<<<grid, 256, 64 * 1024>>>(d_out, d_in, N);
//   kernel_128<<<grid, 128, 32 * 1024>>>(d_out, d_in, N);

// 2D case: reshape the block to match a 2D tile and reduce padding
// Before: 1D block(256) processes a 32x32 tile and needs padding
__shared__ float tile1[32][33];  // +1 padding avoids bank conflicts -> 33*32*4 = 4.125KB

// After: 2D block(32, 8) processes the 32x32 tile with a natural 8x8 sub-tile
__shared__ float tile2[32][32];  // 32*32*4 = 4KB
// combine with swizzling to avoid bank conflicts without padding (see bank_conflict_padding)

// Host side: automatic selection with the occupancy API
int choose_block_size(void* kernel, size_t smem_per_thread, int min_block = 32) {
    int best_block = 256;
    int best_blocks_per_sm = 0;
    for (int bs : {128, 192, 256, 384, 512, 768, 1024}) {
        int active;
        size_t smem = bs * smem_per_thread;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active, (const void*)kernel, bs, smem);
        int total_threads = active * bs;
        if (total_threads > best_blocks_per_sm * best_block) {
            best_blocks_per_sm = active;
            best_block = bs;
        }
    }
    return best_block;
}
```

## Caveats

- Shrinking the block lowers per-block work granularity and increases grid scheduling overhead (usually negligible)
- Blocks that are too small (e.g., < 128 threads) have too few warps, weakening latency hiding
- Changing the block size affects register allocation (the compiler may allocate different register counts for different block sizes); re-evaluate
- In 2D/3D blocks, thread index math and shared memory layouts must be adjusted; watch for bugs
- The block size must be a multiple of the warp size (32); otherwise the last warp has idle threads (under-utilized)
- Automated search with the occupancy API is more efficient than manual trial and error

## Runtime Pitfalls

- **Dynamic smem above the default limit** — shrinking the block may still leave per-block smem above the default cap, so the launch fails with cudaErrorInvalidValue (1) until cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize) is set. Fix/check: set the attribute to the actual byte count and pass the same value at launch.
- **Grid computed for the old block size** — changing BLOCK_SIZE without recomputing gridDim leaves elements uncovered (grid-stride) or indexes past the buffer (cudaErrorIllegalAddress (700)). Fix/check: derive gridDim from the new block size, keep a grid-stride loop, and test non-divisible N.
- **Occupancy query result launched unchecked** — cudaOccupancyMaxActiveBlocksPerMultiprocessor can return 0/error for an over-limit smem or an invalid function pointer, and the fallback block size is then launched blindly. Fix/check: check the API status and clamp smem/block to device limits before launch.
- **2D reshape with 1D index math** — converting to block(32,8) while the kernel still uses only threadIdx.x makes eight threads compute the same element and skips the rest of the tile. Fix/check: rebuild the linear index from both block dimensions and re-derive the shared-memory tile mapping.
- **Halo overhead outweighs occupancy** — smaller blocks raise the halo-to-data ratio in stencil/convolution kernels, so extra global traffic cancels the benefit of one more resident block. Fix/check: compare DRAM bytes and elapsed time per configuration, not occupancy alone.
- **Block size above the device limit** — candidate sizes beyond maxThreadsPerBlock fail at launch with cudaErrorInvalidConfiguration (9). Fix/check: clamp candidates to the device limit and keep them multiples of the warp size.

## References

- CUDA C++ Programming Guide §8.2 "Maximize Utilization" (§8.2.3 "Multiprocessor Level")
- CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator"
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- CUDA Runtime API: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
- Source anchor: CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/kernel_hardware_info.h`.
