# grid_wave_alignment

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: parallelism / tail effect (the last wave is underfull)

## Principle

A GPU's SMs schedule thread blocks in "waves": the number of blocks scheduled per wave equals the number of SMs times the number of blocks resident per SM. If the total number of blocks in the grid is not an integer multiple of the blocks-per-wave count, the last wave is underfull ("partial wave"): some SMs idle while others still have work, reducing overall utilization.

Aligning the grid size to an integer multiple of the blocks-per-wave count (i.e., `gridDim = k * num_SMs * blocks_per_SM`) ensures every wave is full and every SM has work. Alignment approaches include:
- Enlarging the grid (the extra threads/blocks do no work or return early)
- Adjusting the block size (changes the number of resident blocks per SM, hence the wave size)
- Changing the tile size (indirectly adjusts the grid dimensions)

When choosing the grid dimensions, make `gridDim.x * gridDim.y` an integer multiple of `num_SMs * blocks_per_SM`. For 2D grids, prefer aligning the y dimension (or the larger dimension).

## Applicable Scenarios

- The total workload maps to relatively few blocks (e.g., less than a few dozen SM-residency sets)
- The grid size is near a wave boundary (total blocks slightly above or below an integer number of waves)
- NCU shows low SM utilization at the tail (uneven distribution of Theoretical Active Warps Per SM, i.e., `sm__maximum_warps_avg_per_active_cycle`)
- Small kernels (short execution time) where the tail effect dominates

## Implementation Notes

1. Compute the wave size = number of SMs x resident blocks per SM
   - Number of SMs: `cudaDeviceProp.multiProcessorCount`
   - Resident blocks per SM: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
2. Compute the target grid size = ceil(original grid size / wave size) x wave size
3. Adjust the grid: the simplest way is to round the grid up to the aligned value and have the extra blocks return immediately via a bounds check
4. For 2D grids, align the larger dimension first, or adjust the tile size so the total block count aligns exactly
5. Alternatively, adjust the block size (changing the residency count) so the wave size divides the total block count evenly
6. Validate: check in Nsight Compute that SM utilization is distributed evenly

## Code Example

```cuda
#include <cuda_runtime.h>

__global__ void aligned_kernel(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Extra threads return immediately (bounds check)
    if (idx >= N) return;
    data[idx] *= 2.0f;
}

void launch_with_wave_alignment(float* data, int N) {
    const int block_size = 256;

    // Query the number of SMs
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int num_sms = prop.multiProcessorCount;

    // Compute the resident blocks per SM
    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, aligned_kernel, block_size, 0);

    // Blocks per wave
    int blocks_per_wave = num_sms * blocks_per_sm;

    // Original block count required
    int orig_blocks = (N + block_size - 1) / block_size;

    // Align to an integer multiple of the wave size
    int aligned_blocks = ((orig_blocks + blocks_per_wave - 1) / blocks_per_wave)
                         * blocks_per_wave;

    printf("Original blocks: %d, aligned blocks: %d (waves: %d)\n",
           orig_blocks, aligned_blocks, aligned_blocks / blocks_per_wave);

    // Launch (threads in the extra blocks return because idx >= N)
    aligned_kernel<<<aligned_blocks, block_size>>>(data, N);
}

// Finer-grained: 2D grid alignment
void launch_2d_aligned(int M, int N, int tile_m, int tile_n) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int num_sms = prop.multiProcessorCount;
    int blocks_per_sm = 8;  // assume this was computed via the occupancy API

    int blocks_per_wave = num_sms * blocks_per_sm;

    int grid_y = (M + tile_m - 1) / tile_m;
    int grid_x = (N + tile_n - 1) / tile_n;
    int total_blocks = grid_x * grid_y;

    // Align: round the total block count up to a multiple of the wave size
    int aligned_total = ((total_blocks + blocks_per_wave - 1) / blocks_per_wave)
                        * blocks_per_wave;
    // Re-distribute to the y dimension (extra tile rows are skipped in the kernel)
    int aligned_grid_y = (aligned_total + grid_x - 1) / grid_x;

    dim3 grid(grid_x, aligned_grid_y);
    dim3 block(tile_n, tile_m);
    // kernel_2d<<<grid, block>>>(...);  // the kernel performs bounds checks internally
}
```

## Caveats

- Enlarging the grid costs extra overhead (extra block launches, thread bounds checks); when the tail is small (e.g., < 5%), alignment may not pay off
- The resident blocks per SM depend on registers and shared memory; compute it, do not assume it
- For very large grids (thousands of blocks or more), the tail effect is negligible and alignment gains little
- The bounds check (`if (idx >= N) return;`) has a small cost, far lower than the cost of idle SMs
- Wave alignment is a micro-optimization; consider it only after the major optimizations are done
- With dynamic parallelism or multi-kernel scenarios, tail effects of multiple kernels can stack and become more significant

## Runtime Pitfalls

- **Aligned grid launched without the bounds guard** — rounding the block count up sends the extra blocks over the end of the array if they do not return early, raising `cudaErrorIllegalAddress` (700). Fix/check: keep the bounds check as the first statement of the kernel and verify it covers every access path.
- **Reshaping an aligned flat count into a 2D grid** — rounding the total block count and then setting `grid_y = ceil(aligned_total / grid_x)` makes the final product `grid_x * grid_y`, which is not guaranteed to be a multiple of the wave size, so the partial wave returns. Fix/check: align each dimension so the product itself is an exact wave multiple, and log that product before launch.
- **Hard-coded blocks per SM** — using a fixed residency number instead of querying it makes the wave size wrong whenever registers or shared memory change the real residency, so the grid is still misaligned and the extra blocks only add overhead. Fix/check: compute residency with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the exact kernel and launch parameters.
- **Extra blocks still take side effects** — a bounds guard placed after an atomic or a block-level counter increment lets padding blocks add phantom contributions, silently corrupting counts or reductions. Fix/check: return before any side effect and mask per-block results by validity.
- **Alignment applied to an already multi-wave kernel** — adding a full wave of empty blocks to a grid with many waves only increases launch and scheduling cost, so the kernel slows down with no error. Fix/check: apply alignment only when the block count is near a wave boundary and confirm the gain with elapsed time.

## References

- CUDA C++ Programming Guide §8.2 "Maximize Utilization" (§8.2.3 "Multiprocessor Level", §8.2.3.1 "Occupancy Calculator")
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- Nsight Compute Profiling Guide: `launch__occupancy_limit_*` / `launch__occupancy_per_*` metrics and `launch__waves_per_multiprocessor`
- Source anchor: CUDA C++ Programming Guide §8.2.3.1 "Occupancy Calculator". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/kernel/threadblock_scheduler.h`.
