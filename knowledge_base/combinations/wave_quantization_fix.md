# wave_quantization_fix

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): grid_wave_alignment -> tail_effect_mitigation
- Target architecture: all
- Bottleneck type: wave quantization (the last partial wave leaves SMs idle)

## Principle
`grid_wave_alignment` measures the wave capacity — `cudaDeviceProp.multiProcessorCount` times the resident blocks per SM from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — and rounds the grid up to an integer multiple of blocks-per-wave, so no wave is underfull and no SM idles at the tail. Rounding up pads the grid with extra blocks; that is exactly where `tail_effect_mitigation` takes over, because those padded blocks should do useful work instead of exiting empty: the kernel's bounds check is replaced by a grid-stride drain (or, for reduction-style algorithms, an explicit small tail kernel) that absorbs the remainder elements into the aligned grid. The handoff is: host computes the aligned grid from the occupancy query, and the kernel index math first covers the regular per-thread range and then loops with stride `gridDim * blockDim` so the leftover elements — the ones the aligned-but-rounded grid is big enough for — are processed by the early threads instead of wasted. For very large grids (thousands of blocks) the quantization tail is negligible and alignment is skipped.

CUTLASS's persistent and rasterized scheduling lives in `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` (`PersistentTileSchedulerSm90`, `RasterOrder::AlongN`).

## Applicable Scenarios
- the grid size is not a multiple of the wave size
- tail blocks dominate the runtime
- tile sizes or the grid mapping can be adjusted
- persistent or grid-stride scheduling is available

## Code Example
```cuda
// Wave quantization fix: align the grid to full waves, absorb the remainder
// with a grid-stride drain instead of empty padding blocks.
__global__ void aligned_drain_kernel(float* data, int N) {
    // grid_wave_alignment: grid was rounded up to a full-wave multiple, so every
    // wave is full. tail_effect_mitigation: the rounded-up threads are not wasted -
    // the grid-stride loop makes them process the remainder elements.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;   // total threads == aligned wave capacity

    for (int i = idx; i < N; i += stride) {
        data[i] = data[i] * 2.0f + 1.0f;   // regular elements first, remainder drained
    }
}

void launch_wave_aligned(float* data, int N) {
    const int block_size = 256;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);                 // prop.multiProcessorCount: SMs
    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(     // resident blocks per SM
        &blocks_per_sm, aligned_drain_kernel, block_size, 0);

    int blocks_per_wave = prop.multiProcessorCount * blocks_per_sm;
    int orig_blocks = (N + block_size - 1) / block_size;

    // grid_wave_alignment: round up to a multiple of the wave size
    int aligned_blocks = ((orig_blocks + blocks_per_wave - 1) / blocks_per_wave)
                         * blocks_per_wave;

    // No separate tail kernel needed: the grid-stride loop absorbs the remainder.
    aligned_drain_kernel<<<aligned_blocks, block_size>>>(data, N);
}
```

## References
- CUTLASS `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp` (persistent and rasterized schedulers)
- Member strategy docs: strategies/grid_wave_alignment.md, strategies/tail_effect_mitigation.md
