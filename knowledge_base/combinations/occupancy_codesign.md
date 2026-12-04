# occupancy_codesign

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): launch_bounds_tuning -> shared_memory_optimization -> register_pressure_reduction
- Target architecture: all
- Bottleneck type: occupancy (register or shared-memory limits cap resident warps)

## Principle
Occupancy is jointly limited by registers and shared memory. launch_bounds/maxrregcount set the per-thread register budget, shared-memory optimization reduces per-block shared memory, and register-pressure reduction keeps the hot loop within the new budget. Tune the three together against the NCU occupancy limiter instead of optimizing one resource in isolation.

CUTLASS passes the device limits through `include/cutlass/kernel_hardware_info.h` (`KernelHardwareInfo`) and trades tile size against residency in `include/cutlass/gemm/threadblock/mma_multistage.h`.

## Applicable Scenarios
- the NCU occupancy limiter is registers or shared memory
- achieved occupancy is close to theoretical but below the latency-hiding threshold
- tile size or launch bounds can change without losing reuse
- the kernel is latency-bound rather than bandwidth-bound

## Code Example
```cuda
#define BLOCK 256
#define BLOCKS_PER_SM 4

// [launch_bounds_tuning] cap registers so four blocks fit per SM.
// [shared_memory_optimization] dynamic smem is sized for the chosen block count.
// [register_pressure_reduction] keep the hot loop inside the register budget.
__global__ void __launch_bounds__(BLOCK, BLOCKS_PER_SM)
occupancy_kernel(float* out, const float* in, int n) {
    extern __shared__ float smem[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.f;
    smem[threadIdx.x] = v;
    __syncthreads();
    if (i < n) out[i] = smem[threadIdx.x] * 2.f;
}

// Host: cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
//       occupancy_kernel<<<grid, BLOCK, bytes>>>(out, in, n);
```

## References
- CUDA C Programming Guide: Occupancy, launch bounds, shared memory; Nsight Compute Occupancy section (limiter: registers/shared).
- CUTLASS `include/cutlass/kernel_hardware_info.h` (SM count and cluster limits)
- CUTLASS `include/cutlass/gemm/threadblock/mma_multistage.h` (tile and occupancy tradeoff)
- Member strategy docs: strategies/launch_bounds_tuning.md, strategies/shared_memory_optimization.md, strategies/register_pressure_reduction.md
