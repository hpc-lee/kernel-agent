# resource_balanced_design

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency / resource-limited

## Principle

CUDA kernels are limited by three kinds of hardware resources: **registers**, **shared
memory**, and **thread slots**. All are finite per SM; whichever runs out first becomes the
limiting factor for occupancy.

Resource balanced design means deliberately balancing register, shared memory, and thread
usage when designing a kernel so that they approach their limits at roughly the same time,
rather than one being severely scarce while others sit largely idle.

Key metrics:
- **Registers per thread**: affects the number of warps resident per SM
- **Shared memory per block**: affects the number of blocks resident per SM
- **Block size**: determines the thread slots each block occupies

Ideal state: reducing the usage of any single resource cannot meaningfully increase occupancy,
because the others are already saturated. In this state hardware resource utilization is
maximized.

## Applicable Scenarios

- NCU shows one resource severely limiting occupancy while another is idle
  - e.g., registers limit occupancy, but shared memory is only 10% used
  - e.g., shared memory limits the block count, but registers are only 30% used
- Occupancy is low but it is unclear where to optimize
- The kernel has been through basic optimizations and needs fine-tuning for peak performance
- Resource usage is severely imbalanced

## Implementation Notes

1. **Analyze current resource usage**:
   - Compile with `--ptxas-options=-v` to see register and shared memory usage
   - Use NCU to see achieved occupancy and the resource limiting reason
   - Calculate: registers, shared memory, and max threads per SM
2. **Identify the bottleneck resource**:
   - Register bottleneck: reduce per-thread registers (fewer local variables, less unrolling)
   - Shared memory bottleneck: reduce shared memory usage (smaller tiles, buffer reuse)
   - Thread slot bottleneck: increase block size (fewer blocks, same thread count)
3. **Adjust toward balance**:
   - If registers are plentiful -> increase per-thread work (larger register tiles)
   - If shared memory is plentiful -> enlarge shared memory tiles or add pipeline stages
   - If thread slots are free -> shrink block size to increase the block count
4. **Use `__launch_bounds__`**:
   - Explicitly specify the maximum thread count and minimum block count to guide the
     compiler's resource allocation
5. **Iterate and verify**: measure performance after each adjustment to find the best
   balance point

## Code Example

```cuda
// Example: balancing registers and shared memory

// Original version: many registers, little shared memory -> register bottleneck
__global__ void imbalanced_kernel(float* out, const float* in, int N) {
    // Uses many registers (large register tile)
    float reg[32];  // 32 floats = 128 bytes -> many registers
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = 0; i < 32 && idx + i * gridDim.x * blockDim.x < N; i++) {
        reg[i] = in[idx + i * gridDim.x * blockDim.x];
    }

    __shared__ float smem[256];  // little shared memory used
    // ... computation ...
}

// Balanced version: fewer registers, more shared memory utilization
__global__ void
__launch_bounds__(256, 8)  // target: at least 8 blocks per SM
balanced_kernel(float* out, const float* in, int N) {
    float reg[8];  // reduced to 8 registers
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Use more shared memory for data reuse
    __shared__ float smem[1024];  // increased shared memory usage

    // Load data from shared memory into registers
    load_tile(smem, in, idx, threadIdx.x, blockIdx.x);
    __syncthreads();

    for (int i = 0; i < 8; i++) {
        reg[i] = smem[threadIdx.x + i * 32];
    }

    // ... computation ...
    __syncthreads();
}

// Host side: analyze resource bottlenecks with the occupancy API
void analyze_kernel_resources(void* kernel, int block_size) {
    int sm_regs, sm_smem, sm_max_threads;
    cudaDeviceGetAttribute(&sm_regs, cudaDevAttrMaxRegistersPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&sm_max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    cudaDeviceGetAttribute(&sm_smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
    // Note: 48KB per block is the default carveout; query the device attribute
    // for the max (e.g., 164KB on A100) as done above.

    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, kernel, block_size, 0);

    float occupancy = (float)(blocks_per_sm * block_size) / sm_max_threads;
    printf("Occupancy: %.1f%%, Blocks/SM: %d\n", occupancy * 100, blocks_per_sm);

    // Compile-time: nvcc --ptxas-options=-v outputs registers/thread and smem/block
    // Then compute:
    // register limit = sm_regs / (regs_per_thread * block_size)
    // SMEM limit     = sm_smem / smem_per_block
    // thread limit   = sm_max_threads / block_size
    // actual blocks/SM = min(register limit, SMEM limit, thread limit)
}
```

## Caveats

- Balanced does not mean every resource at 100% — the optimum performance point is usually
  near balance but not necessarily exactly at it
- Performance depends not only on occupancy, but also on per-thread execution efficiency and
  memory access patterns
- Too low a minBlocks in `__launch_bounds__` may lead to excessive register allocation;
  too high may cause spilling
- Resource budgets differ greatly across architectures (A100: 65536 regs/SM, 164KB smem/SM,
  2048 threads/SM)
- Tuning must be done on the target hardware
- Kernels using dynamic shared memory must consider the smem size's impact on occupancy

## Runtime Pitfalls

- **Unachievable minBlocks pins registers for nothing** — `__launch_bounds__(256, 8)` when shared memory or thread slots permit fewer blocks makes the compiler cut registers with no block-count gain, so the kernel spills and slows. Fix/check: compute min(register limit, SMEM limit, thread limit) from the device attributes before choosing minBlocksPerMultiprocessor.
- **Dynamic shared memory without opt-in** — moving the enlarged tile to `extern __shared__` and launching with more than the 48 KB default fails with cudaErrorInvalidValue (1). Fix/check: call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` and pass the same byte count at launch.
- **Oversized block rejected** — enlarging the block to free thread slots can exceed the device maxThreadsPerBlock and the launch returns cudaErrorInvalidConfiguration (9), while exceeding the kernel launch bounds returns cudaErrorLaunchOutOfResources (701). Fix/check: clamp blockDim against `cudaDevAttrMaxThreadsPerBlock` and the launch-bounds value.
- **Rebalancing into a new bottleneck** — moving data from registers into the enlarged shared buffer can add bank conflicts and extra `__syncthreads()`, so the balanced kernel runs slower than the register-heavy one at higher occupancy. Fix/check: compare shared-memory throughput and barrier stalls in NCU and re-swizzle the layout.
- **Per-thread data placed in shared memory** — treating the shared buffer as private per-thread storage when blockDim exceeds the array extent writes out of bounds and corrupts neighboring shared arrays with no API error. Fix/check: size shared arrays from blockDim or guard every index against the array extent.
- **Occupancy estimate with the wrong dynamic size** — querying `cudaOccupancyMaxActiveBlocksPerMultiprocessor` with dynamicSMemSize=0 while the launch passes a nonzero size overestimates resident blocks, so the tuning target is never reached. Fix/check: pass the exact dynamic smem size used at launch to the occupancy API.

## References

- CUDA C++ Programming Guide §10.38 "Launch Bounds"
- CUDA C++ Programming Guide §20 "Compute Capabilities" (resource specifications per architecture)
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- PTX ISA: `.maxnreg`, `.maxntid`, `.minnctapersm` performance-tuning directives
- Nsight Compute: occupancy-related metrics
- Source anchor: CUDA C++ Programming Guide §10.38 "Launch Bounds". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/kernel_hardware_info.h`.
