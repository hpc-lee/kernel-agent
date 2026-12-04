# dynamic_parallelism

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: sm_35+ (CDP1); sm_90+ (improved CDP2)
- Bottleneck type: API overhead / CPU-GPU round-trip latency

## Principle

CUDA Dynamic Parallelism (CDP) allows a kernel running on the device to launch other kernels directly,
without returning to the host. This lets recursive and adaptive algorithms complete inside the GPU,
avoiding CPU-GPU round-trip latency and API overhead.

Traditional model: CPU launches kernel → GPU executes → returns to CPU → CPU decides whether to
continue → launches kernel again
CDP model: CPU launches the parent kernel → the parent kernel on the GPU launches child kernels →
recursive execution → finally returns

Advantages of CDP:
- **Reduced CPU-GPU communication**: recursive/adaptive decisions are made entirely on the GPU
- **Dynamic work assignment**: the number and configuration of child kernels can be decided at runtime
  based on the data
- **Reduced API call overhead**: device-side launch overhead is lower than host→device launches

CDP has two versions:
- **CDP1** (sm_35+): the parent kernel launches child kernels, which execute in the same stream;
  `cudaDeviceSynchronize()` is needed to wait for the children to finish
- **CDP2** (sm_90+): improved launch overhead and programmability; supports more launch configurations

## Applicable Scenarios

- Recursive algorithms (e.g., adaptive mesh refinement, recursive sorting, divide-and-conquer algorithms)
- Adaptive algorithms (the amount of computation for the next step is decided dynamically during execution)
- Irregular problems (each task may generate a different number of subtasks)
- Current implementations need control decisions on the CPU with many kernel launches
- Data-driven parallel patterns such as tree traversal and graph algorithms

## Implementation Notes

1. **Enable CDP**:
   - Compile with `-rdc=true` (or `--relocatable-device-code=true`)
   - Link with `-lcudadevrt` (CUDA device runtime)
   - The device must support CDP (query attributes such as `cudaDevAttrCdpSupport`)
2. **Device-side launch**:
   - Use the `<<<>>>` syntax inside device functions to launch child kernels
   - Use `cudaDeviceSynchronize()` to wait for child kernels to complete
3. **Recursive pattern**:
   - A parent thread launches a child kernel that processes smaller subproblems
   - Control the recursion depth to avoid overflowing the device runtime stack
4. **Stream management**:
   - Child kernels execute in the parent kernel's stream by default
   - New streams can be created on the device for concurrency
5. **Memory management**:
   - Child kernels share the same global memory space as the parent kernel
   - `cudaMalloc` / `cudaFree` can be used (CDP2 recommends `cudaMallocAsync`)

## Code Example

```cuda
// Example: quicksort with CDP
__device__ void partition(float* data, int left, int right, int& pivot_idx) {
    // ... partition logic ...
}

__global__ void quicksort_cdp(float* data, int left, int right) {
    if (left >= right) return;

    int pivot_idx;
    partition(data, left, right, pivot_idx);

    // Recursively launch child kernels for the two sub-ranges
    if (left < pivot_idx - 1) {
        quicksort_cdp<<<1, 1>>>(data, left, pivot_idx - 1);
    }
    if (pivot_idx + 1 < right) {
        quicksort_cdp<<<1, 1>>>(data, pivot_idx + 1, right);
    }

    // Wait for the child kernels to complete
    cudaDeviceSynchronize();
}

// Host-side launch
void launch_quicksort(float* d_data, int N) {
    quicksort_cdp<<<1, 1>>>(d_data, 0, N - 1);
    cudaDeviceSynchronize();
}

// Example: adaptive mesh refinement
__global__ void adaptive_refine(float* grid, int level, int max_level) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check whether the current cell needs refinement
    bool needs_refine = check_error(grid, idx, level);

    if (needs_refine && level < max_level) {
        // Launch a child grid to process the refined cells
        int child_blocks = 4;  // each cell is refined into 4
        adaptive_refine<<<child_blocks, 256>>>(grid, level + 1, max_level);
        cudaDeviceSynchronize();
    } else {
        // Compute directly
        compute_cell(grid, idx, level);
    }
}
```

## Caveats

- CDP has additional runtime overhead and resource usage (the device runtime)
- Excessive recursion depth can exhaust device resources; set a depth limit
- The child kernel configuration (grid/block sizes) must be chosen carefully
- Debugging CDP code is harder than ordinary CUDA code
- CDP increases register and shared memory usage, lowering occupancy
- CDP2 on sm_90+ is significantly improved, but still needs a cost-benefit analysis
- For simple loop structures, CDP may be less efficient than explicit iteration
- PDL (Programmatic Dependent Launch, sm_90+) can replace CDP in some scenarios with lower overhead

## Runtime Pitfalls

- **Parent stack exhausted by unbounded recursion** — recursing without a depth limit consumes the device runtime stack, so child launches begin failing inside the parent while the host launch still reports success. Fix/check: cap the recursion depth and propagate a device-side failure flag back to the host.
- **One child launch per matching thread** — a predicate evaluated per thread launches a child grid from every matching thread, exceeding the pending-launch limit or degenerating into launch serialization; unchecked, it leaves the output silently incomplete. Fix/check: compact the work items, have one thread per block launch a single child over the compacted list, and check device-side errors.
- **Host sees success while children fail** — a child kernel fault is not reported by the parent launch and surfaces only at the final `cudaDeviceSynchronize` as `cudaErrorLaunchFailure` (719) with no indication of which child failed. Fix/check: have children atomically set a failure flag, then synchronize and check both the flag and the sync return.
- **Device heap exhaustion in child allocations** — device-side `cudaMalloc` returns null once the device heap is used up, and dereferencing it in the child raises `cudaErrorIllegalAddress` (700). Fix/check: raise `cudaLimitMallocHeapSize` at startup, check every device-side allocation, and prefer `cudaMallocAsync` or parent-preallocated scratch.

## References

- CUDA C++ Programming Guide §13 "CUDA Dynamic Parallelism"
- CUDA C++ Programming Guide §13.6 "Legacy CUDA Dynamic Parallelism (CDP1)"
- CUDA C++ Best Practices Guide "Dynamic Parallelism"
- CUDA Runtime API: `cudaDeviceGetAttribute` with `cudaDevAttrConcurrentKernels`
