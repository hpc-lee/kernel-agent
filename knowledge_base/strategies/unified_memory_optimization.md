# unified_memory_optimization

## Overview
- Target architecture: all (full Unified Memory support requires the device properties in Programming Guide §24.1.1, e.g., pageableMemoryAccess = 1, typically Pascal sm_60+ on 64-bit Linux; other platforms support managed memory with reduced features)
- Bottleneck type: memory bandwidth (on-demand migration latency caused by page faults)
- Expected gain: medium (reducing page faults and on-demand migration approaches explicit memcpy performance)

## Principle

Unified Memory provides a single address space: host and device access the same data through the same pointers, and the CUDA driver migrates data between CPU and GPU on demand. It simplifies programming, but the default on-demand page migration causes many page faults and small page-granularity (typically 4 KB on x86-64) migrations, performing far below explicit `cudaMemcpy`.

Two core APIs steer migration explicitly and drastically cut page-fault overhead:
- **`cudaMemPrefetchAsync`**: asynchronously prefetches a whole data range to the target processor (CPU or GPU) in large contiguous migrations, reaching bandwidth close to `cudaMemcpy`
- **`cudaMemAdvise`**: provides access-pattern hints to the driver, including:
  - `cudaMemAdviseSetPreferredLocation`: hints where the data should preferably reside
  - `cudaMemAdviseSetReadMostly`: read-only data can be cached on all processors, avoiding migrations for reads
  - `cudaMemAdviseSetAccessedBy`: lets a device establish its page table mappings ahead of time, avoiding faults on first access

A sensible combination of prefetch + advise brings Unified Memory close to the performance of manually managed explicit copies while keeping its programming convenience.

## Applicable Scenarios

- Unified Memory code using `cudaMallocManaged` or `__managed__` variables
- Many page faults on first GPU access (migration traffic visible in NCU / `nvidia-smi`)
- Simplified memory management is desired, but near-native performance is still required
- Complex cross CPU/GPU data structures (linked lists, trees, nested objects) that are hard to copy explicitly
- Data migration management in multi-GPU scenarios

## Implementation Notes

1. Allocate Unified Memory with `cudaMallocManaged` (or use `__managed__` variables)
2. Before GPU compute starts, prefetch the data to the GPU with `cudaMemPrefetchAsync`:
   ```c
   cudaMemLocation loc = {cudaMemLocationTypeDevice, gpu_id};
   cudaMemPrefetchAsync(data, size, loc, 0, stream);  // (devPtr, count, location, flags, stream)
   ```
3. After the compute, if the host needs the results, prefetch back to the CPU
4. Set `cudaMemAdviseSetReadMostly` for read-only data to avoid write-back migrations
5. Set `cudaMemAdviseSetPreferredLocation` for data that is known to reside on the GPU
6. In multi-GPU scenarios, use `cudaMemAdviseSetAccessedBy` so every accessing device establishes its mappings
7. Pair with streams so prefetching overlaps with compute and other transfers

## Code Example

```cuda
#include <cuda_runtime.h>

__global__ void compute_kernel(float* data, int N) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < N) {
        data[idx] = data[idx] * 2.0f + 1.0f;
    }
}

void unified_memory_optimized(int N) {
    float* data;
    size_t size = N * sizeof(float);

    // allocate Unified Memory
    cudaMallocManaged(&data, size);

    // host initialization
    for (int i = 0; i < N; i++) data[i] = (float)i;

    int gpu_id = 0;
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // === Optimization 1: access hints ===
    // data is mainly used on the GPU; prefer it to reside there
    cudaMemLocation gpu_loc = {cudaMemLocationTypeDevice, gpu_id};
    cudaMemAdvise(data, size, cudaMemAdviseSetPreferredLocation, gpu_loc);

    // the GPU will access this data (establish page tables; fewer first-access faults)
    cudaMemAdvise(data, size, cudaMemAdviseSetAccessedBy, gpu_loc);

    // === Optimization 2: prefetch to the GPU ===
    // asynchronous prefetch in large contiguous chunks; bandwidth close to cudaMemcpy
    cudaMemPrefetchAsync(data, size, gpu_loc, 0, stream);

    // launch the kernel (same stream; runs after the prefetch completes)
    compute_kernel<<<(N + 255) / 256, 256, 0, stream>>>(data, N);

    // === after the compute, if the host needs to read the results, prefetch back ===
    cudaMemLocation cpu_loc = {cudaMemLocationTypeHost, 0};
    cudaMemPrefetchAsync(data, size, cpu_loc, 0, stream);

    cudaStreamSynchronize(stream);

    // safe to read on the host
    printf("data[0] = %f\n", data[0]);

    cudaFree(data);
    cudaStreamDestroy(stream);
}
```

## Caveats

- `cudaMemPrefetchAsync` is asynchronous; it must be used on the right stream and paired with synchronization
- Prefetching does not change the semantics of the data; it only migrates it earlier — the data is still managed by Unified Memory
- `cudaMemAdvise` is only a hint: the driver may ignore it (e.g., under memory pressure) without affecting correctness
- `cudaMemAdviseSetReadMostly` keeps a copy on each processor, increasing total memory usage (use it only for read-only data)
- On systems without full Unified Memory support (some virtualized environments, Windows WDDM), behavior may fall back to reduced functionality
- For extreme performance requirements, explicit `cudaMalloc` + `cudaMemcpyAsync` is still recommended; Unified Memory suits development-efficiency-first scenarios
- In multi-GPU scenarios, prefetching to the correct GPU ID matters; a wrong target triggers device-to-device migrations

## References

- CUDA C++ Programming Guide §24.1.1 "System Requirements for Unified Memory"
- CUDA C++ Programming Guide §24.1.2.8 "Performance Hints"
- CUDA C++ Programming Guide §24.1.2.8.1 "Data Prefetching" (cudaMemPrefetchAsync)
- CUDA C++ Programming Guide §24.1.2.8.3 "Data Usage Hints" (cudaMemAdvise)
- CUDA Runtime API: `cudaMemPrefetchAsync`
- CUDA Runtime API: `cudaMemAdvise`
