# zero_copy_memory

## Overview
- Target architecture: all (the device must support mapped page-locked memory, i.e., `cudaDeviceProp.canMapHostMemory == 1`)
- Applicable SM: all
- Bottleneck type: transfer bandwidth / programming convenience (small-data scenarios)

## Principle

Zero-copy memory is a technique that maps host page-locked (pinned) memory into the device address space. Host memory allocated with `cudaHostAlloc` using the `cudaHostAllocMapped` flag (or `cudaHostRegister` with `cudaHostRegisterMapped`) can be accessed directly from a kernel through a device pointer, without explicit `cudaMemcpy` data movement.

Key points:
- **No explicit copy**: the host and the device share the same physical memory; data is naturally coherent
- **On-demand access**: device accesses read host memory over PCIe directly, transferring at cache-line granularity
- **Suited to small data or streaming access**: for data read or written only once, the bulk copy is eliminated
- **Zero overhead on integrated GPUs**: on Tegra/SoC, CPU and GPU share physical memory, so zero-copy has no extra bandwidth cost

On discrete GPUs, however, every zero-copy access traverses the PCIe bus: latency is far higher than device memory, and GPU caches cannot efficiently reuse the data. It pays off only when the accessed data volume is tiny (e.g., a scalar read once) or the reuse rate is extremely low.

## Applicable Scenarios

- Passing small parameter/configuration data (instead of `cudaMemcpy` + device memory)
- Data read once with no reuse (streaming access; discarded after reading)
- Integrated GPU / Tegra systems (CPU and GPU share physical memory; zero-copy is the best choice)
- Simplified programming model without explicit memory management
- Host and device frequently share small pieces of state data

## Implementation Notes

1. Check device support: `cudaDeviceProp.canMapHostMemory` should be 1
2. Allocate mapped pinned memory:
   ```c
   cudaHostAlloc(&host_ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
   ```
3. Obtain the device pointer: `cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);`
4. Use `dev_ptr` in the kernel like ordinary global memory
5. The host reads/writes `host_ptr` directly
6. Synchronization: ensure host/device accesses do not race around kernel launches (use streams or `cudaDeviceSynchronize`)
7. Release with `cudaFreeHost(host_ptr)` when done

Note: before calling `cudaHostGetDevicePointer`, mapping must be enabled by calling `cudaSetDeviceFlags(cudaDeviceMapHost)` before any other CUDA call; otherwise the call returns an error (Programming Guide §6.2.6.3).

## Code Example

```cuda
#include <cuda_runtime.h>

// Scenario: a kernel needs a few configuration parameters; small data volume
struct Config {
    float alpha;
    float beta;
    int   iterations;
    int   mode;
};

__global__ void kernel_with_params(float* output, const Config* config, int N) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;

    // read the configuration directly from mapped host memory
    // each warp reads it only a few times, so the latency is acceptable
    float a = config->alpha;
    float b = config->beta;
    int iters = config->iterations;

    float val = 0.0f;
    for (int i = 0; i < iters; i++) {
        val += a * output[idx] + b;
    }
    output[idx] = val;
}

void host_setup() {
    Config* h_config;
    Config* d_config;

    // allocate mapped pinned memory
    cudaHostAlloc(&h_config, sizeof(Config),
                  cudaHostAllocMapped | cudaHostAllocPortable);

    // obtain the device pointer
    cudaHostGetDevicePointer((void**)&d_config, h_config, 0);

    // the host writes the configuration directly
    h_config->alpha = 0.5f;
    h_config->beta = 1.0f;
    h_config->iterations = 10;
    h_config->mode = 2;

    // launch the kernel with the device pointer
    kernel_with_params<<<64, 256>>>(d_output, d_config, 64 * 256);

    // ... use the results ...

    cudaFreeHost(h_config);
}
```

## Caveats

- On discrete GPUs every zero-copy access goes over PCIe: high latency (~1-2 microseconds) and low bandwidth (~12 GB/s for PCIe 3.0 x16, vs. 1.5 TB/s+ for HBM); unsuitable for frequent access or high-reuse data
- GPU L1/L2 caches cannot reuse the data efficiently (coherence traffic costs cycles even when cached)
- Atomic operations on mapped page-locked memory are not atomic from the point of view of the host or other devices (Programming Guide §6.2.6.3)
- Concurrent host/device access to the same memory races; coordinate with synchronization primitives
- `cudaHostAllocMapped` memory is also pinned, so it counts against the total pinned-memory limit
- For large data, explicit `cudaMemcpyAsync` + device memory usually performs better (coalesced + high bandwidth)

## Runtime Pitfalls

- **Mapping not enabled before CUDA init** — calling `cudaHostGetDevicePointer` in a process that did not call `cudaSetDeviceFlags(cudaDeviceMapHost)` before any other CUDA call returns cudaErrorInvalidValue (1) and leaves the device pointer unusable. Fix/check: set the flag first thing at startup and check the return value.
- **Kernel dereferences a plain host pointer** — passing an ordinary host address or pageable `malloc` memory where a device pointer is expected makes the kernel fault with cudaErrorIllegalAddress (700). Fix/check: allocate with `cudaHostAllocMapped` and pass the pointer obtained from `cudaHostGetDevicePointer`.
- **Repeated reads inside the inner loop** — a config field fetched from mapped memory on every iteration issues a PCIe round trip each time, producing a large silent slowdown with no error. Fix/check: load the values into registers or shared memory once per block and reuse them.
- **Host write racing the kernel** — the CPU updating the mapped struct while the kernel reads it yields torn or stale parameters and nondeterministic results. Fix/check: write parameters before the launch, or synchronize the stream before mutating mapped memory.
- **Atomics on mapped host memory** — `atomicAdd` on a zero-copy buffer is not atomic across host and device, so counters silently lose updates. Fix/check: keep atomics in device global memory and copy the result back.
- **Freeing mapped memory while the kernel runs** — `cudaFreeHost` during an in-flight kernel invalidates the mapped pages and produces cudaErrorIllegalAddress (700) or a crash. Fix/check: synchronize the device before releasing mapped allocations.

## References

- CUDA C++ Programming Guide §6.2.6 "Page-Locked Host Memory"
- CUDA C++ Programming Guide §6.2.6.3 "Mapped Memory"
- CUDA Runtime API: `cudaHostAlloc` / `cudaHostAllocMapped` / `cudaHostGetDevicePointer`
- CUDA C++ Best Practices Guide §10.1.1 "Pinned Memory" and §10.1.3 "Zero Copy"
- Source anchor: CUDA C++ Programming Guide §6.2.6 "Page-Locked Host Memory".
