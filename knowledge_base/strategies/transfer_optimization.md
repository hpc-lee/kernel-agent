# transfer_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: PCIe transfer bandwidth / transfer overhead

## Principle

Host-device data transfers travel over the PCIe bus, whose bandwidth is far lower than the GPU's HBM (PCIe 4.0 x16 is roughly 32 GB/s, while H100 HBM3 is roughly 3 TB/s). Transfer optimization reduces the PCIe bottleneck by reducing the amount of transferred data, increasing transfer efficiency, and hiding transfer latency.

Core strategies:
- **Pinned memory (page-locked memory)**: host memory allocated with `cudaMallocHost` / `cudaHostAlloc` is never paged out by the OS, so DMA can access it directly; transfer bandwidth is 2x or more higher than with pageable memory
- **Asynchronous transfers**: `cudaMemcpyAsync` + streams overlap transfers with kernel compute, hiding transfer latency
- **Merging small transfers**: combine many small `cudaMemcpy` calls into one large transfer to amortize launch overhead (each transfer has a fixed overhead of roughly 1-10 microseconds)
- **Reducing the total transfer volume**: transfer only what is necessary, reuse data already on the GPU, and compute in place

## Applicable Scenarios

- Data transfers occupy a large share of total runtime (visible in Nsight Systems / legacy `nvprof`)
- Many small transfers (each < 1MB), where launch overhead dominates
- Transfers using pageable host memory (plain `malloc`)
- Transfers and compute execute serially without overlap
- Frequent CPU-GPU data round trips

## Implementation Notes

1. Analyze the timeline with Nsight Systems to confirm transfer time and the bottleneck
2. Replace pageable host memory with pinned memory:
   ```c
   // float* h_data = (float*)malloc(size);  // slow
   float* h_data;
   cudaMallocHost(&h_data, size);  // fast, supports async
   ```
3. Replace `cudaMemcpy` with `cudaMemcpyAsync` and pair it with streams
4. Merge small transfers: pack multiple small packets into one pinned buffer and transfer once
5. Maximize per-transfer size: PCIe bandwidth improves with transfer size and approaches its peak above 1MB
6. Avoid unnecessary transfers:
   - Do not repeatedly copy data that can be reused on the GPU
   - Generate data on the GPU when possible
   - Keep intermediate results on the GPU; transfer back only the final results
7. Use `cudaMemcpyAsync` + multiple streams + double buffering to overlap transfers and compute (see pipeline_parallelism)

## Code Example

```cuda
#include <cuda_runtime.h>

// Scenario: multi-batch data processing; each batch needs a transfer + kernel
// Original: serial pageable transfers, large per-call launch overhead
// Optimized: pinned memory + asynchronous + merged transfers

__global__ void process_batch(float* out, const float* in, int N) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < N) out[idx] = in[idx] * 2.0f + 1.0f;
}

void optimized_transfer(int batch_count, int batch_size) {
    size_t batch_bytes = batch_size * sizeof(float);
    size_t total_bytes = batch_count * batch_bytes;

    float *h_in, *h_out;   // pinned host memory
    float *d_in, *d_out;   // device memory

    // Use pinned memory to enable direct DMA transfers
    cudaMallocHost(&h_in, total_bytes);
    cudaMallocHost(&h_out, total_bytes);
    cudaMalloc(&d_in, total_bytes);
    cudaMalloc(&d_out, total_bytes);

    // initialize the host data (omitted)
    // for (int i = 0; i < batch_count * batch_size; i++) h_in[i] = ...;

    // === Strategy 1: one merged transfer (copy all batches at once) ===
    // Much faster than batch_count separate transfers (amortizes launch overhead)
    cudaMemcpy(d_in, h_in, total_bytes, cudaMemcpyHostToDevice);

    // === Strategy 2: multi-stream pipeline to overlap transfer and compute ===
    const int N_STREAMS = 4;
    cudaStream_t streams[N_STREAMS];
    for (int i = 0; i < N_STREAMS; i++) {
        cudaStreamCreate(&streams[i]);
    }

    for (int b = 0; b < batch_count; b++) {
        int s = b % N_STREAMS;
        size_t offset = b * batch_size;

        // if the batches arrive asynchronously (streaming), use async transfers;
        // in this example all data is already on the device, so compute directly
        process_batch<<<(batch_size + 255) / 256, 256, 0, streams[s]>>>(
            d_out + offset, d_in + offset, batch_size);
    }

    // copy everything back in one merged transfer
    cudaMemcpy(h_out, d_out, total_bytes, cudaMemcpyDeviceToHost);

    // alternatively, copy each batch back asynchronously as it completes,
    // overlapping it with the compute of later batches
    // (see pipeline_parallelism)

    cudaDeviceSynchronize();

    // free the pinned memory
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    cudaFree(d_in);
    cudaFree(d_out);
    for (int i = 0; i < N_STREAMS; i++) cudaStreamDestroy(streams[i]);
}
```

## Caveats

- Pinned memory is a scarce resource (physical pages are locked and cannot be swapped out); excessive use degrades overall system performance. Free it as soon as possible
- Asynchronous transfers require pinned host memory; `cudaMemcpyAsync` over pageable memory degrades to a synchronous copy
- Merging transfers increases memory usage (larger buffers needed); balance the trade-off
- Overlapping transfers and compute requires: pinned memory + asynchronous APIs + multiple streams + hardware that supports concurrency
- The default stream (NULL stream) has implicit synchronization with other streams; do not issue async transfers on the default stream
- Mind the end-to-end data volume: transfer optimization cannot replace algorithmic reductions of the transfer volume (do not transfer what you do not have to)

## Runtime Pitfalls

- **Async copy over pageable memory** — `cudaMemcpyAsync` from a plain `malloc` buffer silently degrades to a synchronous copy, so streams never overlap and the timeline stays serialized with no error. Fix/check: allocate with `cudaMallocHost` and confirm pinning before measuring overlap.
- **Host read before the async copy finishes** — touching `h_out` before `cudaStreamSynchronize` or an event wait returns stale or partially copied data and can later surface as cudaErrorInvalidValue (1). Fix/check: synchronize the copy's stream (or wait on its event) before reading the host buffer.
- **Default-stream serialization** — issuing copies on the NULL stream while kernels run on other streams triggers implicit synchronization and kills overlap; performance regresses silently. Fix/check: create streams with `cudaStreamNonBlocking` and enqueue both copies and kernels on those streams.
- **Pinned-memory allocation failure** — `cudaMallocHost` for large merged buffers exhausts the pinned pool and returns cudaErrorMemoryAllocation (2), leaving null pointers that fault later. Fix/check: check every allocation, keep pinned buffers small, and free them as soon as the transfer completes.
- **Wrong copy direction** — passing `cudaMemcpyHostToDevice` for a host-bound or device-to-device transfer returns cudaErrorInvalidMemcpyDirection (21) and leaves the destination unchanged. Fix/check: derive the direction from the pointer locations and inspect every copy's return code.
- **Freeing pinned memory with a transfer in flight** — `cudaFreeHost` before the asynchronous copy completes invalidates the DMA buffer and produces cudaErrorIllegalAddress (700) or corrupted results. Fix/check: synchronize the stream before freeing.

## References

- CUDA C++ Programming Guide §6.2.6 "Page-Locked Host Memory"
- CUDA C++ Programming Guide §6.2.8.5 "Streams"
- CUDA C++ Best Practices Guide §10.1.1 "Pinned Memory"
- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device"
- CUDA Runtime API: `cudaMallocHost` / `cudaMemcpyAsync`
- Source anchor: CUDA C++ Programming Guide §6.2.6 "Page-Locked Host Memory".
