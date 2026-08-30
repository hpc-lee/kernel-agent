# pipeline_parallelism

## Overview
- Target architecture: all (requires a device with asyncEngineCount >= 1)
- Bottleneck type: PCIe transfer / compute-transfer overlap
- Expected gain: high (when transfers and compute overlap fully, total time = max(transfer, compute) instead of their sum)

## Principle

In CUDA programs, data transfers (H2D/D2H) and kernel compute can usually run concurrently. With the serial approach — "transfer everything, compute everything, transfer back" — the total time is the transfer time plus the compute time. Pipeline parallelism splits the data into chunks (batches) and uses multiple streams to interleave each chunk's H2D transfer, kernel compute, and D2H transfer, so the transfers and compute of different chunks overlap in time.

Key mechanisms:
- **Multiple streams**: operations in different streams can execute concurrently (when the hardware allows)
- **Double buffering (staging)**: each stream has its own staging buffers, so transfers do not contend with compute over the same memory
- **Asynchronous operations**: `cudaMemcpyAsync` and `kernel<<<..., stream>>>` are non-blocking; the host only queues work

With N chunks, the ideal total time is transfer time + N x compute time (or vice versa) — i.e., the transfer is fully hidden. More chunks overlap better, but scheduling overhead grows; 2-4 streams usually strike a good balance.

## Applicable Scenarios

- Both data transfer and kernel compute occupy a meaningful share of runtime; serial execution wastes resources
- The data can be split into independent chunks processed batch by batch (embarrassingly parallel)
- PCIe transfer time is non-negligible (large data sets, weak GPUs, strong-compute cases excluded)
- The GPU supports concurrent copies and compute (`asyncEngineCount` >= 1)

## Implementation Notes

1. Split the data into equal-sized chunks (2-4 streams are usually enough)
2. Allocate independent pinned host staging buffers and device buffers per stream
3. Create multiple CUDA streams (`cudaStreamCreate`)
4. Schedule in a pipeline fashion:
   ```
   Stream 0: H2D[0] -> Compute[0] -> D2H[0]
   Stream 1:         H2D[1] -> Compute[1] -> D2H[1]
   Stream 2:                 H2D[2] -> Compute[2] -> D2H[2]
   ```
5. Use asynchronous APIs everywhere (`cudaMemcpyAsync`, kernel launches with a stream)
6. The host loop enqueues commands to each stream, then synchronizes at the end
7. Verify the overlap with Nsight Systems (the timeline should show transfer and compute bars overlapping)

## Code Example

```cuda
#include <cuda_runtime.h>

__global__ void vec_process(float* out, const float* in, int N) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < N) {
        out[idx] = sinf(in[idx]) * cosf(in[idx]);
    }
}

void pipeline_process(float* h_input, float* h_output, int total_size, int n_streams = 4) {
    int chunk_size = total_size / n_streams;
    size_t chunk_bytes = chunk_size * sizeof(float);

    // One pinned staging buffer per stream (double buffering)
    float **h_staging_in = new float*[n_streams];
    float **h_staging_out = new float*[n_streams];
    float **d_in = new float*[n_streams];
    float **d_out = new float*[n_streams];
    cudaStream_t *streams = new cudaStream_t[n_streams];

    for (int i = 0; i < n_streams; i++) {
        cudaMallocHost(&h_staging_in[i], chunk_bytes);
        cudaMallocHost(&h_staging_out[i], chunk_bytes);
        cudaMalloc(&d_in[i], chunk_bytes);
        cudaMalloc(&d_out[i], chunk_bytes);
        cudaStreamCreate(&streams[i]);
    }

    // Fill the chunked data (in real scenarios data may arrive in a stream)
    for (int i = 0; i < n_streams; i++) {
        memcpy(h_staging_in[i], h_input + i * chunk_size, chunk_bytes);
    }

    // === Pipeline: enqueue all stream commands ===
    for (int i = 0; i < n_streams; i++) {
        int offset = i * chunk_size;

        // 1. Asynchronous H2D transfer
        cudaMemcpyAsync(d_in[i], h_staging_in[i], chunk_bytes,
                        cudaMemcpyHostToDevice, streams[i]);

        // 2. Kernel compute (same stream, runs after the H2D copy)
        vec_process<<<(chunk_size + 255) / 256, 256, 0, streams[i]>>>(
            d_out[i], d_in[i], chunk_size);

        // 3. Asynchronous D2H transfer (runs after the kernel)
        cudaMemcpyAsync(h_staging_out[i], d_out[i], chunk_bytes,
                        cudaMemcpyDeviceToHost, streams[i]);
    }

    // Wait for all streams to finish
    for (int i = 0; i < n_streams; i++) {
        cudaStreamSynchronize(streams[i]);
        // merge the results
        memcpy(h_output + i * chunk_size, h_staging_out[i], chunk_bytes);
    }

    // Cleanup
    for (int i = 0; i < n_streams; i++) {
        cudaFreeHost(h_staging_in[i]);
        cudaFreeHost(h_staging_out[i]);
        cudaFree(d_in[i]);
        cudaFree(d_out[i]);
        cudaStreamDestroy(streams[i]);
    }
    delete[] h_staging_in;
    delete[] h_staging_out;
    delete[] d_in;
    delete[] d_out;
    delete[] streams;
}
```

## Caveats

- Pinned host memory (`cudaMallocHost`) is mandatory; otherwise `cudaMemcpyAsync` degrades to a synchronous copy
- Each stream needs its own host and device buffers, otherwise data races occur
- Chunks that are too small increase scheduling overhead; chunks that are too large under-overlap; as a rule of thumb each transfer should be >= 1MB
- The GPU must support concurrent copy and compute (`cudaDeviceProp.asyncEngineCount` >= 1)
- The default stream (NULL stream) has implicit synchronization with all non-default streams; do not mix them
- The actual overlap depends on the number of hardware engines (compute + copy engines) and workload balance
- Verifying the overlap with the Nsight Systems timeline is a necessary tuning step
- When compute time dominates transfer time, the gain is limited (compute is the bottleneck)

## References

- CUDA C++ Programming Guide §6.2.8.5 "Streams"
- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution"
- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device"
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
