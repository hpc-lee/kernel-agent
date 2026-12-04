# asynchronous_execution

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all
- Bottleneck type: API overhead / CPU-GPU synchronization latency

## Principle

Default CUDA operations (e.g., `cudaMemcpy`, and immediately synchronizing after an ordinary kernel launch) are synchronous —
the CPU waits for the GPU to finish before continuing. This makes the CPU and GPU work serially and leaves the GPU underutilized.

Asynchronous execution uses CUDA Streams and Events to let the CPU and GPU work in parallel,
while the GPU itself can also overlap multiple independent operations:

- **Streams**: a stream is a sequence of GPU operations that execute in order. Operations in different streams can run concurrently.
- **Events**: events synchronize operations across streams, or measure the duration of operations.
- **Async memcpy**: `cudaMemcpyAsync` executes asynchronously on a stream and can overlap with kernel execution.

Key benefits:
1. **CPU-GPU overlap**: the GPU executes while the CPU prepares the next stage of work
2. **Inter-kernel concurrency**: multiple small kernels execute on the GPU at the same time, improving utilization
3. **Compute-transfer overlap**: `cudaMemcpyAsync` + kernels on different streams hide PCIe transfer latency
4. **Avoiding mid-stream synchronization**: no need for `cudaDeviceSynchronize()` at every step, reducing CPU wait time

## Applicable Scenarios

- The code uses `cudaDeviceSynchronize()` or synchronous memcpy heavily
- CPU data preparation and GPU computation run serially
- Multiple independent kernels can execute in parallel
- Host-to-device data transfers can overlap with kernel computation
- NCU shows obvious idle gaps on the GPU

## Implementation Notes

1. **Create multiple streams**:
   - `cudaStreamCreate(&stream)` or `cudaStreamCreateWithPriority`
   - One compute stream, one H-to-D stream, one D-to-H stream (to overlap compute and transfers)
2. **Use asynchronous APIs**:
   - `cudaMemcpyAsync` instead of `cudaMemcpy`
   - Kernel launches are already asynchronous (pass the stream argument)
3. **Synchronize with events**:
   - `cudaEventRecord(event, stream)` records an event
   - `cudaStreamWaitEvent(stream, event, 0)` makes a stream wait on an event
   - Use these instead of `cudaDeviceSynchronize()` for fine-grained synchronization
4. **Overlap compute and transfers**:
   - Double buffering + multiple streams: transfer the next batch on one stream while another stream computes the current batch
5. **Reduce synchronization points**:
   - Synchronize only when necessary (e.g., when results must be read back)
   - Use stream-ordered memory allocation (`cudaMallocAsync`) to avoid synchronization

## Code Example

```cuda
// Example 1: overlap compute and transfers (double buffering + multiple streams)
void overlap_compute_transfer(float* h_input, float* h_output,
                               float* d_buf0, float* d_buf1,
                               float* d_out0, float* d_out1,
                               int batch_size, int num_batches) {
    cudaStream_t stream0, stream1;
    cudaStreamCreate(&stream0);
    cudaStreamCreate(&stream1);

    // Transfer batch 0 into buffer 0 first, on the same stream that will compute it
    cudaMemcpyAsync(d_buf0, h_input, batch_size * sizeof(float),
                    cudaMemcpyHostToDevice, stream0);

    for (int i = 0; i < num_batches; i++) {
        cudaStream_t& comp_stream = (i % 2 == 0) ? stream0 : stream1;
        cudaStream_t& copy_stream = (i % 2 == 0) ? stream1 : stream0;
        float* d_in = (i % 2 == 0) ? d_buf0 : d_buf1;
        float* d_out = (i % 2 == 0) ? d_out0 : d_out1;

        // Compute stream: run the kernel (using the data transferred in the previous batch)
        my_kernel<<<grid, block, 0, comp_stream>>>(d_out, d_in, batch_size);

        // Transfer stream: transfer the next batch (in parallel with compute)
        if (i + 1 < num_batches) {
            float* d_next_in = (i % 2 == 0) ? d_buf1 : d_buf0;
            float* h_next_in = h_input + (i+1) * batch_size;
            cudaMemcpyAsync(d_next_in, h_next_in,
                            batch_size * sizeof(float),
                            cudaMemcpyHostToDevice, copy_stream);
        }
    }

    cudaDeviceSynchronize();
    cudaStreamDestroy(stream0);
    cudaStreamDestroy(stream1);
}

// Example 2: multiple independent kernels executing concurrently
void multi_kernel_concurrent(float* data_a, float* data_b,
                              float* data_c, int N) {
    cudaStream_t s1, s2, s3;
    cudaStreamCreate(&s1);
    cudaStreamCreate(&s2);
    cudaStreamCreate(&s3);

    // Three independent kernels run concurrently
    kernel_a<<<grid, block, 0, s1>>>(data_a, N);
    kernel_b<<<grid, block, 0, s2>>>(data_b, N);
    kernel_c<<<grid, block, 0, s3>>>(data_c, N);

    // Synchronize only once at the end
    cudaDeviceSynchronize();

    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaStreamDestroy(s3);
}

// Example 3: inter-stream dependency with events (instead of global sync)
void stream_dependency_example() {
    cudaStream_t s_produce, s_consume;
    cudaEvent_t data_ready;
    cudaStreamCreate(&s_produce);
    cudaStreamCreate(&s_consume);
    cudaEventCreate(&data_ready);

    produce_kernel<<<g, b, 0, s_produce>>>(d_data, N);
    cudaEventRecord(data_ready, s_produce);  // record the event

    // The consumer stream waits for the data (without blocking the CPU)
    cudaStreamWaitEvent(s_consume, data_ready, 0);
    consume_kernel<<<g, b, 0, s_consume>>>(d_data, N);

    cudaStreamSynchronize(s_consume);
}
```

## Caveats

- Pinned memory (`cudaMallocHost`) is required for `cudaMemcpyAsync` to truly overlap with kernels
- Whether operations on different streams actually run concurrently depends on GPU resources and hardware support
- Multiple streams increase resource contention; too many streams can degrade performance
- Stream creation and destruction have overhead; reuse stream objects
- The legacy default stream (stream 0) has special synchronization semantics; be careful when interacting with other streams
- Non-blocking streams can be created with `cudaStreamCreateWithFlags(cudaStreamNonBlocking)`
- Stream priorities can control the scheduling priority of different streams

## Runtime Pitfalls

- **Pageable host memory defeats overlap** — cudaMemcpyAsync from cudaMalloc'ed host memory is staged through a pinned buffer and effectively synchronizes, so the CPU still blocks and no copy/compute overlap appears. Fix/check: use cudaMallocHost/cudaHostAlloc and confirm concurrency in a timeline capture.
- **Consumer launched without event ordering** — a kernel on another stream starts before the producer stream finished writing, so it reads partial data and results depend on timing. Fix/check: record an event on the producer stream and call cudaStreamWaitEvent on the consumer stream before its launch.
- **Wait on an unrecorded event** — cudaStreamWaitEvent on an event that was never recorded completes immediately, so the dependent kernel runs early; the symptom is stale data with no error. Fix/check: record the event after the producer launch and check both return codes.
- **Host buffer freed while the copy is in flight** — returning from the function or freeing the buffer before synchronization lets the DMA engine read freed memory, corrupting output or faulting at the next sync. Fix/check: cudaStreamSynchronize or wait on an event before freeing/reusing host and device buffers.
- **Stream handle used on another device** — passing a cudaStream_t created on device A to a launch on device B fails with cudaErrorInvalidResourceHandle (400). Fix/check: create streams after cudaSetDevice and keep stream/device pairing explicit.
- **Legacy default stream serializes everything** — mixing stream 0 with blocking streams inserts implicit synchronization, so kernels intended to run concurrently execute one after another (silent perf regression). Fix/check: use cudaStreamNonBlocking or the per-thread default stream and verify overlap.

## References

- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution"
- CUDA C++ Programming Guide §6.2.8.5 "Streams"
- CUDA C++ Programming Guide §6.2.8.8 "Events"
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
- CUDA Runtime API: `cudaStreamCreate`, `cudaMemcpyAsync`, `cudaEventRecord`
