# pcie_transfer_pipeline

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): transfer_optimization -> pipeline_parallelism -> asynchronous_execution
- Target architecture: all
- Bottleneck type: transfer bandwidth (host-device staging copies serialize with compute)

## Principle
`transfer_optimization` establishes the preconditions and the primitives: pinned host memory via `cudaMallocHost` (mandatory — `cudaMemcpyAsync` over pageable memory degrades to a synchronous copy), `cudaMemcpyAsync` instead of `cudaMemcpy`, and merging small transfers into chunks of ~1MB or more so each transfer approaches peak PCIe bandwidth instead of paying per-transfer launch overhead. `pipeline_parallelism` provides the scheduling skeleton: the data is split into chunks, each chunk gets its own stream with per-stream staging buffers, and each stream's work is H2D copy, kernel compute, D2H copy — so the H2D of chunk i+1 overlaps the compute of chunk i and the D2H of chunk i overlaps the compute of chunk i+1. `asynchronous_execution` supplies the stream/event discipline that keeps the pipeline alive: every operation is enqueued asynchronously with a stream argument, cross-stream dependencies are expressed with `cudaEventRecord` / `cudaStreamWaitEvent` instead of `cudaDeviceSynchronize` mid-loop, and a single synchronize at the end drains the pipeline. Within a stream the H2D-to-kernel-to-D2H ordering is implicit; across streams the events order buffer reuse, so a staging buffer is never overwritten while its previous chunk is still being copied out.

CUTLASS has no transfer component; the compute stage uses `include/cutlass/gemm/device/gemm.h`, while the host/device pipeline uses CUDA Runtime API (`cudaMemcpyAsync`, `cudaHostAlloc`, stream events).

## Applicable Scenarios
- the timed region includes H2D/D2H copies or memsets
- PCIe/NVLink transfer time is comparable to compute time
- copies and compute can be split into chunks on separate streams
- pinned host memory is available

## Code Example
```cuda
// PCIe-bound batch loop: pinned memory + chunked streams + async everywhere.
#define N_STREAMS 4

void pipeline_batches(const float* h_in, float* h_out, int n_batches, int batch_size) {
    size_t bytes = (size_t)batch_size * sizeof(float);

    float* h_stage_in[N_STREAMS];   // pinned staging per stream (transfer_optimization)
    float* h_stage_out[N_STREAMS];
    float* d_in[N_STREAMS];
    float* d_out[N_STREAMS];
    cudaStream_t streams[N_STREAMS];

    for (int i = 0; i < N_STREAMS; i++) {
        cudaMallocHost(&h_stage_in[i], bytes);   // page-locked: enables true async DMA
        cudaMallocHost(&h_stage_out[i], bytes);
        cudaMalloc(&d_in[i], bytes);
        cudaMalloc(&d_out[i], bytes);
        cudaStreamCreate(&streams[i]);
    }

    // pipeline_parallelism: staggered enqueue so transfers overlap compute
    for (int b = 0; b < n_batches; b++) {
        int s = b % N_STREAMS;
        memcpy(h_stage_in[s], h_in + b * batch_size, bytes);   // host fill (off critical path)

        // --- stream s: H2D -> compute -> D2H, in order (asynchronous_execution) ---
        cudaMemcpyAsync(d_in[s], h_stage_in[s], bytes,
                        cudaMemcpyHostToDevice, streams[s]);        // async, DMA direct
        process_batch<<<(batch_size + 255) / 256, 256, 0, streams[s]>>>(
            d_out[s], d_in[s], batch_size);                         // compute on same stream
        cudaMemcpyAsync(h_stage_out[s], d_out[s], bytes,
                        cudaMemcpyDeviceToHost, streams[s]);        // D2H overlaps next H2D
        // (with per-buffer double buffering, add cudaEventRecord + cudaStreamWaitEvent
        //  so D2H of the previous use completes before this H2D overwrites d_in[s])
    }

    for (int i = 0; i < N_STREAMS; i++) cudaStreamSynchronize(streams[i]);  // one drain
    // copy results out of h_stage_out and clean up (cudaFreeHost / cudaFree / cudaStreamDestroy)
}
```

## References
- CUDA Runtime API: `cudaMemcpyAsync`, `cudaHostAlloc`, `cudaStreamCreate`, `cudaEventRecord`
- CUTLASS device launch path used by the compute stage: `include/cutlass/gemm/device/gemm.h`
- Member strategy docs: strategies/transfer_optimization.md, strategies/pipeline_parallelism.md, strategies/asynchronous_execution.md
