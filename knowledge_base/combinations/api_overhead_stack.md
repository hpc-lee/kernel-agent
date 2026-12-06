# api_overhead_stack

## Overview
- Members (in application order): stream_ordered_allocation -> cuda_graphs
- Target architecture: all
- Bottleneck type: API overhead (launcher-side: launch latency and allocation churn dominate)

## Principle
`stream_ordered_allocation` is the enabling precondition for capture: `cudaMallocAsync` / `cudaFreeAsync` are stream-ordered and capturable, whereas legacy `cudaMalloc` is not (`cuda_graphs.md` Caveats), so every per-iteration temporary on the critical path must come from the stream-ordered pool before capture begins. `cuda_graphs` then captures the kernel sequence once with `cudaStreamBeginCapture` / `cudaStreamEndCapture`, instantiates it, and replays it with `cudaGraphLaunch`, amortizing the per-node CPU launch cost across many iterations. The handoff order is: allocate stream-ordered (capture-legal buffers), then capture and replay; allocations issued inside capture are recorded as graph nodes and satisfied from the pool at replay time. If the sequence still has many short kernel nodes, kernel fusion is a kernel-side prerequisite covered by `fused_operations`; it is not a launcher-side technique and therefore is not a member of this host-side recipe.

CUTLASS's device launch entry is `include/cutlass/gemm/device/gemm.h` (`Gemm::run`); the host-side reduction in this recipe uses CUDA Runtime API graph and stream-ordered allocation calls rather than a CUTLASS component.

## Applicable Scenarios
- the timed region contains many small kernel launches
- GPU idle gaps sit between kernels and whole-call time far exceeds kernel-body time
- per-call allocations or stream operations are in the hot path
- single-kernel benchmark tasks are excluded

## Code Example
```cuda
// The sequence is captured as-is; fusion, if needed, happens in the kernel.
__global__ void elementwise_kernel(float* out, const float* in, int n,
                                   float scale, float bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(in[i] * scale + bias, 0.f);
}

void run_captured_pipeline(float* d_out, const float* d_in, int N, int iters) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // [stream_ordered_allocation] the temporary is capturable; cudaMalloc is not.
    float* d_tmp = nullptr;
    cudaMallocAsync(&d_tmp, N * sizeof(float), stream);

    // [cuda_graphs] capture once, replay with one API call per iteration.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    elementwise_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_tmp, d_in, N, 2.f, 0.5f);
    elementwise_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_out, d_tmp, N, 1.f, 0.f);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);

    for (int i = 0; i < iters; ++i) cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);

    cudaFreeAsync(d_tmp, stream);
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}
```

## References
- CUDA Runtime API: `cudaGraphCreate`, `cudaGraphInstantiate`, `cudaGraphLaunch`, `cudaMallocAsync`
- CUTLASS device launch path: `include/cutlass/gemm/device/gemm.h` (`Gemm::run`)
- Member strategy docs: strategies/stream_ordered_allocation.md, strategies/cuda_graphs.md
