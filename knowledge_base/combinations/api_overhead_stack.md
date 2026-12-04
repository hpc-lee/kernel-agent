# api_overhead_stack

## Overview
<!-- TODO: risk profile stats pending from user -->
- Members (in application order): kernel_fusion -> cuda_graphs -> stream_ordered_allocation
- Target architecture: all
- Bottleneck type: API overhead (launcher-side: launch latency and allocation churn dominate)

## Principle
`kernel_fusion` runs first: short dependent kernels are merged so the sequence has fewer launches and fewer intermediate buffers, which also makes the later graph smaller — kernel_fusion.md Caveats explicitly notes fusion complements CUDA Graphs by reducing node count. `stream_ordered_allocation` is the enabling precondition for capture: `cudaMallocAsync` / `cudaFreeAsync` are stream-ordered and capturable, whereas legacy `cudaMalloc` is not (cuda_graphs.md Caveats), so every per-iteration temporary on the critical path must come from the stream-ordered pool before capture begins. `cuda_graphs` then captures the fused sequence once with `cudaStreamBeginCapture` / `cudaStreamEndCapture`, instantiates it, and replays it with `cudaGraphLaunch`, amortizing the per-node CPU launch cost across many iterations. The handoff order matters: fuse first (fewer nodes, cheaper instantiate and traversal), then allocate stream-ordered (capture-legal buffers), then capture and replay; allocations issued inside capture are recorded as graph nodes and satisfied from the pool at replay time.

CUTLASS's device launch entry is `include/cutlass/gemm/device/gemm.h` (`Gemm::run`); the host-side reduction in this recipe uses CUDA Runtime API graph and stream-ordered allocation calls rather than a CUTLASS component.

## Applicable Scenarios
- the timed region contains many small kernel launches
- GPU idle gaps sit between kernels and whole-call time far exceeds kernel-body time
- per-call allocations or stream operations are in the hot path
- single-kernel benchmark tasks are excluded

## Code Example
```cuda
// [kernel_fusion] the three elementwise kernels become one launch.
__global__ void fused_scale_bias_relu(float* out, const float* in, int n,
                                      float scale, float bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(in[i] * scale + bias, 0.f);
}

void run_fused_pipeline(float* d_out, const float* d_in, int N, int iters) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // [stream_ordered_allocation] the temporary is capturable; cudaMalloc is not.
    float* d_tmp = nullptr;
    cudaMallocAsync(&d_tmp, N * sizeof(float), stream);

    // [cuda_graphs] capture once, replay with one API call per iteration.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    fused_scale_bias_relu<<<(N + 255) / 256, 256, 0, stream>>>(d_tmp, d_in, N, 2.f, 0.5f);
    fused_scale_bias_relu<<<(N + 255) / 256, 256, 0, stream>>>(d_out, d_tmp, N, 1.f, 0.f);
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
- Member strategy docs: strategies/kernel_fusion.md, strategies/cuda_graphs.md, strategies/stream_ordered_allocation.md
