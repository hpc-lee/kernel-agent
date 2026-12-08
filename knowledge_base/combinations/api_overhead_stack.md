# api_overhead_stack

## Overview
- Members (in application order): stream_ordered_allocation -> cuda_graphs
- Target architecture: all
- Applicable SM: all
- Bottleneck type: API overhead (launcher-side: launch latency and allocation churn dominate)

## Principle
`stream_ordered_allocation` is the enabling precondition for capture: `cudaMallocAsync` / `cudaFreeAsync` are stream-ordered and capturable, whereas legacy `cudaMalloc` is not (`cuda_graphs.md` Caveats), so every per-iteration temporary on the critical path must come from the stream-ordered pool before capture begins. `cuda_graphs` then captures the kernel sequence once with `cudaStreamBeginCapture` / `cudaStreamEndCapture`, instantiates it, and replays it with `cudaGraphLaunch`, amortizing the per-node CPU launch cost across many iterations. The handoff order is: allocate stream-ordered (capture-legal buffers), then capture and replay; allocations issued inside capture are recorded as graph nodes and satisfied from the pool at replay time. If the sequence still has many short kernel nodes, kernel fusion is a kernel-side prerequisite covered by `fused_operations`; it is not a launcher-side technique and therefore is not a member of this host-side recipe.

The host-side work in this recipe is built from CUDA Runtime API graph and stream-ordered allocation calls; the compute stage stays a steady-state kernel launch.

## Applicable Scenarios
- the timed region contains many small kernel launches
- GPU idle gaps sit between kernels and whole-call time far exceeds kernel-body time
- per-call allocations or stream operations are in the hot path
- single-kernel benchmark tasks are excluded

## Code Example

```cuda
// API-overhead-dominated loop: fuse, then capture, with stream-ordered temporaries.
// (Fusion step is a code change, not a runtime call: the three small kernels
// mul_scale/add_bias/apply_relu become one fused kernel - see kernel_fusion.md.)
void run_fused_pipeline(float* d_out, const float* d_in, int N, int iters) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // stream_ordered_allocation: temporary is capturable (legacy cudaMalloc is not)
    float* d_tmp;
    cudaMallocAsync(&d_tmp, N * sizeof(float), stream);

    // Capture the whole per-iteration sequence once
    cudaGraph_t graph;   // must exist before EndCapture
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    fused_scale_bias_relu<<<(N + 255) / 256, 256, 0, stream>>>(d_tmp, d_in, N);
    fused_norm_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_out, d_tmp, N);
    cudaStreamEndCapture(stream, &graph);

    // Instantiate once; replay with a single cheap API call per iteration
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
    for (int i = 0; i < iters; i++) {
        cudaGraphLaunch(graphExec, stream);   // no per-node CPU launch overhead
    }
    cudaStreamSynchronize(stream);

    cudaFreeAsync(d_tmp, stream);   // pool reuse; no synchronous free
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}
```

## References
- CUDA Runtime API: `cudaGraphCreate`, `cudaGraphInstantiate`, `cudaGraphLaunch`, `cudaMallocAsync`
- CUTLASS device launch path: `include/cutlass/gemm/device/gemm.h` (`Gemm::run`)
- Member strategy docs: strategies/stream_ordered_allocation.md, strategies/cuda_graphs.md
