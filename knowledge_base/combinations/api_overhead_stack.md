# api_overhead_stack

## Composition
- Members (in application order): kernel_fusion -> cuda_graphs -> stream_ordered_allocation
- Target architectures: all
- Confidence: high

## How They Fit Together

`kernel_fusion` runs first: short dependent kernels are merged so the sequence has fewer launches and fewer intermediate buffers, which also makes the later graph smaller — kernel_fusion.md Caveats explicitly notes fusion complements CUDA Graphs by reducing node count. `stream_ordered_allocation` is the enabling precondition for capture: `cudaMallocAsync` / `cudaFreeAsync` are stream-ordered and capturable, whereas legacy `cudaMalloc` is not (cuda_graphs.md Caveats), so every per-iteration temporary on the critical path must come from the stream-ordered pool before capture begins. `cuda_graphs` then captures the fused sequence once with `cudaStreamBeginCapture` / `cudaStreamEndCapture`, instantiates it, and replays it with `cudaGraphLaunch`, amortizing the per-node CPU launch cost across many iterations. The handoff order matters: fuse first (fewer nodes, cheaper instantiate and traversal), then allocate stream-ordered (capture-legal buffers), then capture and replay; allocations issued inside capture are recorded as graph nodes and satisfied from the pool at replay time.

## Skeleton Code

```cuda
// API-overhead-dominated loop: fuse, then capture, with stream-ordered temporaries.
// (Fusion step is a code change, not a runtime call: the three small kernels
//  mul_scale/add_bias/apply_relu become one fused kernel - see kernel_fusion.md.)

void run_fused_pipeline(float* d_out, const float* d_in, int N, int iters) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // stream_ordered_allocation: temporary is capturable (legacy cudaMalloc is not)
    float* d_tmp;
    cudaMallocAsync(&d_tmp, N * sizeof(float), stream);

    // Capture the whole per-iteration sequence once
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

    cudaFreeAsync(d_tmp, stream);             // pool reuse; no synchronous free
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}
```

## Source
- Combination defined in optimization_database.json (api_overhead_dominant, "api_overhead_stack"), source: strategies/kernel_fusion.md Caveats + strategies/cuda_graphs.md
- Member strategy documents: strategies/kernel_fusion.md, strategies/cuda_graphs.md, strategies/stream_ordered_allocation.md
