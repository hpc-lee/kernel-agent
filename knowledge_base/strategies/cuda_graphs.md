# cuda_graphs

## Overview
- Target architecture: all (introduced in CUDA 10.0; mature in CUDA 11+)
- Bottleneck type: API launch overhead (many small kernels)
- Expected gain: medium-high (2x-10x for small-kernel-intensive workloads)

## Principle

CUDA Graphs provides a new work submission model: define a sequence of operations (kernel launches,
memcpys, memsets, etc.) and their dependencies as a graph, then execute the graph repeatedly.

In the traditional CUDA stream model, every operation is submitted to the GPU through the driver API,
with fixed CPU overhead and driver processing time. For workloads with many small operations, this
overhead dominates.

Advantages of CUDA Graphs:
- **Define once, execute many times**: the graph is built only once; subsequent executions have minimal
  overhead
- **Holistic optimization**: the driver sees the entire workflow and can do global scheduling optimizations
- **Low-latency submission**: a graph launch is a single API call, far cheaper than the sum of many launches

Ways to create a graph:
1. **Stream Capture**: capture the operations on an existing stream and generate the graph automatically
   (the most common approach)
2. **Explicit API construction**: create nodes and edges manually (finer control)
3. **Graph node updates**: update node parameters during execution (e.g., modify kernel parameters)

## Applicable Scenarios

- The same kernel sequence executed repeatedly in large numbers (training iterations, inference batches)
- Each kernel is small, and launch overhead is a large fraction of the cost
- Complex dependencies between operations that are painful to manage with streams/events
- High CPU-GPU interaction latency (e.g., remote calls, virtualized environments)
- Workflows that need low latency and high throughput

## Implementation Notes

1. **Stream Capture approach (recommended)**:
   - Start capture with `cudaStreamBeginCapture()`
   - Execute kernel launches, memcpys, etc. normally on the stream
   - End capture with `cudaStreamEndCapture()` to obtain a `cudaGraph_t`
   - Create the executable graph with `cudaGraphInstantiate()` → `cudaGraphExec_t`
   - Execute repeatedly with `cudaGraphLaunch(graphExec, stream)`
2. **Update graph nodes**:
   - Update kernel parameters with APIs such as `cudaGraphExecKernelNodeSetParams()`
   - Avoid rebuilding the graph every time
3. **Multi-stream capture**:
   - Capture across multiple streams is supported; inter-stream dependencies are preserved automatically
4. **Note incompatible operations**:
   - Synchronous operations (e.g., `cudaDeviceSynchronize`) cannot be captured
   - Some asynchronous operations may not be supported

## Code Example

```cuda
// Build a CUDA Graph
cudaGraph_t build_graph(float* d_out, const float* d_in, int N) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Start capture
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // A normal kernel sequence (these operations will be recorded in the graph)
    int grid = (N + 255) / 256;
    kernel_a<<<grid, 256, 0, stream>>>(d_out, d_in, N);
    kernel_b<<<grid, 256, 0, stream>>>(d_out, N);
    kernel_c<<<grid, 256, 0, stream>>>(d_out, N);

    // End capture and get the graph
    cudaGraph_t graph;
    cudaStreamEndCapture(stream, &graph);

    cudaStreamDestroy(stream);
    return graph;
}

// Instantiate and execute repeatedly
void run_graph_repeatedly(cudaGraph_t graph, int iterations) {
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    for (int i = 0; i < iterations; i++) {
        // Execute the graph (overhead far smaller than many kernel launches)
        cudaGraphLaunch(graphExec, stream);
    }

    cudaStreamSynchronize(stream);
    cudaGraphExecDestroy(graphExec);
    cudaStreamDestroy(stream);
}

// Dynamically update kernel parameters in a graph
void update_and_launch(cudaGraphExec_t exec, cudaGraphNode_t kernel_node,
                       float* new_ptr, int new_N, cudaStream_t stream) {
    // Get the current parameters
    cudaKernelNodeParams params;
    cudaGraphExecKernelNodeGetParams(exec, kernel_node, &params);

    // Modify the parameters
    void* new_args[] = {&new_ptr, &new_N};
    params.kernelParams = new_args;

    // Set the new parameters and re-execute
    cudaGraphExecKernelNodeSetParams(exec, kernel_node, &params);
    cudaGraphLaunch(exec, stream);
}
```

## Caveats

- Building a graph has overhead; it only pays off for repeated execution (at least 2-3 executions)
- Not every CUDA operation can be captured (synchronous APIs, stream-ordered memory allocation, etc.
  need attention)
- Stream-ordered memory allocation (cudaMallocAsync) is compatible with graphs, but traditional
  cudaMalloc is not
- After instantiation the graph structure cannot be changed; only some node parameters can be updated
- Debugging is harder than with the ordinary stream model
- Programmatic Dependent Launch (sm_90+) can be combined with CUDA Graphs
- Edge data (CUDA 12.3+) allows finer control of node-to-node dependencies

## References

- CUDA C++ Programming Guide §6.2.8.7 "CUDA Graphs"
- CUDA C++ Programming Guide §6.2.8.7.3 "Creating a Graph Using Stream Capture"
- CUDA Runtime API: `cudaGraphCreate`, `cudaGraphLaunch`, `cudaStreamBeginCapture`
- CUDA C++ Programming Guide §6.2.8.6.3 "Use in CUDA Graphs" (combining PDL with Graphs)
