# cuda_graphs

## Overview
- Target architecture: all (introduced in CUDA 10.0; mature in CUDA 11+)
- Applicable SM: all
- Bottleneck type: API launch overhead (many small kernels)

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
    // Get the current parameters from the SOURCE graph node — the exec
    // graph only supports Set (cudaGraphExecKernelNodeSetParams), not Get
    cudaKernelNodeParams params;
    cudaGraphKernelNodeGetParams(kernel_node, &params);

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

## Runtime Pitfalls

- **Uncapturable call inside the capture region** — a synchronous API such as `cudaDeviceSynchronize`, a blocking `cudaMemcpy`, or `cudaMalloc` invalidates the stream capture, so `cudaStreamEndCapture` reports an error and leaves the graph null; the follow-up `cudaGraphInstantiate` then returns `cudaErrorInvalidValue` (1). Fix/check: allocate buffers and synchronize before `cudaStreamBeginCapture`, and check the return of every capture call.
- **Kernel arguments dangling after capture** — the graph stores the argument values seen at capture time, so a parameter pointing to a host local or a buffer freed before replay dereferences a bad address at launch and raises `cudaErrorIllegalAddress` (700). Fix/check: capture only device pointers whose lifetime spans every `cudaGraphLaunch`, and push per-iteration values through `cudaGraphExecKernelNodeSetParams`.
- **Node update that changes structure** — `cudaGraphExecKernelNodeSetParams` only updates parameters of an existing node; swapping in a different kernel function, changing the node count, or adding edges after instantiation returns `cudaErrorInvalidValue` (1). Fix/check: treat the instantiated topology as fixed and rebuild plus re-instantiate the graph when the operation sequence changes.
- **Forked capture streams never rejoined** — when capture forks work onto side streams, the fork must be joined back to the origin stream with an event before `cudaStreamEndCapture`, otherwise the side-stream work is missing from the graph or the capture is reported as invalid. Fix/check: record an event on each forked stream, make the origin stream wait on it, and only then end capture.
- **Only one node of a multi-node chain updated** — changing the producer node's output pointer but not the consumer node's input pointer leaves the graph reading the old buffer, so the replay runs cleanly and computes results from stale data. Fix/check: update every node that references a changed buffer in the same pass, or rebuild the graph when buffer bindings change.
- **Graph rebuilt on every call** — instantiating a new graph inside the hot loop costs more than the plain launches it replaces, so latency rises instead of falling with no CUDA error. Fix/check: build once per shape and cache the `cudaGraphExec_t`, rebuilding only when pointers or launch geometry change.

## References

- CUDA C++ Programming Guide §6.2.8.7 "CUDA Graphs"
- CUDA C++ Programming Guide §6.2.8.7.3 "Creating a Graph Using Stream Capture"
- CUDA Runtime API: `cudaGraphCreate`, `cudaGraphLaunch`, `cudaStreamBeginCapture`
- CUDA C++ Programming Guide §6.2.8.6.3 "Use in CUDA Graphs" (combining PDL with Graphs)
