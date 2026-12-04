# stream_ordered_allocation

## Overview
<!-- TODO: risk profile stats pending from user -->
- Target architecture: all (introduced in CUDA 11.2+)
- Bottleneck type: API overhead (frequent memory allocation/deallocation)

## Principle

Traditional `cudaMalloc` / `cudaFree` are synchronous operations — the CPU waits for the
allocation to complete, and both operations carry significant driver overhead. In workloads
that frequently allocate and free small memory blocks (graph neural networks, dynamic data
structures), this overhead becomes the bottleneck.

The Stream Ordered Memory Allocator uses a memory pool mechanism so that allocation and
deallocation execute asynchronously on the stream:

- `cudaMallocAsync(ptr, size, stream)`: returns the pointer immediately; the memory actually
  becomes available on the stream in order. Backed by the memory pool, drawing memory from
  the pool is nearly zero-cost.
- `cudaFreeAsync(ptr, stream)`: returns the memory to the pool and returns immediately; the
  actual free executes in stream order.

Core advantages:
- **Asynchronous execution**: does not block the CPU or force a GPU sync
- **Memory pool reuse**: reduces actual system-level alloc/free calls
- **Stream-order semantics**: guarantees correct ordering of operations within the same stream
- **CUDA Graphs support**: can be captured into graphs

## Applicable Scenarios

- Frequent allocation and deallocation of small memory blocks (e.g., temporary buffers
  allocated every iteration)
- Current code spends significant time in `cudaMalloc` / `cudaFree`
- Using CUDA Graphs but needing dynamic memory (traditional allocation cannot be captured)
- Dynamic data structures (trees, graphs) that need on-device dynamic allocation
- Workspace sizes vary and must be reallocated each time

## Implementation Notes

1. **Basic usage**:
   - Replace `cudaMalloc(&ptr, size)` with `cudaMallocAsync(&ptr, size, stream)`
   - Replace `cudaFree(ptr)` with `cudaFreeAsync(ptr, stream)`
   - Allocate and free on the same stream
2. **Cross-stream usage**:
   - If the memory is allocated on stream A but used on stream B, record an event on A and
     make B wait on that event first
3. **Memory pool management**:
   - By default, each device has one memory pool
   - Custom pools can be created with `cudaMemPoolCreate()`
   - Set pool attributes with `cudaMemPoolSetAttribute()`
   - Control the pool size to avoid excessive memory footprint
4. **Working with Graphs**:
   - `cudaMallocAsync` / `cudaFreeAsync` can be captured by stream capture
   - During graph execution, memory is allocated from and returned to the pool
5. **Notes**:
   - The pointer is immediately usable (to build subsequent operations), but the actual
     memory becomes ready in stream order
   - Do not use the memory before the stream it was allocated on

## Code Example

```cuda
// Example 1: basic usage (allocate, use, and free within one stream)
void basic_async_alloc(int N, cudaStream_t stream) {
    float* d_temp;
    // Asynchronous allocation (returns immediately)
    cudaMallocAsync(&d_temp, N * sizeof(float), stream);

    // Use on the same stream (ordering is guaranteed)
    my_kernel<<<grid, block, 0, stream>>>(d_temp, N);

    // Asynchronous free (returns immediately; the free executes in stream order)
    cudaFreeAsync(d_temp, stream);
}

// Example 2: cross-stream usage + event synchronization
void cross_stream_alloc(cudaStream_t s_alloc, cudaStream_t s_use, int N) {
    float* d_data;
    cudaMallocAsync(&d_data, N * sizeof(float), s_alloc);

    // Record the allocation-complete event
    cudaEvent_t alloc_done;
    cudaEventCreate(&alloc_done);
    cudaEventRecord(alloc_done, s_alloc);

    // Make the using stream wait for the allocation
    cudaStreamWaitEvent(s_use, alloc_done, 0);

    // Use on the other stream
    compute_kernel<<<grid, block, 0, s_use>>>(d_data, N);

    // Return the memory to the allocating stream's pool
    cudaEvent_t use_done;
    cudaEventCreate(&use_done);
    cudaEventRecord(use_done, s_use);
    cudaStreamWaitEvent(s_alloc, use_done, 0);
    cudaFreeAsync(d_data, s_alloc);
}

// Example 3: custom memory pool
void custom_pool_example() {
    cudaMemPool_t pool;
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = 0;

    cudaMemPoolCreate(&pool, &props);

    // Set the pool's maximum size
    size_t max_size = 1ULL * 1024 * 1024 * 1024;  // 1GB
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &max_size);

    // Allocate from the custom pool
    float* d_data;
    cudaMallocFromPoolAsync(&d_data, 1024 * sizeof(float), pool, stream);

    // ... use ...

    cudaFreeAsync(d_data, stream);
    cudaMemPoolDestroy(pool);
}
```

## Caveats

- Pointers returned by `cudaMallocAsync` cannot be used immediately on a different stream or
  on the CPU; synchronization is required
- The memory pool retains allocated memory instead of returning it to the system, which can
  increase the memory footprint
- Set a sensible pool size threshold to avoid leak-like growth
- Traditional `cudaFree()` can also free memory allocated by `cudaMallocAsync`, but it
  performs no synchronization — the driver assumes all accesses are already complete, so the
  user must synchronize first; prefer `cudaFreeAsync` in stream-ordered code
- `cudaMallocAsync` determines the memory's device based on the stream (not the current context)
- Requires CUDA 11.2+; older versions need other approaches (pre-allocated pools, etc.)
- Fully compatible with CUDA Graphs: can be captured and replayed

## Runtime Pitfalls

- **Cross-stream use without an event** — using a `cudaMallocAsync` pointer on a second stream with no `cudaEventRecord`/`cudaStreamWaitEvent` lets that stream run before the allocation is stream-ordered, giving garbage reads or cudaErrorIllegalAddress (700). Fix/check: record on the allocating stream, wait on the consumer stream, and mirror the ordering before the free.
- **Free while another stream still reads** — `cudaFreeAsync` only orders against its own stream, so freeing on the allocation stream while a consumer still uses the buffer recycles memory underneath it and the next access faults with cudaErrorIllegalAddress (700). Fix/check: order the free after the last consumer via an event, or free on the consumer stream.
- **Mixing cudaFree with pool memory** — plain `cudaFree` on a `cudaMallocAsync` pointer performs no synchronization, so the driver can return the block to the pool while a kernel still writes it. Fix/check: always use `cudaFreeAsync`, or synchronize the device first, and never mix the two APIs on one pointer.
- **Pool exhaustion surfaces late** — when the pool cannot grow (release threshold or memory pressure), `cudaMallocAsync` fails with cudaErrorMemoryAllocation (2), often observed only at the next synchronizing call rather than at the allocation site. Fix/check: check each async allocation's return and tune `cudaMemPoolAttrReleaseThreshold` to the workload peak.
- **Pointer allocated for the wrong device** — `cudaMallocAsync` selects the device from the stream, not the current device, so a pointer allocated on another GPU's stream used by a kernel on device 0 yields cudaErrorInvalidDevicePointer (17) or illegal accesses. Fix/check: verify stream/device affinity and enable peer access only where the pointer is genuinely used.

## References

- CUDA C++ Programming Guide §15 "Stream Ordered Memory Allocator"
- CUDA C++ Programming Guide §15.3 "API Fundamentals (cudaMallocAsync and cudaFreeAsync)"
- CUDA C++ Programming Guide §15.4 "Memory Pools and the cudaMemPool_t"
- CUDA Runtime API: `cudaMallocAsync`, `cudaFreeAsync`, `cudaMemPoolCreate`
