# persistent_kernel_pattern

## Overview
- Target architecture: all
- Bottleneck type: parallelism / API launch overhead
- Expected gain: medium-high (up to several times for workloads with frequent small-kernel launches)

## Principle

A persistent kernel is a kernel that stays resident on the GPU and continuously claims work items
from a work queue in shared memory or global memory. Unlike the traditional "launch one kernel
per task" model, a persistent kernel is launched only once; threads poll the task queue in a loop,
process tasks when available, and spin-wait otherwise.

The benefits are:
- Complete elimination of kernel launch overhead (each launch costs roughly 1-5 µs, which is a
  dominant fraction of the runtime for small kernels)
- The GPU stays busy continuously, avoiding idle gaps between kernels
- High utilization is maintained even when the task granularity is extremely fine

Persistent kernels are typically designed with a grid size equal to the device's maximum number
of concurrently resident thread blocks, ensuring that every SM hosts at least one block and
maximizing GPU utilization.

## Applicable Scenarios

- Many small kernels launched frequently (each kernel executes in < 100 µs)
- Dynamically generated tasks whose count and content cannot be known in advance
  (e.g., wavefront patterns in graphics rendering)
- Task scheduling with very low latency requirements (real-time processing, streaming)
- Shared state between tasks where repeated launches would increase state-management overhead

## Implementation Notes

1. Design the work queue data structure (typically in global memory, implemented with atomic counters)
2. Launch the persistent kernel with a grid size equal to or slightly larger than
   (number of SMs) x (resident blocks per SM)
3. Each block / thread obtains the next task index via `atomicAdd` in a loop
4. After processing a task, continue polling for the next one
5. Design the exit mechanism: notify the kernel to exit via a global flag or a special sentinel task
6. Use `__threadfence()` / `volatile` to ensure visibility of the work queue

## Code Example

```cuda
// Global work queue (simplified: task pool based on an atomic counter)
struct WorkQueue {
    int total_tasks;
    int next_task;  // atomic counter
    int done_count;
    // ... task parameter arrays, etc.
};

__global__ void persistent_worker_kernel(WorkQueue* queue, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    while (true) {
        // Claim the next task
        int task_id = atomicAdd(&queue->next_task, 1);
        if (task_id >= queue->total_tasks) {
            // Check whether everything is done (via the exit signal)
            if (task_id >= queue->total_tasks + 1000) break; // backoff mechanism
            __threadfence();
            continue;
        }

        // Process the task
        process_task(task_id, output);

        // Mark it as done
        atomicAdd(&queue->done_count, 1);
    }
}

// Host side: launch the persistent kernel, then dispatch tasks
void launch_persistent(int sm_count, int blocks_per_sm) {
    WorkQueue* d_queue;
    cudaMalloc(&d_queue, sizeof(WorkQueue));
    // Initialize the queue...

    int grid_size = sm_count * blocks_per_sm;
    persistent_worker_kernel<<<grid_size, 256>>>(d_queue, d_output);
    // The kernel keeps running; the host keeps updating tasks in the queue
}
```

## Caveats

- A persistent kernel occupies the GPU continuously; other kernels cannot run concurrently
  (unless MPS / MIG is used)
- The work queue synchronization mechanism must be designed carefully to avoid deadlocks or
  excessive bandwidth consumption from busy-waiting
- Spin-waiting consumes power and is unsuitable for power-sensitive workloads
- The exit mechanism must be reliable: ensure all threads correctly detect the termination signal
- Not suitable for tasks requiring large amounts of dynamic shared memory or registers
  (a fixed block configuration is hard to fit to all tasks)
- Harder to debug than ordinary kernels

## References

- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution" (asynchronous concurrency model)
- CUDA C++ Best Practices Guide §10.1 "Data Transfer Between Host and Device" (minimizing data
  transfers; a persistent kernel is an extreme case)
- NVIDIA Developer Blog: "Using CUDA Warp-Level Primitives" (warp-level primitives in persistent kernels)
