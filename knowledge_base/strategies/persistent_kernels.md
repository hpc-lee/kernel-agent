# persistent_kernels

## Overview
- Target architecture: all
- Bottleneck type: API launch overhead (extremely fine-grained tasks)

## Principle

> Note: this strategy shares the same underlying mechanism as
> `insufficient_parallelism.persistent_kernels` (kernel stays resident on the GPU),
> but the **motivation is different**. The former targets parallelism and throughput;
> this strategy focuses on eliminating API launch overhead and reducing task scheduling latency.

A persistent kernel is a kernel that keeps running on the GPU without exiting. Unlike the
traditional "launch when a task arrives, exit when it is done" model, a persistent kernel stays
resident after launch and dynamically claims tasks from a work queue in shared or global memory.

For API-overhead-dominated workloads, the advantages of persistent kernels:
- **Zero launch overhead**: launched only once; task scheduling is then handled entirely in hardware
- **Extremely low latency**: tasks are processed immediately upon arrival, with no kernel launch wait
- **Sustained high utilization**: the GPU never goes idle from kernel switching

**Second motivation — parallelism, not just launch overhead.** The same persistent structure
also solves a parallelism problem: launching with a grid equal to the device's resident
capacity (SMs x blocks per SM) guarantees every SM hosts work for the whole kernel — useful
when the natural task decomposition would otherwise launch too few blocks to fill the machine.
Under this motivation, pair the persistent launch with work-queue claiming (`atomicAdd` on a
task index) so resident blocks drain all tasks regardless of the original task count.

## Applicable Scenarios

- Also applies to insufficient parallelism: when the grid is too small to fill the machine, the same resident-kernel loop claims work dynamically instead of launching more blocks.

- Very fine task granularity (each task < 10 µs), where regular kernel launch overhead is > 50%
  of runtime
- Latency-sensitive workloads such as streaming and real-time processing
- Tasks arrive continuously (e.g., server inference, event-stream processing)
- The task count varies dynamically and cannot be batched in one launch
- CUDA Graphs was tried but the task pattern is too dynamic for it

## Implementation Notes

1. **Design the work queue**:
   - Typically a lock-free queue implemented with atomic counters in global memory
   - Or a ring buffer with read/write pointers
2. **Launch the persistent kernel**:
   - Grid size = number of SMs x resident blocks per SM (ensure every SM hosts a block)
   - Block size chosen according to the task characteristics
3. **Main loop**:
   - Each thread/block loops: claim a task, execute it, claim the next
   - When no tasks are available, busy-wait or use `__nanosleep` to reduce power consumption
4. **Exit mechanism**:
   - Set a global exit flag (a volatile variable or a special sentinel task)
   - All threads exit the loop once the flag is detected
5. **Memory visibility**:
   - Use `__threadfence()` / `volatile` / atomics to make queue state visible
6. **Multi-priority queues** (optional):
   - High-priority tasks can be processed ahead of others

## Code Example

```cuda
struct TaskQueue {
    int head;       // atomic, index of the next task to claim
    int tail;       // atomic, next write position
    int capacity;
    Task* tasks;
    int shutdown;   // exit flag
};

__device__ bool try_dequeue(TaskQueue* queue, Task& task) {
    int old_head = atomicAdd(&queue->head, 0);  // read first
    int cur_tail = atomicAdd(&queue->tail, 0);

    if (old_head >= cur_tail) {
        return false;  // queue is empty
    }
    // Try to claim
    int new_head = old_head + 1;
    int prev = atomicCAS(&queue->head, old_head, new_head);
    if (prev == old_head) {
        task = queue->tasks[old_head % queue->capacity];
        return true;
    }
    return false;
}

__global__ void persistent_worker(TaskQueue* queue, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    while (true) {
        Task task;
        if (try_dequeue(queue, task)) {
            // Execute the task
            process_task(task, output, tid);
        } else {
            // Queue empty: check whether to exit
            if (queue->shutdown) break;
            // Busy-wait (low-latency need) or __nanosleep() (low-power need)
            __nanosleep(1000);  // sleep 1 us before retrying
        }
    }
}

// Host side
void run_persistent(int num_sms, int blocks_per_sm) {
    TaskQueue* d_queue;
    cudaMalloc(&d_queue, sizeof(TaskQueue));
    // Initialize the queue...

    int grid = num_sms * blocks_per_sm;
    // Launch the persistent kernel (launched only once)
    persistent_worker<<<grid, 256>>>(d_queue, d_output);

    // The host keeps adding tasks to the queue
    for (int i = 0; i < 100000; i++) {
        enqueue_task(d_queue, create_task(i));
    }

    // Notify exit
    int shutdown = 1;
    cudaMemcpy(&d_queue->shutdown, &shutdown, sizeof(int), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}
```

## Caveats

- A persistent kernel exclusively occupies the GPU; other kernels cannot run concurrently
  (unless MPS is used)
- The work queue design must carefully account for race conditions and memory visibility
- Busy-waiting draws high power and is unsuitable for power-sensitive workloads
- The exit mechanism must be reliable — ensure all threads can detect the exit signal
- Not suitable for tasks requiring large amounts of dynamic shared memory or different resource
  configurations
- Harder to debug than ordinary kernels
- CUDA Graphs and persistent kernels each have their place: static workflows suit Graphs,
  dynamic task flows suit persistent kernels

## Runtime Pitfalls

- **Host deadlock from the shutdown copy** — Issuing `cudaMemcpy` of the shutdown flag on the same stream as the never-ending persistent kernel queues the copy behind it, so the host blocks before it can publish the flag and the kernel waits forever. Fix/check: signal shutdown from another stream, through mapped pinned memory, or with `cudaMemcpyAsync` on a separate stream.
- **Cached shutdown or queue reads** — Reading `queue->shutdown` or the head pointer without `volatile`, an atomic, or `__threadfence()` lets the load be cached in a register, so workers never observe updates and spin until cudaErrorLaunchTimeout (702) where a watchdog exists. Fix/check: use atomics or volatile reads with a fence on the producer side and test with compute-sanitizer.
- **Task payload published without a fence** — Writing `tasks[pos]` then advancing `tail` without `__threadfence()` lets a consumer claim the slot and read uninitialized task fields, whose garbage pointers then cause cudaErrorIllegalAddress (700) in the task body. Fix/check: write the payload, `__threadfence()`, then publish the tail with an atomic.
- **Ring buffer overrun** — If producers outpace consumers, the head wraps past `tail + capacity` and overwrites tasks that were never claimed, silently dropping or duplicating work. Fix/check: enforce a free-slot check with an atomic reservation and apply back-pressure to the producer.
- **Occupying the whole GPU blocks other work** — The resident kernel holds every SM, so unrelated kernels and copies queued on the same stream do not execute until it exits, and under a watchdog this surfaces as cudaErrorLaunchTimeout (702). Fix/check: run dependent work on separate streams with explicit ordering, or add a bounded exit/re-launch cycle.
- **Exit before the queue drains** — Setting the shutdown flag while unclaimed tasks remain makes workers break out immediately, losing those tasks with no error. Fix/check: drain the queue before publishing shutdown, or make the flag take effect only when the queue is empty.

## References

- CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution"
- CUDA C++ Programming Guide §10.14 "Atomic Functions"
- CUDA C++ Best Practices Guide §10.1.2 "Asynchronous and Overlapping Transfers with Computation"
- NVIDIA Developer Blog: "Inside Kepler: Dynamic Parallelism and Persistent Threads"
- Source anchor: CUDA C++ Programming Guide §6.2.8 "Asynchronous Concurrent Execution". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp`.
