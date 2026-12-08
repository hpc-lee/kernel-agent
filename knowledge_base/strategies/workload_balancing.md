# workload_balancing

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: parallelism / load balancing

## Principle

In the GPU's SIMT execution model, threads within a warp must advance in lockstep. If threads in
a warp have different amounts of work (workload imbalance), the light threads must wait for the
heavy ones, wasting compute resources. Similarly, imbalance between blocks makes the tail blocks
the bottleneck, and the whole kernel is dragged down by the slowest block.

Load-balancing optimizations include:
- **Per-thread work balancing**: redistribute irregular work so each thread handles a similar
  amount of computation
- **Block size adjustment**: use large blocks (512+ threads) to shrink the impact of partial
  tail warps
- **Stripping divergence before synchronization points**: before `__syncthreads()` and similar
  sync points, move early-finishing threads off the critical path, or reorder so warp threads
  reach the sync point at nearly the same time
- **Dynamic task assignment**: fetch work dynamically from a global task pool with atomic
  counters (like the work-queue pattern of persistent kernels)

## Applicable Scenarios

- Irregular computation: the compute per data element varies (ray tracing, molecular dynamics,
  sparse computation)
- Conditional branches cause severe divergence within warps
- Large differences in work between blocks (edge blocks with few elements, irregular domains)
- NCU shows high Warp Stall Long Scoreboard or low SM utilization
- Tail blocks run far longer than the average

## Implementation Notes

1. **Static balancing** (regular problems):
   - Adjust the data partitioning so every block/thread handles similar amounts of data
   - Use larger blocks (512 or 1024 threads) to reduce the fraction of partial tail blocks
2. **Dynamic balancing** (irregular problems):
   - Global atomic task pool: grab tasks with `atomicAdd(&task_counter, 1)`
   - Each thread immediately grabs the next task after finishing the current one, avoiding idle
     waits
3. **In-warp balancing**:
   - Reorganize data before sync points to shorten the duration of warp divergence
   - Separate light and heavy branches so early-finishing threads start other useful work
4. **Sorting / grouping**:
   - Put tasks of similar workload in the same warp/block to reduce divergence
5. **Grid-stride + dynamic chunks**:
   - Each thread processes multiple elements, but with dynamically adjusted chunk sizes

## Code Example

```cuda
// Scheme 1: dynamic task assignment (atomic task pool)
__global__ void dynamic_workload_kernel(Task* tasks, int num_tasks, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int s_task_idx;

    if (threadIdx.x == 0) {
        s_task_idx = atomicAdd(&d_global_task_counter, 32);   // grab 32 at a time
    }
    __syncthreads();

    int base = s_task_idx;
    int local_tid = threadIdx.x;

    while (base + local_tid < num_tasks) {
        // process the task
        process_task(&tasks[base + local_tid], output);

        // grab the next batch
        if (threadIdx.x == 0) {
            s_task_idx = atomicAdd(&d_global_task_counter, 32);
        }
        __syncthreads();
        base = s_task_idx;
    }
}

// Scheme 2: strip divergence before the sync point
__global__ void balanced_stencil(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // preload the data (all threads do this)
    float val = 0.0f;
    bool valid = (idx > 0 && idx < N-1);
    if (valid) {
        val = (in[idx-1] + in[idx] + in[idx+1]) / 3.0f;
    }

    // all threads reach this point at nearly the same time; the divergent
    // region is short
    __syncthreads();   // the work before the sync point is fairly balanced

    if (valid) {
        out[idx] = val;
    }
}
```

## Caveats

- Dynamic task assignment adds atomic overhead; the task granularity must not be too fine
- Large blocks (512/1024) can lower occupancy; trade off
- Load-balancing optimizations usually add code complexity; profile first to confirm the
  bottleneck
- Some algorithms (recursive, strongly data-dependent) resist load balancing
- Measure the improvement with NCU metrics such as
  `sm__warps_active.avg.pct_of_peak_sustained_active`
- Sorting/grouping has preprocessing cost; it suits many tasks with long processing times

## Runtime Pitfalls

- **Divergent `__syncthreads()` in the task loop** — when `base + local_tid` exceeds `num_tasks`, some threads leave the `while` loop while others still hit the in-loop `__syncthreads()`, deadlocking the block (watchdog may report cudaErrorLaunchTimeout (702)). Fix/check: keep all threads in the loop and mask work per thread, or use an exit condition every thread evaluates identically.
- **Counter not reset between launches** — the global task counter keeps its value from the previous launch, so the next kernel starts mid-range and leaves the low tasks unprocessed. Fix/check: `cudaMemsetAsync` the counter on the stream before each launch.
- **Counter reset inside the kernel** — having one block reset the counter races the first `atomicAdd` from other blocks, so tasks at the start of the range are skipped or duplicated. Fix/check: reset from the host before launch rather than from device code.
- **Block size beyond the device maximum** — choosing a block size above `cudaDevAttrMaxThreadsPerBlock` makes the launch fail with cudaErrorInvalidConfiguration (9). Fix/check: clamp `blockDim` to the queried device limit.
- **Large blocks lowering occupancy** — blocks of 512 or 1024 threads can cut the number of resident blocks enough to lose latency hiding; the code is correct but slower. Fix/check: compare achieved occupancy in NCU across block sizes instead of assuming larger is better.
- **Grid sized for the average block** — one block per element range leaves the final irregular blocks running far longer (tail effect), and wall time is set by the slowest block with no error. Fix/check: use a grid-stride or persistent grid sized to the SM count and profile per-block durations.

## References

- CUDA C++ Programming Guide §5.2 "Thread Hierarchy"
- CUDA C++ Best Practices Guide §11.3 "Thread and Block Heuristics"
- CUDA C++ Best Practices Guide §13.1 "Branching and Divergence" (divergence and performance)
- Nsight Compute Profiling Guide: workload-balance related metrics
- Source anchor: CUDA C++ Programming Guide §5.2 "Thread Hierarchy". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/kernel/threadblock_scheduler.h`.
