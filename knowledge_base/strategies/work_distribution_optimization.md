# work_distribution_optimization

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: warp divergence / load imbalance / compute efficiency

## Principle

Work distribution optimization reorganizes how data or tasks are assigned to reduce warp-level
branch divergence and raise hardware utilization. The core idea: **let threads within the same
warp/block execute the same kind of work**, avoiding the divergence where some threads in a warp
take path A and others take path B.

CUDA Best Practices Guide §12.1.2 states:

> Any flow control instruction (if, switch, do, for, while) can significantly impact the effective instruction throughput by causing threads of the same warp to diverge... To obtain best performance in cases where the control flow depends on the thread ID, the controlling condition should be written so as to minimize the number of divergent warps.

Main strategies:

1. **Sort/bucket by branch outcome**: first sort or bucket the data by its category label so
   that data of the same category is contiguous in memory, then assign warps/blocks by category.
   Every warp then processes the same category along the same code path, with no divergence.

2. **Split kernels by category**: write one dedicated kernel per category (or instantiate a
   kernel template per category) and call them separately. Each kernel has no internal branches,
   which is maximally efficient. This is "space for time".

3. **Warp-uniform conditions**: make branch conditions depend only on `threadIdx.x / warpSize`
   (i.e., the warp index), not the lane index. All threads in a warp then take the same path;
   different warps may differ (warps are not synchronized with each other, so divergence between
   warps costs nothing).

4. **Dynamic scheduling / work stealing**: assign work dynamically from a global task queue
   (atomic-incremented index) instead of the static `blockIdx.x * blockDim.x + threadIdx.x`.
   Suits workloads with very uneven amounts of work (ray tracing, sparse grid traversal).

5. **Sort by workload**: for tasks with unequal workloads (e.g., sparse matrix rows of
   different lengths), sort by workload before assigning blocks, so blocks hold similar amounts
   of work and in-block waiting is reduced.

## Applicable Scenarios

- Data has clear category labels and different categories take different code paths
- Severe warp divergence; NCU shows a high proportion of divergent branches (e.g., the
  `branch_inst_executed` source metric)
- Task workloads vary widely (uneven sparse matrix row lengths, very different particle
  lifetimes)
- Conditional branches depend on data content rather than thread indices
- One kernel handles several data types, each needing different compute logic

## Implementation Notes

1. **Data sorting / bucketing**:

   - Two-pass counting sort: count each category with `atomicAdd`, build an exclusive prefix sum
     for the per-category offsets, then scatter each element into its bucket
   - Or use a warp/block ballot + scan stream compaction (see `stream_compaction`) to build one
     compact array per category
   - The bucketing key can be the category label, an estimated workload, the access pattern, etc.

2. **Splitting kernels by category**:

   ```
   kernel_A<<<...>>>(data_A, count_A);  // only category A, no branches
   kernel_B<<<...>>>(data_B, count_B);  // only category B, no branches
   kernel_C<<<...>>>(data_C, count_C);  // only category C, no branches
   ```

   Alternative: `kernel_all<<<...>>>(data, N)` selecting paths internally with if/switch.

3. **Designing warp-uniform conditions**: if a condition is unavoidable, make it uniform at warp
   granularity. For example, assign different tasks per warp:

   ```cuda
   int warp_id = threadIdx.x / warpSize;
   if (warp_id == 0) {
       // task A: the whole warp does it together, no divergence
   } else if (warp_id == 1) {
       // task B: the whole warp does it together, no divergence
   }
   ```

4. **Dynamic task scheduling**:

   - Use a global atomic counter to hand out task indices
   - Each thread takes one task from the pool, processes it, then takes the next
   - Suits fine-grained, high-volume tasks with uneven workloads

5. **Compute per-bucket start offsets after bucketing**: count each category with an atomic
   histogram (or a parallel reduction), then an exclusive prefix sum for the start offsets.

## Code Example

```cuda
#include <cuda_runtime.h>

// Example 1: bucket by category with a two-pass counting sort (pure CUDA).
// Pass 1 counts the categories; the host builds the exclusive offsets for the
// small category set; pass 2 scatters each element into its bucket. After
// this, one category is contiguous and a warp follows a single path.
__global__ void count_categories(const int* __restrict__ types,
                                 int* __restrict__ counts, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[types[i]], 1);
}

__global__ void scatter_categories(const int* __restrict__ types,
                                   const float* __restrict__ values,
                                   int* __restrict__ offsets,
                                   int* __restrict__ sorted_types,
                                   float* __restrict__ sorted_values, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int t = types[i];
        const int pos = atomicAdd(&offsets[t], 1);  // reserve the slot once
        sorted_types[pos] = t;
        sorted_values[pos] = values[i];
    }
}

// Host: zero d_counts, launch count_categories, copy the counts back, build
// the exclusive prefix sum h_offsets[k+1], copy the first k entries into
// d_offsets, then launch scatter_categories. k is the category count.

// Example 2: bucketing by category + dedicated kernels (max efficiency)
// Assume 3 categories; call 3 dedicated kernels
__global__ void kernel_type0(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // type-0-only logic, no branches
        float v = in[i];
        out[i] = v * v + 1.0f;  // type 0: square + 1
    }
}
__global__ void kernel_type1(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = in[i];
        out[i] = sqrtf(fabsf(v));  // type 1: square root
    }
}
__global__ void kernel_type2(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = in[i];
        out[i] = 1.0f / (1.0f + expf(-v));  // type 2: sigmoid
    }
}

// host-side dispatch
void dispatch_by_type(const float* d_all_data, const int* d_types, int N,
                      float* d_out) {
    // Step 1: build one index array per category (via copy_if, or sort + boundary scan)
    // ... bucketing implementation omitted; assume per-category arrays and sizes exist ...

    int count0 = 1000, count1 = 2000, count2 = 3000;  // example values
    const float* d_data0 = d_all_data;       // example pointers
    const float* d_data1 = d_all_data + count0;
    const float* d_data2 = d_all_data + count0 + count1;
    float* d_out0 = d_out;
    float* d_out1 = d_out + count0;
    float* d_out2 = d_out + count0 + count1;

    // Step 2: launch the dedicated kernels
    kernel_type0<<<(count0 + 255)/256, 256>>>(d_out0, d_data0, count0);
    kernel_type1<<<(count1 + 255)/256, 256>>>(d_out1, d_data1, count1);
    kernel_type2<<<(count2 + 255)/256, 256>>>(d_out2, d_data2, count2);
}

// Example 3: dynamic task scheduling (global atomic counter)
__device__ int g_task_counter = 0;  // reset with cudaMemsetToSymbol before launch

__global__ void dynamic_dispatch_kernel(float* out, const float* in,
                                        const int* task_indices,
                                        int num_tasks, int N) {
    // each thread takes a task, processes it, then takes the next
    while (true) {
        int task_id = atomicAdd(&g_task_counter, 1);
        if (task_id >= num_tasks) break;

        int idx = task_indices[task_id];
        if (idx < N) {
            // process the task (all threads take the same code path, no divergence)
            float v = in[idx];
            out[idx] = v * 2.0f + 1.0f;
        }
    }
    // Note: reset g_task_counter with cudaMemsetToSymbol before each launch.
}

// Example 4: warp-level task assignment (each warp handles one task type)
__global__ void warp_specialized_kernel(float* out, const float* in,
                                        int N, int num_types) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int lane_id = threadIdx.x % warpSize;
    unsigned int mask = 0xffffffff;

    // each warp handles one task type (round-robin by warp_id)
    int task_type = warp_id % num_types;

    // all threads in a warp process the same task type, no divergence
    // each thread handles one data item of that type
    for (int i = warp_id * warpSize + lane_id; i < N;
         i += gridDim.x * blockDim.x) {
        float v = in[i];
        if (task_type == 0) {
            out[i] = v * v;
        } else if (task_type == 1) {
            out[i] = sqrtf(v);
        } else {
            out[i] = expf(-v);
        }
    }
    // Note: simplified example; in practice ensure every category is processed
    // exactly once
}
```

## Caveats

- Bucketing/sorting itself costs (1-2 passes over global memory plus O(n log n) sorting); the
  downstream compute must be large enough to amortize it
- Splitting kernels by category increases code and maintenance cost, especially with many
  categories
- Dynamic scheduling has atomic overhead; with very fine-grained tasks the atomics can become
  the bottleneck -- increase the task granularity (each thread takes a batch of tasks)
- After bucketing, category sizes can differ a lot; adjust each kernel's grid size to fill the
  GPU
- Sorting/bucketing reorders the original data; if later operations depend on order, save and
  restore the indices
- For only 2 paths where one path is very short, predication may be simpler and faster than
  bucketing
- Warp-level task assignment suits a small number of task types (2-4); with more types, the
  scheduling overhead of warp switching grows
- Bucketing is space-for-time: it needs extra storage for the bucketed arrays (or index arrays)

## Runtime Pitfalls

- **Zero-size kernel launch** — after bucketing, a category with no elements yields a grid dimension of zero and the launch fails with cudaErrorInvalidConfiguration (9). Fix/check: skip kernels whose per-category count is zero.
- **Lost original ordering** — sorting or bucketing reorders elements, so writing results in bucket order without the saved permutation silently permutes the output. Fix/check: carry the original indices through the sort and scatter results back, or sort back before returning.
- **Task counter not reset** — a `__device__` atomic counter that persists across launches makes the next launch start past the task range and drop work. Fix/check: reset the counter with `cudaMemsetAsync` on the same stream before every launch.
- **Concurrent kernels sharing one counter** — launching the same dynamic-dispatch kernel on two streams reuses a single global counter, so tasks are split or double-consumed between them. Fix/check: use a per-launch counter buffer passed as a kernel argument.
- **Warp-uniform branch on unpartitioned data** — assigning `task_type = warp_id % num_types` while each warp still iterates the whole index range processes every element under multiple types and races on the output. Fix/check: partition the data by category first so each element is visited by exactly the matching warp.
- **Atomic granularity too fine** — one `atomicAdd` per element serializes on the counter and can dominate runtime without any error. Fix/check: grab a batch of tasks per atomic and measure counter contention in NCU.

## References

- CUDA C++ Best Practices Guide §12.1.2 "Control Flow Instructions" (divergence and how to
  minimize it)
- CUDA C++ Best Practices Guide §13 "Control Flow" (control-flow optimization overview)
- CUDA C++ Programming Guide §10.19 "Warp Vote Functions" (warp voting to detect branch
  consistency)
- Thrust documentation: `sort_by_key`, `copy_if`, `reduce_by_key` (bucketing/sorting utilities)
- CUB documentation: `DeviceSelect`, `DeviceReduce`, `DeviceScan` (high-performance bucketing
  primitives)
- CUDA C++ Best Practices Guide §11 "Execution Configuration Optimizations" (execution
  configuration and load balancing)
