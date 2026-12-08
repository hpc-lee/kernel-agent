# cooperative_groups

## Overview
- Target architecture: all
- Bottleneck type: parallelism / synchronization overhead (cross-block collaboration)

## Principle

Cooperative Groups (CG) is a set of CUDA programming interfaces for thread-group collaboration that
extends the CUDA synchronization model. Traditional CUDA only supports synchronization within a warp
(`__syncwarp`) and within a block (`__syncthreads`); cross-block synchronization requires ending the
kernel and relaunching (or using CDP/PDL).

CG provides several thread-group abstractions:
- `thread_block`: the whole thread block; equivalent to `__syncthreads`
- `warp` / `tiled_partition`: sub-groups inside a warp, supporting finer-grained synchronization
- `grid_group`: all threads of the grid, supporting grid-level synchronization via `grid.sync()`
- `cluster_group` (sm_90+): all threads within a Thread Block Cluster

`grid_group` combined with cooperative launch (`cudaLaunchCooperativeKernel`) lets algorithms that
require global synchronization (e.g., multi-grid iterations, domain-decomposition solvers) complete
within a single kernel, avoiding the overhead of multiple kernel launches.

## Applicable Scenarios

- Scope note: `coalesced_group` and `tiled_partition` are available from sm_80; `cluster_group`
  and cluster-level barriers require sm_90+ with Thread Block Clusters enabled. The document is
  whitelisted as `all` because the sm_80 subset is usable on every supported target.
- Algorithms that need grid-level global synchronization (iterative solvers, CG/GMRES and other linear
  algebra methods)
- Current implementations that achieve cross-block collaboration through many small kernel launches +
  global synchronization
- Fine-grained intra-warp collaboration (grouped synchronization more flexible than `__shfl`)
- Cluster-level synchronization in Thread Block Cluster scenarios (sm_90+)

## Implementation Notes

1. Include the header: `#include <cooperative_groups.h>`, and use the namespace
   `namespace cg = cooperative_groups;`
2. Obtain thread-group handles:
   - Block level: `auto block = cg::this_thread_block();`
   - Grid level: `auto grid = cg::this_grid();` (requires cooperative launch)
   - Warp level: `auto warp = cg::tiled_partition<32>(block);`
3. Synchronize within a group: `group.sync()` replaces `__syncthreads()` / `__syncwarp()`
4. Cooperative launch: launch the kernel with `cudaLaunchCooperativeKernel` from the host
5. After a grid group synchronization, all threads share the same view and can safely exchange data
6. Cluster group (sm_90+): use together with Thread Block Clusters

## Code Example

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// Example: iterative solver for the Poisson equation with grid-level synchronization
__global__ void poisson_iter(float* u, const float* f, int N, float h, int max_iters) {
    auto grid = cg::this_grid();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int iter = 0; iter < max_iters; iter++) {
        // Jacobi update: read the current u, but do not write it until every
        // block has finished reading. Without the first grid.sync(), a fast
        // block can overwrite a neighbor value that a slow block still needs.
        float new_u = 0.0f;
        const bool interior = (idx > 0 && idx < N-1);
        if (interior) {
            new_u = (u[idx-1] + u[idx+1] + h*h*f[idx]) * 0.5f;
        }
        grid.sync();                 // all reads of the current u are done
        if (interior) u[idx] = new_u;
        grid.sync();                 // writes visible to the next iteration
    }
}

// Host side: cooperative launch
void launch_poisson(float* d_u, const float* d_f, int N, float h, int max_iters) {
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    // Check whether the device supports cooperative launch
    int supports_coop;
    cudaDeviceGetAttribute(&supports_coop,
        cudaDevAttrCooperativeLaunch, 0);

    void* args[] = {&d_u, &d_f, &N, &h, &max_iters};
    cudaLaunchCooperativeKernel(
        (void*)poisson_iter,
        dim3(grid_size), dim3(block_size),
        args, 0, 0);
}
```

## Caveats

- `grid_group.sync()` requires cooperative launch, and the grid size must not exceed the maximum number
  of concurrently resident blocks supported by the device (otherwise it deadlocks)
- The maximum grid size for cooperative launch is usually much smaller than for ordinary launches;
  compute the upper bound with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
- The CG header may increase compile time and code size
- The `tiled_partition` size must be a compile-time constant and a power of 2
- Cluster group is only supported on sm_90+ and requires enabling Thread Block Clusters

## Runtime Pitfalls

- **grid.sync() under an ordinary launch** — launching a kernel that calls cg::this_grid().sync() with <<<>>> violates the cooperative contract, so the barrier has no valid grid-wide semantics and the kernel hangs or computes wrong data. Fix/check: launch only via cudaLaunchCooperativeKernel after confirming cudaDevAttrCooperativeLaunch.
- **Grid larger than the co-resident limit** — a cooperative grid above cudaOccupancyMaxActiveBlocksPerMultiprocessor times the SM count cannot be fully resident, so grid.sync() waits forever (watchdog may report cudaErrorLaunchTimeout (702)). Fix/check: clamp grid size to the occupancy limit and keep a grid-stride loop for full coverage.
- **Early exit before a grid barrier** — a block that returns because it has no work skips the remaining grid.sync() calls and deadlocks every other block. Fix/check: no thread or block may exit before the last grid barrier; predicate the work, not the loop containing sync.
- **Device without cooperative launch** — running on a device that does not support cooperative launch makes the launch fail or leaves grid.sync() undefined. Fix/check: query cudaDevAttrCooperativeLaunch per device and keep a multi-kernel fallback path.
- **Unchecked attribute query** — cudaDeviceGetAttribute returns 0 for an unsupported device, and the code proceeds to launch anyway, surfacing as a launch error or an invalid grid.sync. Fix/check: branch on the returned attribute and fail early with a clear message.
- **Cooperative launch limits parallelism** — small-grid cooperative launches add synchronization cost and reduce occupancy, so a workload that did not need grid sync gets slower. Fix/check: keep cooperative launch only where cross-block barriers are required and compare against the multi-kernel version.

## References

- CUDA C++ Programming Guide §11 "Cooperative Groups"
- CUDA C++ Programming Guide §11.7 "Grid Synchronization"
- CUDA C++ Programming Guide §10.6 "Synchronization Functions"
- `cooperative_groups.h` API documentation
- Source anchor: CUDA C++ Programming Guide §11 "Cooperative Groups".
