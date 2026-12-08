# occupancy_memory_codesign

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency / insufficient occupancy

## Principle

In memory-latency-bound kernels, occupancy is the key means of hiding memory latency.
When a warp stalls waiting for a memory operation, the SM must switch to another executable warp
to keep the compute units busy. The more active warps, the stronger the latency-hiding ability.

Occupancy-memory codesign means optimizing simultaneously:
- **Register usage**: fewer registers per thread → more resident warps per SM
- **Shared memory usage**: less shared memory per block → more resident blocks per SM
- **Memory access pattern**: better coalescing, prefetching, and cache usage → lower average latency per access

Core idea: do not simply chase the highest occupancy; find the best balance between occupancy and
per-thread memory efficiency. Some kernels already hide latency well at 50% occupancy; pushing
occupancy further can hurt because too few registers per thread cause more instruction replays.

## Applicable Scenarios

- Memory-latency-bound (NCU: high Memory Latency, high Stall Long Scoreboard)
- Achieved Occupancy far below Theoretical Occupancy
- High register pressure (each thread uses many registers)
- Large shared memory usage limits the number of blocks per SM
- Poor memory access patterns further aggravating the latency problem

## Implementation Notes

1. **Measure the current state**:
   - Use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to compute the theoretical occupancy
   - Use NCU to inspect `sm__warps_active.avg.pct_of_peak_sustained_active`
2. **Reduce register pressure**:
   - Reduce the number of local variables; reuse variables
   - Use `__launch_bounds__` to let the compiler target register allocation at a desired occupancy
   - Reduce the unroll factor (`#pragma unroll` may increase register usage)
   - Use fewer temporaries; compute directly
3. **Optimize shared memory**:
   - Keep only the necessary data in shared memory
   - Reuse shared memory buffers (use the same memory for different phases)
   - Shrink the tile size (if it is not the bottleneck)
4. **Optimize memory access**:
   - Ensure coalesced access (consecutive threads access consecutive memory)
   - Use shared memory for block-level data reuse
   - Exploit L1 / L2 cache (adjust the cache configuration)
5. **Iterate**: after each change, re-measure and find the performance peak

## Code Example

```cuda
// Use __launch_bounds__ to control register allocation and raise occupancy
// maxThreadsPerBlock = 256, minBlocksPerMultiprocessor = 8
__global__ void
__launch_bounds__(256, 8)
optimized_kernel(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Fewer local variables: use expressions directly instead of temporaries
    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        // Compute directly to avoid too many intermediate variables in registers
        out[i] = sin(in[i]) * cos(in[i]) + log(in[i] + 1.0f);
    }
}

// Shared memory reuse: use the same smem in different phases
__global__ void smem_reuse_kernel(float* data, int N) {
    __shared__ float smem[1024];

    int tid = threadIdx.x;

    // Phase 1: use smem for tile loading
    load_tile_to_smem(smem, data, tid);
    __syncthreads();
    compute_with_smem_phase1(smem, tid);
    __syncthreads();

    // Phase 2: reuse smem for the reduction
    // The previous phase's data in smem is no longer needed, safe to overwrite
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += data[i];
    }
    // Warp reduction...
    smem[tid / 32] = sum;
    __syncthreads();
    // ... final reduction
}

// Host side: query and choose a suitable block size to reach the target occupancy
void launch_with_target_occupancy(void* kernel, float* data, int N,
                                   float target_occupancy = 0.75f) {
    int sm_count;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);

    // Try different block sizes
    int best_block = 256;
    int best_grid = 1;
    int best_blocks_per_sm = 0;

    for (int bs : {128, 256, 512, 1024}) {
        int blocks_per_sm;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, kernel, bs, 0);

        // 2048 = max threads/SM for sm_70+; query
        // cudaDevAttrMaxThreadsPerMultiProcessor for full generality
        float occupancy = (blocks_per_sm * bs) / 2048.0f;
        if (occupancy >= target_occupancy && blocks_per_sm > best_blocks_per_sm) {
            best_blocks_per_sm = blocks_per_sm;
            best_block = bs;
            best_grid = sm_count * blocks_per_sm;
        }
    }

    ((void(*)(float*, int))kernel)<<<best_grid, best_block>>>(data, N);
}
```

## Caveats

- Occupancy is not the higher the better: beyond a certain threshold the marginal benefit diminishes
- For memory-bandwidth-bound kernels, high occupancy helps queue more requests and improve bandwidth utilization
- Unreasonable `__launch_bounds__` settings can cause register spilling to local memory, hurting performance instead
- Always verify with actual measurements: occupancy predictions are only theoretical values
- Shared memory and registers can be limiting factors at the same time; optimize both together
- On some architectures L1 cache and shared memory share resources; more smem means less L1 and vice versa

## Runtime Pitfalls

- **`__launch_bounds__` forcing spills** — Setting a high `minBlocksPerMultiprocessor` caps registers hard enough that the compiler spills, so local memory traffic grows and the kernel is slower despite higher theoretical occupancy. Fix/check: inspect `-Xptxas=-v` for spill bytes and relax the minimum blocks until they disappear.
- **Grid sized from occupancy without a grid-stride loop** — Replacing the original grid with `sm_count * blocks_per_sm` processes only the first portion of N when the kernel is a plain one-element-per-thread launch, silently truncating the output. Fix/check: use a grid-stride loop covering all indices, or keep the original grid sized by N.
- **Shared-memory phase reuse without a barrier** — Overwriting the same `smem` buffer in phase 2 before all warps finish phase 1 reads leaves some threads consuming overwritten data, giving nondeterministic results. Fix/check: keep a `__syncthreads()` at the phase boundary and verify the reuse with compute-sanitizer racecheck.
- **Dynamic smem over the default limit** — A per-thread smem callback at a large block size can push the launch past the default dynamic limit, failing with cudaErrorInvalidValue (1) unless the opt-in attribute is set. Fix/check: compare the requested size to the device limit and call `cudaFuncSetAttribute` for the kernel before launching.
- **Lower occupancy chosen for register headroom** — Cutting registers via `__launch_bounds__` or fewer temporaries can reduce ILP and increase instruction replays, so the kernel runs slower at higher occupancy with no error. Fix/check: benchmark each configuration and keep the occupancy point at the measured performance peak, not the maximum.
- **Occupancy query and launch disagree on smem** — Querying with zero dynamic smem while launching with a nonzero size overestimates resident blocks and can select a configuration that does not actually fit, failing at launch with cudaErrorInvalidValue (1) or cudaErrorLaunchOutOfResources (701). Fix/check: feed the exact launch smem size into every occupancy query.

## References

- CUDA C++ Programming Guide Appendix 20 "Compute Capabilities" (per-architecture resource specifications)
- CUDA C++ Programming Guide §10.38 "Launch Bounds" (`__launch_bounds__`)
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- CUDA Runtime API: `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
- Nsight Compute: `sm__warps_active`, `sm__warps_launched` and other metrics
- Source anchor: CUDA C++ Programming Guide §10.38 "Launch Bounds". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/gemm/threadblock/mma_multistage.h`.
