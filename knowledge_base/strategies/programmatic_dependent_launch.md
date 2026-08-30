# programmatic_dependent_launch

## Overview
- Target architecture: sm_90+ (Hopper / H100 / H200 / B100 / B200)
- Bottleneck type: API overhead / cross-kernel dependency latency
- Expected gain: medium-high (1.5x-3x for sequences of dependent kernels)

## Principle

Programmatic Dependent Launch (PDL) is a mechanism introduced with sm_90 that allows two
dependent kernels (primary and secondary) on the same CUDA stream to overlap partially in
execution — the secondary kernel can launch before the primary kernel finishes.

Traditionally, kernels on the same stream execute strictly in order: the secondary kernel
starts only after the primary has fully completed. If part of the secondary's work does not
depend on all of the primary's results, that time is wasted.

PDL achieves overlap through two APIs:
- `cudaTriggerProgrammaticLaunchCompletion()`: called in the primary kernel, it tells the GPU:
  "all my dependency data is ready — the secondary may start". The primary kernel can continue
  doing work that does not affect the secondary after this call.
- `cudaGridDependencySynchronize()`: called in the secondary kernel, it waits for the ready
  signal from the primary. Only after the signal is received does the secondary continue with
  the part that depends on the data.

This way the execution timelines of the two kernels overlap, reducing total execution time.

## Applicable Scenarios

- Two (or more) data-dependent kernels on the same stream
- The first kernel's computation can be split into "produce the dependency data" and "other
  finishing work"
- The second kernel can start as soon as the dependency data is ready, without waiting for
  the first to fully finish
- Producer-Consumer kernel pairs
- Between multiple stages of a long pipeline

## Implementation Notes

1. **Primary kernel (producer)**:
   - First produce the dependency data the secondary needs
   - All thread blocks call `cudaTriggerProgrammaticLaunchCompletion()`
     (usually after writing shared data to global memory and making it visible)
   - After that, it may continue with finishing work that does not affect the secondary
2. **Secondary kernel (consumer)**:
   - At the start it may do initialization work that does not depend on the primary's data
   - Before accessing the dependency data, call `cudaGridDependencySynchronize()` to wait
   - Continue after receiving the signal
3. **Host-side launch**:
   - Use `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization`
     to configure the secondary kernel for PDL
4. **Combining with CUDA Graphs**:
   - PDL dependencies can be set in a graph using the
     `cudaGraphDependencyTypeProgrammatic` edge data type
5. **Visibility guarantee**:
   - Use `__threadfence_system()` or the proper memory ordering to ensure the data is
     visible before the trigger

## Code Example

```cuda
// Primary kernel (producer): triggers the secondary launch after producing data
__global__ void primary_kernel(float* output_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Stage 1: produce the data the secondary needs
    if (idx < N) {
        output_data[idx] = compute_data(idx);
    }
    // Ensure the data is visible globally
    __threadfence();

    // After all blocks arrive here, trigger the secondary launch
    // (every block must call this; the runtime collects the calls from all blocks)
    cudaTriggerProgrammaticLaunchCompletion();

    // Stage 2: continue other work (executes in parallel with the secondary)
    if (idx < N) {
        cleanup_work(output_data, idx);
    }
}

// Secondary kernel (consumer): waits for the primary's data
__global__ void secondary_kernel(float* input_data, float* result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // May first do initialization that does not depend on input_data
    float local_val = 0.0f;
    init_local_state(local_val, idx);

    // Wait for the primary to finish producing the data
    cudaGridDependencySynchronize();

    // Now it is safe to access input_data
    if (idx < N) {
        result[idx] = process(input_data[idx], local_val);
    }
}

// Host side: configure PDL with the extensible launch API
void launch_pdl_pair(float* d_data, float* d_result, int N) {
    // Launch the primary first
    primary_kernel<<<(N+255)/256, 256>>>(d_data, N);

    // Launch the secondary, configured for programmatic dependent launch
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    // ... configure attributes ...

    cudaLaunchConfig_t config = {};
    config.gridDim = dim3((N+255)/256);
    config.blockDim = dim3(256);
    config.attrs = &attr;
    config.numAttrs = 1;

    void* args[] = {&d_data, &d_result, &N};
    cudaLaunchKernelEx(&config, secondary_kernel, args);
}
```

## Caveats

- Supported only on sm_90+, compiled with `-arch=sm_90` or higher
- All thread blocks of the primary must call
  `cudaTriggerProgrammaticLaunchCompletion()`, otherwise the secondary never launches
- `cudaGridDependencySynchronize()` in the secondary is a blocking wait; placing it on the
  critical path wastes cycles — defer the call as much as possible
- PDL takes effect only between kernels on the same stream
- Compatible with CUDA Graphs; can be configured through edge data
- Data visibility is the developer's responsibility: before the trigger, the data must be
  written and flushed to be globally visible
- PDL is not a substitute for normal inter-kernel dependencies; it applies only to scenarios
  that can be explicitly partially overlapped

## References

- CUDA C++ Programming Guide §6.2.8.6 "Programmatic Dependent Launch and Synchronization"
- CUDA C++ Programming Guide §6.2.8.6.3 "Use in CUDA Graphs"
- CUDA Runtime API: `cudaLaunchKernelEx`, `cudaLaunchAttributeProgrammaticStreamSerialization`
- PTX ISA: `griddepcontrol` instruction (grid dependency control)
