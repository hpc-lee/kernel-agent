# programmatic_dependent_launch

## Overview
- Target architecture: sm_90+ (Hopper / H100 / H200 / B100 / B200)
- Bottleneck type: API overhead / cross-kernel dependency latency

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

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cutlass/arch/grid_dependency_control.h` — `launch_dependent_grids` (line 87) emits `griddepcontrol.launch_dependents`; `wait_on_dependent_grids` (line 97) emits `griddepcontrol.wait`.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/arch/grid_dependency_control.h#L87
- `examples/63_hopper_gemm_with_weight_prefetch/collective/sm90_mma_tma_gmma_ss_warpspecialized_with_prefetch.hpp` — a real Hopper mainloop that uses both calls (lines 423, 449, and 600).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/63_hopper_gemm_with_weight_prefetch/collective/sm90_mma_tma_gmma_ss_warpspecialized_with_prefetch.hpp#L423

This technique requires Hopper (sm_90+) hardware. The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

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

## Runtime Pitfalls

- **Not every primary block triggers** — If the trigger sits behind a block-varying guard, the runtime cannot release the secondary at the intended point and the overlap collapses to serial execution. Fix/check: call `cudaTriggerProgrammaticLaunchCompletion()` unconditionally in every block of the primary.
- **Missing visibility before the trigger** — Omitting `__threadfence()` between the data store and the trigger lets the secondary observe stale or partially written output, producing wrong results with no error. Fix/check: write the dependency data, issue `__threadfence()`, then trigger.
- **Secondary reads before `cudaGridDependencySynchronize`** — Moving the sync after the first access to the primary's output races the two kernels and reads uninitialized memory. Fix/check: place `cudaGridDependencySynchronize()` before the first dependent load, after the independent prologue.
- **Attribute missing on the secondary launch** — Launching the secondary with plain `<<<>>>` instead of `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization` disables the overlap, so the stream serializes exactly as before and the expected speedup disappears. Fix/check: verify the attribute is present and that both kernels are on the same stream.
- **Secondary placed on a different stream** — PDL only orders kernels on the same stream; a secondary on another stream can start immediately and consume the primary's partial output, giving wrong results. Fix/check: keep both launches on one stream and use events only for cross-stream ordering.
- **Launch argument packing mismatch** — With `cudaLaunchKernelEx` and a `void* args[]` array, passing an argument value instead of its address, or the wrong count, makes the kernel read garbage pointers and fail with cudaErrorInvalidValue (1) or cudaErrorIllegalAddress (700). Fix/check: pass the address of each argument and match the kernel signature exactly.

## References

- CUDA C++ Programming Guide §6.2.8.6 "Programmatic Dependent Launch and Synchronization"
- CUDA C++ Programming Guide §6.2.8.6.3 "Use in CUDA Graphs"
- CUDA Runtime API: `cudaLaunchKernelEx`, `cudaLaunchAttributeProgrammaticStreamSerialization`
- PTX ISA: `griddepcontrol` instruction (grid dependency control)
