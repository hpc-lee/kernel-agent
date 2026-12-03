# occupancy_codesign

## Composition
- Members (in application order): launch_bounds_tuning -> shared_memory_optimization -> register_pressure_reduction
- Target architectures: all
- Confidence: medium

## How They Fit Together

Occupancy is jointly limited by registers and shared memory. launch_bounds/maxrregcount set the per-thread register budget, shared-memory optimization reduces per-block shared memory, and register-pressure reduction keeps the hot loop within the new budget. Tune the three together against the NCU occupancy limiter instead of optimizing one resource in isolation.

## Skeleton Code

```cuda
__global__ void __launch_bounds__(256, 4) kernel(...) {
  extern __shared__ float smem[];  // size chosen for 4 blocks/SM
  // keep the hot loop within the register budget
}
```

## Source
- CUDA C Programming Guide: Occupancy, launch bounds, shared memory; Nsight Compute Occupancy section (limiter: registers/shared).
