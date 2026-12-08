# algorithmic_register_reduction

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: occupancy (register-limited)

## Principle

The register file of each SM is finite (e.g., 65,536 32-bit registers / 256KB per SM on A100), and the number of registers used per thread directly determines how many warps and blocks can reside concurrently (occupancy). When register pressure is too high, occupancy drops and the SM cannot hide global memory latency by scheduling other warps, reducing throughput.

Reducing the per-thread register count through algorithmic restructuring allows more active warps to reside on the same hardware, improving latency hiding and overall throughput. Common approaches: shrink tile sizes, adopt a streaming variant so that multiple intermediate results are not held simultaneously, and stage scalar accumulators in shared memory and read them back in one pass.

Once register pressure drops below a certain threshold, the occupancy gain brings significant latency-hiding benefits; but beyond a certain occupancy (typically 50%-75%), marginal returns diminish.

## Applicable Scenarios

- NCU shows that occupancy is register-limited (`launch__occupancy_limit_registers` is the limiting factor)
- The kernel uses more than 64 registers per thread (sm_80), leaving fewer than 2 resident blocks per SM
- Compute-intensive kernels with many temporaries / intermediate tiles occupying registers
- The algorithm can split one large tile into multiple smaller tiles computed serially

## Implementation Notes

1. Confirm the current per-thread register count and the limiting factor with `nvcc --ptxas-options=-v` or NCU
2. Shrink tile sizes: e.g., in GEMM split a 128×128 C tile into 64×64 to reduce the number of accumulators per thread
3. Use a streaming variant: compute stage by stage and write back immediately, without keeping multi-stage intermediate results
4. Move large read-only arrays from registers to `__shared__` or constant memory (broadcast scenarios)
5. Use narrower data types (e.g., float->half, int->short) to reduce the register footprint
6. Limit the loop unroll depth (`#pragma unroll N`, keep N moderate)
7. After the change, verify the occupancy gain and measure real performance (higher occupancy does not always mean higher performance)

## Code Example

```cuda
// Pseudocode: load_tile/store_small_tile and the tile sizes are placeholders.
// Before: 16 float accumulators per thread (128x128 tile version)
float acc[16] = {0.0f};
for (int k = 0; k < K; k += BK) {
    load_tile();
    for (int i = 0; i < 16; i++) acc[i] += a[i] * b[i];
}

// After: smaller tile + streaming computation, only 4 accumulators per thread
float acc[4] = {0.0f};  // registers halved
for (int m = 0; m < M; m += BM_SMALL) {
    for (int n = 0; n < N; n += BN_SMALL) {
        for (int k = 0; k < K; k += BK) {
            load_small_tile();
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[i] += a[i] * b[i];
        }
        store_small_tile(acc);
        // Reset to zero; do not reuse accumulators across tiles
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] = 0.0f;
    }
}
```

## Caveats

- Shrinking tiles can increase the number of global memory accesses (lower data reuse); trade off register pressure against bandwidth
- Fewer registers may come with more shared memory usage; confirm that the kernel does not become shared-memory-limited instead of register-limited
- `__launch_bounds__` is a compiler-enforced register cap, but it can cause spills to local memory and hurt performance; prefer algorithmic-level changes first
- Register allocation granularity is a multiple of 4 or 8 (architecture-dependent); reducing by 1-2 registers may not immediately improve occupancy

## Runtime Pitfalls

- **Spills from the forced cap** — a __launch_bounds__ cap or an oversized tile pushes temporaries into local memory, so local stores/loads explode and the kernel slows down despite the higher nominal occupancy. Fix/check: inspect ptxas -v spill counts and NCU local-memory traffic before keeping the cap.
- **Accumulator not reset between tiles** — the streaming variant is supposed to zero `acc[]` after each store; if the reset is missing or placed before the store, later tiles inherit earlier sums and the output is wrong in a tile-shaped pattern. Fix/check: reset immediately after store_small_tile and test tile counts that are not powers of two.
- **Occupancy becomes shared-memory-limited** — moving arrays from registers to __shared__ raises per-block smem instead of lowering occupancy pressure, and dynamic smem past the default limit fails the launch with cudaErrorInvalidValue (1). Fix/check: recompute occupancy for both limits and call cudaFuncSetAttribute when opting into large dynamic smem.
- **Edge strips lost after shrinking tiles** — smaller BM/BN no longer divide M/N and the updated loops drop their predicates, so a strip of the output is never written or a read runs past the last tile (cudaErrorIllegalAddress (700)). Fix/check: keep explicit row/col predicates on every load/store and test non-multiple dimensions.
- **No occupancy change from the smaller register count** — register allocation is rounded to a fixed granularity, so shaving a couple of registers leaves the resident-warp count unchanged. Fix/check: read the ptxas register count and recompute blocks per SM before restructuring further.

## References

- CUDA C++ Programming Guide §8.2 "Maximize Utilization" (§8.2.3 "Multiprocessor Level")
- CUDA C++ Programming Guide §10.38 "Launch Bounds"
- CUDA C++ Best Practices Guide §11.1 "Occupancy"
- Nsight Compute Profiling Guide: `launch__occupancy_limit_registers` metric
- Source anchor: CUDA C++ Programming Guide §8.2.3 "Multiprocessor Level" and §10.38 "Launch Bounds".
