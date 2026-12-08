# tmem_allocation_tuning

## Overview
- Target architecture: sm_100a / sm_101a / sm_103a (Blackwell B100/B200/B300 datacenter, 5th-generation Tensor Cores + TMEM)
- Applicable SM: sm_100a, sm_103a, sm_110a
- Bottleneck type: compute throughput / on-chip storage (TMEM 256 KB/CTA is a scarce resource; poor allocation limits tile size)

## Principle

The Blackwell 5th-generation Tensor Core has a dedicated **Tensor Memory (TMEM)**: 512 columns x
128 rows x 32 bits = 256 KB of on-chip storage per CTA, serving tcgen05 MMA operations. The A, B
operands and the D (accumulator) matrix can reside in TMEM and are accessed directly at high speed
by the Tensor Core.

TMEM is a scarce resource -- 256 KB sounds like a lot, but consider that:
- The larger the output tile, the more D accumulator columns are needed (e.g., a 128x256 FP32
  accumulator = 128 KB)
- The A/B operands consume TMEM columns (e.g., an FP8 A matrix with K=32 needs columns)
- Double buffering requires two A/B sets to support pipelining
- In CTA Group mode, two CTAs share the TMEM resources

TMEM allocation has strict hardware constraints:
- Allocation unit: 32 columns (each column = 128 rows x 32 bits = 512 bytes)
- The number of allocated columns must be a **power of 2** (32, 64, 128, 256, 512)
- The number of columns allocated within a CTA **must not increase** between successive
  allocations (allocate large blocks first, then smaller or equal ones)
- Allocation/deallocation is executed by a single warp

Therefore, the TMEM allocation plan -- how many columns for D (accumulator), how many for A/B,
whether to double buffer, and which MMA shape to choose -- directly determines how much
performance tcgen05 can deliver.

## Applicable Scenarios

- tcgen05 GEMM / convolution kernels on Blackwell (B100/B200/B300, sm_100a / sm_101a / sm_103a)
- The MMA output tile is limited by TMEM capacity and cannot use larger shapes
- Want to double-buffer the accumulator in TMEM to support an asynchronous MMA pipeline
- Multiple MMA kernels compete for TMEM on the same SM (TMEM is CTA-level, but concurrent active
  CTAs are assigned to different TMEM partitions)
- Tile-size autotuning for tcgen05 kernels

## Implementation Notes

1. **TMEM budget planning** (single CTA, FP8 f8f6f4 example):
   - Total budget: 512 columns = 256 KB
   - D (accumulator, FP32): M=128 rows, N=256 columns -> 256 TMEM columns (each column holds
     128 x 32 bits)
     (Note: the exact column count depends on the MMA shape and the TMEM layout mapping;
     see the tcgen05 documentation)
   - A (FP8, K=32): about 32 columns
   - B (FP8, K=32): about 32 columns
   - Double-buffered A/B: x2 -> about 128 columns
   - Total: 256 (D) + 128 (A double-buffered) + 128 (B double-buffered) = 512 columns
     (exactly the full budget)
2. **Allocation strategy**:
   - Prioritize D (accumulator) columns first: the larger D is, the larger the output tile and
     the higher the operand reuse
   - Then secure the A/B columns for K: the larger K is, the more work each MMA step completes
   - Consider double buffering last: with spare TMEM, double-buffer A/B to improve pipeline
     efficiency
3. **Allocation order constraint**:
   - Successive `tcgen05.alloc` calls within a CTA must not allocate more columns than the
     previous one
   - Allocate large blocks first, then smaller (or equal) ones
   - Violating this is undefined behavior
4. **Accumulator double buffering (D double buffering)**:
   - Allocate two D accumulator regions
   - One is used by the current MMA, the other for reading back results / initializing the
     next round
   - This overlaps compute with stores (like register double buffering, but using TMEM instead
     of registers)
5. **Column reuse**:
   - For large-N problems, when the output tile's N exceeds the D columns TMEM can hold,
     strip-mine along N: split the output into multiple N tiles and reuse the same A and D
     TMEM space for each N tile
   - After each N tile finishes, write D from TMEM back to global, then load the next B tile
6. **CTA Group mode**:
   - In `.cta_group::2` mode, two CTAs allocate and use TMEM cooperatively
   - The available TMEM resources are shared by the two CTAs (each manages its own portion)
   - Suitable for very large output tiles (M=256)

## Code Example

```cuda
// Conceptual TMEM allocation and management example (sm_100a+)
// In practice, compute the exact column counts from the specific tcgen05.mma shape

// === TMEM allocation (executed by a single warp) ===
// Syntax: tcgen05.alloc.cta_group::N.sync.aligned.shared::cta.b32 [dst_addr], nCols;
//   - dst_addr: a shared memory address; on success the TMEM base address is written there
//   - nCols: number of columns; must be a multiple of 32 and a power of 2
//            (32, 64, 128, 256, 512)
//   - The instruction blocks until the allocation succeeds

__device__ void tmem_allocation_example() {
    __shared__ uint32_t tmem_d_addr;   // TMEM base address of the D accumulator
    __shared__ uint32_t tmem_a_addr;   // TMEM base address of the A matrix
    __shared__ uint32_t tmem_b_addr;   // TMEM base address of the B matrix

    int warp_id = threadIdx.x / 32;

    if (warp_id == 0) {   // warp 0 performs all allocations
        // The [dst] operand is a 32-bit shared-space address; convert the
        // generic smem pointer with __cvta_generic_to_shared first
        uint32_t d_dst = __cvta_generic_to_shared(&tmem_d_addr);
        uint32_t a_dst = __cvta_generic_to_shared(&tmem_a_addr);
        uint32_t b_dst = __cvta_generic_to_shared(&tmem_b_addr);

        // Allocate the largest block first (D accumulator)
        // Assume D needs 256 columns (e.g., a 128-row x 256-column FP32 accumulator)
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
            "[%0], 256;"
            :: "r"(d_dst)
            : "memory"
        );

        // Then allocate A (64 columns, double-buffered K=32 x 2)
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
            "[%0], 64;"
            :: "r"(a_dst)
            : "memory"
        );

        // Then allocate B (64 columns, double-buffered)
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 "
            "[%0], 64;"
            :: "r"(b_dst)
            : "memory"
        );

        // After the allocations, optionally relinquish the allocation permit
        // so other CTAs can obtain resources faster
        // asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();

    // Use tmem_d_addr / tmem_a_addr / tmem_b_addr for tcgen05.mma operations
    // ... tcgen05.ld / tcgen05.mma / tcgen05.st ...

    __syncthreads();

    if (warp_id == 0) {
        // Deallocate TMEM (in reverse order).
        // tcgen05.dealloc takes the TMEM address VALUE (read from smem), not a pointer
        uint32_t taddr_b = tmem_b_addr;
        uint32_t taddr_a = tmem_a_addr;
        uint32_t taddr_d = tmem_d_addr;

        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;"
            :: "r"(taddr_b)
            : "memory"
        );
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;"
            :: "r"(taddr_a)
            : "memory"
        );
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
            :: "r"(taddr_d)
            : "memory"
        );
    }
}

// === Accumulator double buffering (concept) ===
// Allocate two D TMEM regions and ping-pong between them
//   stage 0: MMA writes D0 while results are read back from D1
//   stage 1: MMA writes D1 while results are read back from D0
// (the concrete implementation depends on the K-loop structure and pipeline depth)
```

## Caveats

- **Power-of-2 constraint**: the number of allocated columns must be a power of 2
  (32, 64, 128, 256, 512); 96 or 192 etc. are not allowed; round up when the requirement is
  not a power of 2
- **Allocation order constraint**: within a CTA, later allocations must not exceed earlier ones;
  allocate the largest block first, then decreasing or equal sizes
- **Blocking behavior**: `tcgen05.alloc` is potentially blocking -- when TMEM is exhausted it
  blocks until space frees up; this can affect occupancy and scheduling, so watch out for
  resource contention with other CTAs
- **Granularity**: allocation is performed by a single warp, not all threads; the result address
  is written to shared memory and other threads read it from there
- **CTA Group mode**: in `.cta_group::2` mode both CTAs must have a warp participating in the
  allocation, and both CTAs must be launched and still active
- **Weak memory ordering**: the store performed by `tcgen05.alloc` is weakly ordered; synchronize
  (e.g., `__syncthreads()`) before reading the allocation result
- The optimal TMEM allocation plan depends on the MMA shape, precision, and pipeline depth;
  start from conservative tcgen05 kernel configurations

## Runtime Pitfalls

- **Non-power-of-two column request** — passing a count such as 96 to `tcgen05.alloc` violates the hardware constraint and the kernel aborts with cudaErrorLaunchFailure (719) or hangs. Fix/check: round every request up to the next allowed power of two (32, 64, 128, 256, 512) and budget the rounding in the plan.
- **Allocation order violation** — a later `tcgen05.alloc` that requests more columns than the previous one is undefined behavior and typically surfaces as a corrupt TMEM base address and cudaErrorIllegalAddress (700) from the following `tcgen05.ld/mma`. Fix/check: order allocations from largest to smallest, D accumulator first.
- **TMEM exhaustion deadlock** — requesting more than the 512-column budget leaves `tcgen05.alloc` blocking until space frees; if the kernel never deallocates, the launch hangs or ends in cudaErrorLaunchTimeout (702). Fix/check: sum all column counts including double buffers, deallocate every region, and issue `tcgen05.relinquish_alloc_permit` once allocation is done.
- **Stale TMEM base address after alloc** — threads reading `tmem_d_addr` from shared memory without a barrier after the allocating warp's store use an uninitialized address, sending `tcgen05.ld/mma` to the wrong TMEM location and corrupting results or raising cudaErrorMisalignedAddress (716). Fix/check: `__syncthreads()` after the alloc warp writes the shared result.
- **cta_group::2 without a paired CTA** — running the two-CTA allocation mode with a launch shape that does not provide the partner CTA makes allocation undefined or blocking; a cluster configuration that contradicts the compiled group mode yields cudaErrorInvalidConfiguration (9) or a hang. Fix/check: match `.cta_group::2` to a cluster of two resident CTAs and ensure both participate.
- **Deallocation count mismatch** — `tcgen05.dealloc` with a count different from the allocation frees the wrong number of columns, so later allocations in the same kernel or a following kernel block. Fix/check: deallocate in reverse order with the exact counts from the allocation plan.

## References

- PTX ISA §9.7.16.1 "Tensor Memory"
  (TMEM organization: 512 columns x 128 rows x 32 bits, 256 KB/CTA)
- PTX ISA §9.7.16.1.2 "Tensor Memory Allocation"
  (allocation unit: 32 columns; count must be a power of 2)
- PTX ISA §9.7.16.6 "Tensor Memory Allocation and Management Instructions"
  (syntax and semantics of `tcgen05.alloc`, `tcgen05.dealloc`,
  `tcgen05.relinquish_alloc_permit`)
- PTX ISA §9.7.16.2 "Matrix and Data Movement Shape"
  (MMA shapes vs. TMEM column counts, Table 41)
- PTX ISA §9.7.16.8 "Tensor Memory Data Movement Instructions"
  (in-TMEM operations such as `tcgen05.cp` and `tcgen05.shift`)
- CUTLASS 4.x: tcgen05 GEMM collective implementations
  (reference for TMEM allocation strategy and tile-size planning)
