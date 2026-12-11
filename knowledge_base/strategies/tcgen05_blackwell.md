# tcgen05_blackwell

## Overview
- Target architecture: sm_100*, sm_103*, sm_110*
- Bottleneck type: compute throughput (the wgmma mode of 4th-generation Tensor Cores cannot saturate Blackwell peak throughput)
- PTX scope: `tcgen05.mma` / `tcgen05.alloc` target sm_100a, sm_101a and sm_103a (plus the family-specific sm_100f / sm_101f / sm_110f), **not sm_120a**; sm_120 (consumer Blackwell) cannot use tcgen05 and falls back to `mma.sync`.

## Principle

Blackwell datacenter (sm_100a / sm_101a / sm_103a) introduces the 5th-generation Tensor Core (tcgen05), a major upgrade of the
NVIDIA Tensor Core architecture. Compared with the previous generations (Hopper wgmma mode),
tcgen05 brings the following key changes:

1. **Tensor Memory (TMEM)**: a dedicated on-chip memory of 512 columns x 128 rows (32 bits per
   cell) = 256 KB per CTA. The accumulator D is TMEM-resident; A may come from TMEM or shared
   memory and B from shared memory, which greatly reduces register pressure and shared memory
   bandwidth demand
2. **tcgen05.mma instruction**: CTA-level or CTA-pair-level MMA instructions with larger output
   tiles (up to 256xN); a single instruction performs far more work than wgmma
3. **More precision formats**: in addition to FP16/BF16/TF32/FP8/INT8, it adds f8f6f4 (mixed FP8
   precision), mxf8f6f4 (microscaling format with scale vectors), mxf4 (4-bit floating point), etc.
4. **CTA Group mode**: supports 2-CTA groups (two CTAs in a cluster cooperating on one MMA),
   with output tiles up to 256xN, further improving operand reuse
5. **Sparse support**: 2:4 structured sparsity is available for multiple precisions, doubling the
   theoretical throughput again

TMEM is the core innovation of tcgen05: it is storage dedicated to the Tensor Core with extremely
high bandwidth, and the data layout is optimized directly by the hardware. Programs move data
between registers and TMEM with the `tcgen05.ld` / `tcgen05.st` instructions and perform matrix
multiplication with `tcgen05.mma`.

## Applicable Scenarios

- Peak-performance GEMM / convolution / attention on B100/B200/B300 (sm_100a / sm_101a / sm_103a)
- Deep learning training / inference that demands extreme FP8 / FP16 throughput
- Existing Hopper wgmma kernels that want to move to Blackwell-specific optimizations
- Kernels where register pressure limits large-tile MMA (TMEM replaces registers for the accumulator)
- Reference behavior: production Blackwell tcgen05 GEMM kernels

## Implementation Notes

1. **Understand the tcgen05 architecture levels**:
   - TMEM: 256 KB / CTA, 512 columns x 128 rows x 32 bits
   - MMA operands: A can come from TMEM or shared memory, B comes from shared memory,
     and the result (accumulator D) is written to TMEM
   - Granularity: CTA-level (1 CTA) or CTA-pair-level (2-CTA cluster); each tcgen05.mma is
     issued by a single thread
2. **Choose the MMA shape and precision** (single-CTA dense examples):
   - FP16: 64/128 x N x 16, N = 8..256 (step 8)
   - TF32: 64/128 x N x 8, N = 8..256
   - FP8 (f8f6f4): 64/128 x N x 32, N = 8..256
   - MXFP8 (mxf8f6f4): 128 x N x 32, with block scaling
   - INT8: 64/128 x N x 32
   - CTA Group mode: M doubles (128/256 x N)
3. **TMEM allocation and management**:
   - Allocation unit: 32 columns; the number of allocated columns must be a power of 2
   - Use the TMEM allocation management instructions (`tcgen05.alloc` / `tcgen05.dealloc`)
   - Allocation is performed by a single warp
4. **Data movement**:
   - `tcgen05.ld`: TMEM -> registers (destination register list first; multiple shapes: 32x32b, 16x64b, 16x128b, 16x256b, 16x32bx2)
   - `tcgen05.st`: registers -> TMEM (destination TMEM address first)
   - `tcgen05.cp`, `tcgen05.shift`, etc. for in-TMEM data operations
5. **MMA execution flow**:
   1. Move A/B matrices from global -> shared -> TMEM
   2. Allocate TMEM space for A, B, and D (accumulator)
   3. Execute `tcgen05.mma` (one instruction completes a huge MMA tile)
   4. Move results from TMEM back to registers/shared/global
6. **Modes with `.ws` (warpgroup-shared)**:
   - The accumulator is shared within the warpgroup's TMEM
   - Suitable for tiles with smaller M (32/64) x large N (64/128/256)

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- This technique itself applies only on sm_100a; the other rows show the equivalent primitive on that target, not a way to run this technique there.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// Conceptual tcgen05.mma example (sm_100a+)
// Note: tcgen05 instructions must be issued via inline PTX
// The following shows the high-level flow; real usage must follow the TMEM
// layouts in the PTX ISA.

// === TMEM allocation ===
// Executed by a single warp: allocate nCols columns of TMEM
//   tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [dst], nCols;
//   dst: a shared memory address; on success the TMEM base address is stored there
//   nCols: number of columns (must be a multiple of 32 and a power of 2)
// The instruction blocks until the allocation succeeds.

// === Reading results back from TMEM ===
//   tcgen05.ld.sync.aligned.32x32b.x32.b32 {r0, ...}, [tmem_addr];
//   Load TMEM data into registers (destination is the register list FIRST)
//   tmem_addr: 32-bit TMEM address (bits 31-16 lane index, bits 15-0 column index)

// === Executing tcgen05.mma ===
// Single CTA, FP16, 64x128x16, accumulator in TMEM:
//   tcgen05.mma.cta_group::1.kind::f16 [d_tmem], a_desc, b_desc, idesc, p;
//   d_tmem: TMEM address of the D (accumulator) matrix
//   a_desc / b_desc: matrix descriptors describing A (TMEM or shared) and B (shared)
//   idesc: instruction descriptor encoding the MxNxK shape and scale configuration
//   D is both input and output (accumulation)

// === Storing data into TMEM ===
//   tcgen05.st.sync.aligned.32x32b.x32.b32 [tmem_addr], {r0, ...};
//   Store registers into TMEM (destination TMEM address comes FIRST)

__device__ void tcgen05_gemm_conceptual() {
    // 1. TMEM allocation (executed by warp 0)
    //    Allocate TMEM columns for the A, B, and D matrices
    //    A: M rows x K columns -> requires K/... TMEM columns
    //    D: M rows x N columns -> requires N TMEM columns (32 bits per column cell)

    // 2. Data loading
    //    global -> shared -> TMEM (via tcgen05.ld)
    //    Each lane holds a slice of the data, packed per the tcgen05 ld/st vector formats

    // 3. tcgen05.mma execution
    //    One instruction completes a 64x128x16 FP16 MMA
    //    The accumulator stays in TMEM and keeps accumulating over the next K iterations

    // 4. Reading results back
    //    TMEM -> registers -> shared -> global
    //    (via tcgen05.st from TMEM into registers)
}

// High-level structure (conceptual):
//   a mainloop that issues the tcgen05 MMA op named for the tile shape,
//   SM100_MMA_F8F6F4_SS<float_e4m3_t, float_e4m3_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{},   // CUTLASS 3.8+ tcgen05 MMA op (fp8/fp6/fp4, single-SM, shared-shared)
//   over the accumulated TMEM tile.
```

## Caveats

- **Architecture-specific**: tcgen05 is only supported on sm_100a / sm_101a / sm_103a (Blackwell); it cannot
  run on older architectures
- **TMEM is a scarce resource**: 256 KB / CTA; the TMEM allocation for A/B/D must be planned
  carefully (see the tmem_allocation_tuning strategy)
- **CTA Group mode**: 2-CTA MMA requires thread block cluster support; the cluster launch must
  be configured
- **Opaque TMEM layout**: `tcgen05.ld` / `tcgen05.st` have many shapes (32x32b, 16x64b,
  16x128b, 16x256b, 16x32bx2, etc.); register data must be packed according to the specific
  vector format
- **Address format**: TMEM addresses are 32-bit (upper 16 bits = lane index, lower 16 bits =
  column index), unlike ordinary memory addresses
- **Fence and synchronization**: visibility between TMEM and shared/global requires the
  correct fence operations (analogous to the async-proxy fences used with wgmma)
- Hand-writing TMEM management and `tcgen05.mma` is extremely complex; start from a tested
  tcgen05 kernel skeleton and change one parameter at a time

## Runtime Pitfalls

- **Invalid TMEM allocation size** — `tcgen05.alloc` requires a column count that is a power of two and a multiple of 32; any other nCols is undefined and typically traps the kernel with cudaErrorLaunchFailure (719). Fix/check: round the request up to the allocation unit and keep A/B/D within the available 512 columns.
- **Allocation never satisfied** — requesting more TMEM than remains after another live allocation (or skipping `tcgen05.dealloc`) leaves the allocating warp blocked until the kernel times out with cudaErrorLaunchTimeout (702), and later CTAs on that SM cannot allocate. Fix/check: bound the total per-CTA allocation and deallocate before the CTA exits.
- **Reading TMEM before the MMA completes** — `tcgen05.mma` is asynchronous, so `tcgen05.ld` without the commit/wait on the MMA's mbarrier reads stale or partially accumulated TMEM and the result is wrong. Fix/check: wait on the completion mbarrier and issue the correct proxy fence before any `tcgen05.ld`/`tcgen05.st`.
- **CTA-pair MMA without a cluster** — issuing `tcgen05.mma` with `cta_group::2` from a kernel launched with cluster dims (1,1,1) has no peer CTA, so it traps with cudaErrorLaunchFailure (719) or the launch is rejected with cudaErrorInvalidValue (1). Fix/check: launch with clusterDim.x = 2 and use matching shared-memory descriptors.
- **ld/st shape mismatch or divergence** — `tcgen05.ld`/`tcgen05.st` must be issued by all 32 lanes with a vector shape (32x32b, 16x64b, 16x128b, 16x256b, 16x32bx2) matching the packed register count; a wrong shape or divergent call leaves registers and TMEM undefined and yields garbage accumulators. Fix/check: follow the PTX shape table and keep the issuing warp converged.
- **Wrong TMEM address arithmetic** — treating a TMEM address as a normal pointer and adding byte offsets instead of using bits 31-16 as lane index and 15-0 as column index addresses the wrong cells and corrupts the accumulator. Fix/check: build addresses with the documented lane/column encoding and validate one tile against a reference.
