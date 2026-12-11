# wgmma_async

## Overview
- Target architecture: sm_90a
- Bottleneck type: compute throughput (warp-level MMA cannot saturate the Tensor Cores, or MMA latency blocks instruction issue)
- PTX scope: `wgmma.mma_async` is "Target ISA Notes: Requires sm_90a" and does not exist on sm_100a/103a; Blackwell datacenter uses tcgen05 (TMEM accumulators), and sm_120 (consumer Blackwell) has neither, so those targets fall back to `mma.sync`.

## Principle

`wgmma.mma_async` is the **warpgroup-level asynchronous matrix multiply-accumulate instruction**
introduced with sm_90a (Hopper). It raises Tensor Core operations from warp level (32 threads)
to warpgroup level (4 consecutive warps = 128 threads) and executes asynchronously:

1. **Warpgroup level**: 4 consecutive warps (128 threads total) cooperate on one MMA; the output
   tile grows from 16x16 (warp level) to 64xN (warpgroup level, N up to 256), so a single
   instruction does an order of magnitude more work
2. **Asynchronous execution**: the MMA runs in the **async proxy** and does not block the
   general instruction stream. The warpgroup can keep issuing loads, address computations, etc.
   while the MMA completes
3. **Grouped submission**: `wgmma.commit_group` commits a batch of wgmma operations as a group,
   and `wgmma.wait_group` waits for a specified group to complete, natively supporting ILP and
   pipelining

For `wgmma.mma_async`, matrix A can live in registers or shared memory; matrix B must be in
shared memory. The output D (accumulator) is in registers. Both dense and sparse (Sparse Tensor
Core) modes are supported, with precisions covering FP16, BF16, TF32, FP8 (e4m3/e5m2), INT8, etc.

## Applicable Scenarios

- High-performance GEMM / convolution on H100/H200 (sm_90a) and later
- Currently using warp-level `mma.sync` or `wmma.mma.sync` and want higher Tensor Core throughput
- Need large output tiles for better operand reuse
- Want to hide MMA latency by overlapping loads / address computation with asynchronous MMA
- Hopper GEMM kernels that use the GMMA path

## Implementation Notes

1. **The warpgroup concept**:
   - One warpgroup = 4 consecutive warps = 128 threads
   - warp-rank = (tid.x + tid.y * ntid.x + tid.z * ntid.x * ntid.y) / 32
   - warps whose warp-rank starts at a multiple of 4 form a warpgroup
2. **Choose the MMA shape**:
   - M is fixed at 64 (the warpgroup's output rows)
   - N: 8 ~ 256 in steps of 8 (FP16/BF16/TF32 dense, k=16/8)
   - K: 16 (FP16/BF16 dense), 8 (TF32 dense), 32 (FP8/INT8 dense),
     64 (FP8/INT8 sparse), etc.
3. **Asynchronous execution flow**:
   1. Load the A/B matrices into registers / shared memory
   2. `wgmma.fence` ensures shared memory writes are visible to the async proxy
   3. Issue multiple `wgmma.mma_async` instructions (several can be in flight)
   4. `wgmma.commit_group` commits the preceding wgmma operations as a group
   5. Continue with other work (e.g., loading the next tile)
   6. `wgmma.wait_group N` waits until all groups except the most recent N complete
4. **A matrix source**:
   - A in registers: low latency, high throughput, but many registers
   - A in shared memory: few registers, good for large K
   - Choose per register pressure and tile size
5. **Fence operations**:
   - `wgmma.fence`: generic -> async proxy memory visibility
   - `fence.proxy.async`: cross-proxy fence
   - There is an implicit generic-async proxy fence when the instruction completes

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- This technique itself applies only on sm_90a; the other rows show the equivalent primitive on that target, not a way to run this technique there.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

```cuda
// wgmma.mma_async inline-PTX example (sm_90a+, FP16, m64n128k16)
// one warpgroup (4 warps) completes a 64x128 D += A * B
// Note: conceptual example; a real implementation must fill registers per the
// fragment layouts in the PTX ISA
__device__ void wgmma_example(
    const half* __restrict__ smem_A,   // A in shared memory: 64x16
    const half* __restrict__ smem_B,   // B in shared memory: 16x128
    float* accumulator_regs            // D accumulator in registers
) {
    int warp_rank = (threadIdx.x + threadIdx.y * blockDim.x) / 32;
    int warp_in_group = warp_rank % 4;   // 0, 1, 2, 3
    int lane = threadIdx.x % 32;

    // === Issue the wgmma.mma_async instruction ===
    // Instruction format (simplified):
    //   wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 d, a-desc, b-desc,
    //     scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;
    //
    //   a-desc / b-desc are shared memory descriptors (address + stride + layout)
    //   d is the accumulator fragment in registers
    //   imm-trans-a / imm-trans-b encode whether A/B are transposed

    // A's shared memory descriptor (sketch)
    uint64_t a_desc = reinterpret_cast<uint64_t>(smem_A);
    // B's shared memory descriptor (sketch)
    uint64_t b_desc = reinterpret_cast<uint64_t>(smem_B);

    // Issue wgmma.mma_async (asynchronous; returns immediately)
    // A real instruction needs the correct descriptor format and register layout
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "%%d0, %%d2, %%d4, %%d6, 1.0, 1.0, 0, 0;"
        // d (accumulator), a-desc, b-desc, scale-d, imm-scale-a,
        // imm-scale-b, imm-trans-a, imm-trans-b
        : /* outputs */
        : /* inputs: d registers, a/b descriptors */
        : "memory"
    );

    // === Commit the group ===
    asm volatile("wgmma.commit_group.sync.aligned;");

    // === While waiting, do other work (e.g., load the next tile) ===
    // ... load next tile ...

    // === Wait for the group to complete ===
    // wait_group 0 = wait for all committed groups
    asm volatile("wgmma.wait_group.sync.aligned 0;");
}

// multi-stage in-flight wgmma pipeline sketch
__device__ void wgmma_pipeline() {
    // Issue group 1
    //   wgmma.mma_async ... (tile k=0)
    //   wgmma.commit_group (group 0)
    // Issue group 2
    //   wgmma.mma_async ... (tile k=1)
    //   wgmma.commit_group (group 1)
    // Issue group 3
    //   wgmma.mma_async ... (tile k=2)
    //   wgmma.commit_group (group 2)
    // Wait for group 0 to finish (i.e., everything except the most recent 2 groups)
    //   wgmma.wait_group 2;
    // group 0's accumulator / buffers can now be reused
}
```

## Caveats

- **Architecture requirement**: `wgmma.mma_async` needs sm_90a+ (H100/H200); compile with
  `-arch=sm_90a`
- **Warpgroup alignment**: the 4 participating warps must be consecutive and the warp-rank must
  start at a multiple of 4; the CTA size must keep warpgroups intact (usually 128 or 256 threads)
- **Complex A/B layouts**: wgmma's shared memory matrix layouts (swizzle patterns) differ from
  warp-level MMA; organize data strictly per the layout figures in the PTX ISA
- **Async proxy fence**: shared memory writes must be visible to the async proxy before issuing
  wgmma, otherwise stale data may be read. `wgmma.fence` and `fence.proxy.async` are key
- **Completion order**: wgmma instructions within a group complete in an unspecified order;
  `wait_group` only guarantees group-granularity completion
- **Register pressure**: warpgroup-level accumulators consume many registers (e.g.,
  m64n256k16.f32 holds N/2 = 128 FP32 registers per thread, counting 128 threads per warpgroup),
  which can hurt occupancy
- Use a tested GMMA tile abstraction instead of hand-writing wgmma

## Runtime Pitfalls

- **Wrong architecture target** — building the wgmma path for `sm_90` instead of `sm_90a` fails at compile time; loading an sm_90a-only cubin on a non-`a` device fails the launch with cudaErrorNoDevice (100). Fix/check: compile with `-arch=sm_90a` and dispatch by runtime capability.
- **Misaligned warpgroup** — a block size that is not a multiple of the warpgroup size, or warps whose warp-rank does not start at a multiple of four, make `wgmma.sync.aligned` execute with a partial warpgroup and hang or abort with cudaErrorLaunchFailure (719). Fix/check: keep 128/256-thread blocks and derive warpgroup membership from linear warp-rank.
- **Missing async-proxy fence** — writing shared memory and immediately issuing wgmma without `wgmma.fence` lets the async proxy read stale operands, producing silently wrong accumulators. Fix/check: fence after the shared-memory writes and before the first wgmma of the group.
- **Consuming before `wait_group`** — reading the accumulator registers or overwriting the operand buffer before `wgmma.wait_group` guarantees completion races the async MMA and corrupts results. Fix/check: insert `wait_group N` before any dependent read or buffer reuse, with N sized to the pipeline depth.
- **Malformed shared-memory descriptor** — a hand-built descriptor with the wrong stride, swizzle, or leading dimension makes wgmma read the wrong addresses, yielding wrong results or cudaErrorIllegalAddress (700). Fix/check: build descriptors with a tested helper and validate against a small reference MMA.
- **Accumulator register overflow** — a large `m64n256` accumulator holds many FP32 registers per thread; when the requested register count cannot be met the launch fails with cudaErrorLaunchOutOfResources (701) or the kernel spills heavily. Fix/check: size the N tile to the register budget and check `-Xptxas -v`.
