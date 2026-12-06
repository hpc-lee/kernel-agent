# wgmma_async

## Overview
- Target architecture: sm_90a+ (Hopper H100/H200 and later, warpgroup-level asynchronous MMA)
- Bottleneck type: compute throughput (warp-level MMA cannot saturate the Tensor Cores, or MMA latency blocks instruction issue)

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

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cute/arch/mma_sm90_gmma.hpp` — the first `wgmma.mma_async` instruction is at line 158; the file holds the full shape and dtype matrix.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/arch/mma_sm90_gmma.hpp#L158
- `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp` — the warp-specialized `GemmUniversal` specialization that drives the instruction (line 65).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp#L65
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — the end-to-end warp-specialized mainloop.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu

This technique requires the sm_90a target (Hopper). The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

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

## References

- PTX ISA §9.7.15.5 "Asynchronous Warpgroup Level Matrix Multiply-Accumulate Operation using
  wgmma.mma_async instruction"
  (wgmma.mma_async details, shape matrix, fragment layouts)
- PTX ISA §9.7.15.4 "Async Proxy"
  (the async proxy model and fence semantics)
- PTX ISA §9.7.15.1 "Warpgroup"
  (warpgroup definition and warp-rank computation)
- CUTLASS: `include/cute/arch/mma_sm90_gmma.hpp`
  (CuTe wrappers for sm_90 GMMA (wgmma))
- CUTLASS: `include/cutlass/gemm/collective/builders/sm90_common.inl`
  (sm_90 GEMM collective builders, including wgmma shape configuration)
