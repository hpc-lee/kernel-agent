# tma_async_copy

## Overview
- Target architecture: sm_90+ (Hopper's Tensor Memory Accelerator)
- Bottleneck type: memory bandwidth / instruction throughput (global<->shared copies consume thread instructions)

## Principle

`cp.async`, introduced on sm_80, enables asynchronous global->shared copies and frees up the
compute pipeline, but every thread still has to generate addresses and issue copy instructions.
For large tile copies, each thread does address arithmetic and issues multiple `cp.async`
instructions; address generation itself occupies instruction slots and registers.

The **Tensor Memory Accelerator (TMA)** introduced on sm_90 (Hopper) takes this further:
- TMA is an independent hardware engine dedicated to multi-dimensional tensor copies between
  global and shared memory
- **One instruction copies an entire tile**: a warp or CTA needs only a single
  `cp.async.bulk.tensor` instruction to trigger a whole multi-dimensional tile transfer, without
  per-thread instruction emission
- The hardware preloads a tensor descriptor (Tensor Map) containing dimensions, strides, data
  type, and swizzle mode; at runtime you only specify the coordinates
- Supports 1D-5D tensors, automatic padding, and automatic bank-conflict-free swizzle
- Supports both directions: global->shared and shared->global asynchronous copies
- Synchronizes with `mbarrier`, no `__syncthreads()` needed

Advantages of TMA over `cp.async`:
- Fewer address-generation instructions (threads no longer compute addresses)
- Fewer registers used (no intermediate pointers to keep)
- Supports more complex tile shapes (multi-dimensional, strided)
- Built-in swizzle modes eliminate shared memory bank conflicts

For bandwidth-bound kernels that already use `cp.async`, TMA can squeeze further efficiency out
of the copy path.

## Applicable Scenarios

- Target architecture is sm_90+ (Hopper / H100 and later)
- Shared memory tiling algorithms: GEMM, convolution, attention
- Currently using `cp.async` but address generation / instruction issue still costs
- Tile shapes are regular and expressible with multi-dimensional tensor descriptors
- Need complex strided/padded tile copies (tedious to do address math by hand)
- Pairs well with warp specialization: producer warps only issue TMA instructions, consumers compute

## Implementation Notes

1. **Confirm sm_90+**: compile with `-arch=sm_90` or higher
2. **Create the Tensor Map (host side)**:
   - Describe the tensor's dimensions, strides, and data type with a `CUtensorMap` /
     `cudaTensorMap_t`
   - Set the swizzle mode (32B / 64B / 128B) for a bank-conflict-free smem layout
   - Encode the descriptor with `cuTensorMapEncodeTiled` (driver API) or
     `cudaTensorMapEncodeTiled` (runtime API); the result is an opaque handle passed to the kernel
3. **TMA copy instruction**:
   - `cp.async.bulk.tensor` triggers the copy (e.g.,
     `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes`)
   - Only the target coordinates are specified (e.g., `[m_coord, k_coord]`); the hardware
     computes the addresses itself
   - One instruction moves the entire tile (up to thousands of bytes)
4. **Synchronization**:
   - Pairs with `mbarrier`; the TMA copy automatically arrives on the barrier when it completes
   - Use the `.mbarrier::complete_tx::bytes` completion mechanism instead of tracking each
     instruction manually
   - Consumers wait with `mbarrier.try_wait`
5. **Warp specialization**:
   - Split the CTA into producer warps (issue TMA loads) and consumer warps (compute)
   - Producers need very few instructions to start a large copy
   - This is the standard pattern for high-performance GEMM/attention on Hopper
6. **Multi-stage pipelining**: like `cp.async`, use a multi-stage pipeline to overlap loads and
   compute
7. **shared->global copies**: TMA also supports the store direction, useful for output tiles

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cute/arch/copy_sm90_tma.hpp` — `SM90_TMA_LOAD_2D` (line 103) emits the `cp.async.bulk.tensor.2d.shared::cluster` load; `SM90_TMA_LOAD_MULTICAST_2D` (line 655) is the cluster multicast variant.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/arch/copy_sm90_tma.hpp#L103
- `include/cute/atom/copy_traits_sm90_tma.hpp` — `TmaSwizzle` (line 51) and `to_CUtensorMapSwizzle` (line 1046) build the swizzled tensor map.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/atom/copy_traits_sm90_tma.hpp#L1046
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — the producer/consumer pipeline around these loads.
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu

This technique requires Hopper (sm_90+) hardware. The project's verified workers are sm_86 (A40), which do not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.

## Caveats

- **Architecture dependency**: TMA requires sm_90+; the code needs an architecture check and a
  fallback path
- **Tensor Map creation**: the descriptor is encoded on the host and passed to the device as an
  opaque object; it cannot be created dynamically on the device
- **Tile size limits**: TMA imposes per-dimension tile (box) size limits (e.g., 1D copies are
  capped at 256 bytes; 2D/3D have their own constraints); see the CUDA documentation
- **Swizzle mode**: TMA swizzle applies on the shared memory side only; the global side keeps
  the original layout. Loads and stores must use the same swizzle mode
- **mbarrier synchronization**: TMA is deeply tied to mbarrier; understand the mbarrier state
  machine. The `cuda::barrier` (libcu++) wrapper is recommended
- **Warp-specialization design complexity**: a full warp-specialized TMA kernel is complex
  (producer/consumer communication, mbarrier management, pipeline management).
  Study the PTX examples in the CUDA Programming Guide and validate the descriptor against a small reference copy
- **Compilation requirements**: needs PTX ISA 8.0+ (CUDA 12+)
- **Performance ceiling**: if DRAM bandwidth itself is the bottleneck, TMA does not increase the
  total bandwidth; it only removes instruction overhead from the copy path. Real bandwidth gains
  require reducing the data volume (compression, etc.)

## Runtime Pitfalls

- **No kernel image for the target GPU** — a cubin built only for sm_90 fails at launch on an older device with cudaErrorNoKernelImageForDevice (209). Fix/check: build a fallback path for the deployed `-arch` and gate the TMA kernel on a runtime compute-capability check.
- **Tensor map passed by host pointer** — dereferencing a host-side `CUtensorMap` address inside the kernel yields garbage coordinates or cudaErrorIllegalAddress (700), because the descriptor must live in kernel-visible memory. Fix/check: pass the `CUtensorMap` by value with `__grid_constant__` (or stage it in constant/global memory) and check `cuTensorMapEncodeTiled`'s return code.
- **Barrier transaction bytes never registered** — if the expected byte count is not set on the mbarrier before `cp.async.bulk.tensor`, the consumer's `mbarrier.try_wait` spins forever and the launch ends in cudaErrorLaunchTimeout (702) or a hang. Fix/check: have the elected thread issue `mbarrier.arrive.expect_tx` with the tile byte count before starting the copy.
- **Shared memory read before TMA completion** — consumers that skip the mbarrier wait or wait on the wrong stage/phase read partially written tiles and produce silently wrong results with no CUDA error. Fix/check: wait on the phase-tracked barrier for the exact stage and issue the async-proxy fence before consuming.
- **Box size outside TMA limits or smem capacity** — an oversized box makes `cuTensorMapEncodeTiled` fail host-side, and launching with that failed descriptor leads to cudaErrorIllegalAddress (700); a tile larger than the allocated shared buffer lets TMA write past it with the same symptom. Fix/check: validate per-dimension box limits and compare tile bytes against the actual (dynamic) shared memory allocation.

## References

- CUDA C++ Programming Guide §10.29 "Asynchronous Data Copies using the Tensor Memory
  Accelerator (TMA)"
- Hopper Tuning Guide: "Leveraging the Tensor Memory Accelerator"
- PTX ISA: `cp.async.bulk.tensor` instructions
- CUTLASS CuTe: `include/cute/arch/copy_sm90_tma.hpp`
- NVIDIA Developer Blog: "Hopper Architecture Whitepaper"
- `cuda::pipeline` and `cuda::barrier` (libcu++)
- Source anchor: CUDA C++ Programming Guide §10.29 "Asynchronous Data Copies using TMA". CUTLASS/CuTe implements the corresponding structure in `include/cute/arch/copy_sm90_tma.hpp`.
