# NVIDIA H20 GPU (SXM5)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM)
- Form factor: SXM5 (8-GPU HGX board)
- Release: not published (NVIDIA has no public H20 launch date)
- China-market variant; NVIDIA has not published a public H20 datasheet

## Key Specifications (official OEM source)
- Memory: 96 GB HBM3 per GPU
- TDP: 500 W per GPU (SXM5)
- GPU configuration: 8x NVIDIA HGX H20 per Dell PowerEdge XE9680, fully
  NVLink-interconnected

## What is intentionally not included
- NVIDIA has not published official H20 SM count, memory bandwidth, L2 size, or
  TFLOPS figures. Those numbers are omitted rather than filled from third-party
  estimates.
- The PCIe H20 variant is not included because no official NVIDIA or major
  server-vendor specification was found.

## Architecture Facts (Hopper)
- Hopper SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fourth-generation
  Tensor cores, 16 SFUs, and 4 warp schedulers (generic GH100 architecture; not
  an H20-specific performance claim).
- Hopper features include TMA (cp.async.bulk), wgmma.mma_async, thread-block
  clusters, mbarrier-based synchronization, and the FP8 Transformer Engine.
- Compile with `-arch=sm_90a` for the architecture-specific instructions.

## Source
- Dell PowerEdge XE9680 Spec Sheet / Technical Guide (official OEM source:
  8x NVIDIA HGX H20 96GB 500W SXM5, fully NVLink-interconnected)
- NVIDIA Hopper Architecture Whitepaper (architecture and instruction features)
- CUDA C++ Programming Guide Table 27 (sm_90 architecture limits)
