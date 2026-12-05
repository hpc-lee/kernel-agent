# NVIDIA H800 GPU (PCIe 80GB)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM); China-market variant
- H800 PCIe: 80 GB card with reduced clocks and FP64 relative to SXM5
- Form factor: PCIe
- Release: 2023-03 (NVIDIA confirmed at GTC 2023)
- Scope: PCIe 80 GB only. The SXM5 variant is out of scope.

## Key Specifications
- Memory: 80 GB HBM2e, 2.0 TB/s
- L2 cache: 50 MB
- TDP: 350 W (PCIe)
- Interconnect: PCIe Gen5 x16, 128 GB/s; 2-way NVLink bridge, 400 GB/s

## Performance (TFLOPS; tensor figures with sparsity)
| Precision | PCIe |
|---|---|
| FP64 | 0.8 |
| FP64 Tensor Core | 0.8 |
| FP32 | 51 |
| TF32 Tensor Core | 756 |
| BF16 Tensor Core | 1,513 |
| FP16 Tensor Core | 1,513 |
| FP8 Tensor Core | 3,026 |
| INT8 (TOPS) | 3,026 |

## Architecture Limits (CUDA Programming Guide Table 27, sm_90)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 228 KB per SM (227 KB per block)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.8, sm_90)
- Per SM: 128 FP32 cores, 64 INT32 cores, 4 fourth-generation tensor cores
  (FP8 E4M3/E5M2 + Transformer Engine), 16 SFUs, 4 warp schedulers; FP64 is
  restricted to 0.8 TFLOPS on the PCIe card
- Unified L1/shared-memory data cache: 256 KB per SM
- Clock: lower than the SXM5 card (see Lenovo product guide)

## Notes
- H800 PCIe uses HBM2e at 2.0 TB/s, not the SXM5 card's HBM3 at 3.35 TB/s.
- The PCIe card has lower FP32/tensor throughput than SXM5 (see table) and a
  350 W TDP.
- FP64 is restricted to 0.8 TFLOPS; avoid FP64-heavy kernels.
- Compile with `-arch=sm_90a` for architecture-specific instructions.

## Source
- Lenovo ThinkSystem H800 PCIe Gen5 Product Guide LP1814 (official OEM source:
  FP64 0.8 TFLOPS, HBM2e 2.0 TB/s, 350 W)
- NVIDIA H800 datasheet (SXM5, for architecture comparison)
- NVIDIA GTC 2023 H800 confirmation (2023-03)
- CUDA C++ Programming Guide Table 27 (sm_90)
