# NVIDIA H100 GPU (PCIe 80GB / NVL 94GB)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM)
- H100 PCIe: 114 SMs, 14,592 FP32 cores, 456 fourth-generation Tensor cores
- H100 NVL: 94 GB HBM3 per GPU, dual-GPU PCIe card with NVLink bridge
- Form factor: PCIe
- Release: PCIe 2023; H100 NVL announced 2023-03-21
- Scope: PCIe form factor only. H100 SXM5 is out of scope; NVL is included as
  a PCIe-form-factor variant.

## Key Specifications
| | H100 PCIe | H100 NVL |
|---|---|---|
| Memory | 80 GB HBM2e | 94 GB HBM3 per GPU |
| Memory bandwidth | 2.0 TB/s | 3.9 TB/s |
| TDP | 350 W | 350-400 W |
| NVLink | 600 GB/s (2-way bridge) | 600 GB/s (bridge) |
| PCIe | Gen5 x16, 128 GB/s | Gen5 x16, 128 GB/s |

- L2 cache: 50 MB

## Performance (TFLOPS, tensor figures with sparsity)
| Precision | H100 PCIe | H100 NVL |
|---|---|---|
| FP64 | 25.6 | 30 |
| FP64 Tensor Core | 51.2 | 60 |
| FP32 | 51.2 | 60 |
| TF32 Tensor Core | 756 | 835 |
| BF16 Tensor Core | 1,513 | 1,671 |
| FP16 Tensor Core | 1,513 | 1,671 |
| FP8 Tensor Core | 3,026 | 3,341 |
| INT8 (TOPS) | 3,026 | 3,341 |

## Architecture Limits (CUDA Programming Guide Table 27, sm_90)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 228 KB per SM (227 KB per block)
- Max threads per SM: 2048; max blocks per SM: 32
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.8, sm_90)
- Per SM: 128 FP32 cores, 64 FP64 cores, 64 INT32 cores, 4 fourth-generation
  tensor cores (FP8 E4M3/E5M2 + Transformer Engine), 16 SFUs, 4 warp schedulers
- Unified L1/shared-memory data cache: 256 KB per SM
- Clock: PCIe 1620 / 1755 MHz; NVL lower than SXM

## Notes
- H100 NVL is a dual-GPU PCIe card; each GPU has 94 GB HBM3 and the two are
  linked by an NVLink bridge. It is a PCIe form factor, not SXM.
- The PCIe card has 114 SMs vs 132 on SXM5 and HBM2e at 2.0 TB/s vs HBM3 at
  3.35 TB/s; single-card performance is lower than SXM5.
- TMA, wgmma, clusters, and mbarrier are available; compile with `-arch=sm_90a`.

## Source
- NVIDIA H100 Tensor Core GPU Datasheet (PCIe / NVL table)
- NVIDIA GTC 2023 H100 NVL announcement (2023-03-21)
- NVIDIA Hopper Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_90)
