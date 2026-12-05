# NVIDIA H200 GPU (NVL 141GB, PCIe)

## Overview
- Architecture: Hopper (GH100), compute capability 9.0; compile target sm_90a
  (covers baseline sm_90 and adds wgmma/setmaxnreg/DSMEM)
- H200 NVL: 141 GB HBM3e per GPU, PCIe card with NVLink bridge
- Form factor: PCIe (NVL)
- Release: announced/released 2024-11
- Scope: PCIe/NVL only. H200 SXM5 is out of scope.

## Key Specifications
- Memory: 141 GB HBM3e, 4.8 TB/s
- L2 cache: 50 MB
- TDP: up to 600 W (NVL)
- Interconnect: PCIe Gen5 x16, 128 GB/s; NVLink 900 GB/s (2- or 4-way bridge)

## Performance (TFLOPS, tensor figures with sparsity)
| Precision | H200 NVL |
|---|---|
| FP64 | 30 |
| FP64 Tensor Core | 60 |
| FP32 | 60 |
| TF32 Tensor Core | 835 |
| BF16 Tensor Core | 1,671 |
| FP16 Tensor Core | 1,671 |
| FP8 Tensor Core | 3,341 |
| INT8 (TOPS) | 3,341 |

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
- Clock: lower than H200 SXM due to the 600 W PCIe power envelope

## Notes
- H200 NVL keeps the 141 GB HBM3e capacity and 4.8 TB/s bandwidth of SXM, but
  lower clocks/power reduce peak compute (FP32 60 vs 67 TFLOPS).
- NVL uses NVLink bridges (2- or 4-way) rather than an SXM/HGX fabric.
- Compile with `-arch=sm_90a` for wgmma/setmaxnreg/DSMEM.

## Source
- NVIDIA H200 Tensor Core GPU Datasheet (NVL)
- NVIDIA H200 NVL announcement (2024-11)
- CUDA C++ Programming Guide Table 27 (sm_90)
