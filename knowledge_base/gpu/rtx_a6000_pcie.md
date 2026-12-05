# NVIDIA RTX A6000 GPU

## Overview
- Architecture: Ampere (GA102), compute capability 8.6; compile target sm_86
- 84 SMs, 10,752 CUDA cores, 336 third-generation Tensor cores, 84 RT cores
- Dual-slot PCIe card
- Release: announced 2020-10-05 at GTC; availability December 2020

## Key Specifications
- Memory: 48 GB GDDR6 with ECC, 384-bit, 768 GB/s
- L2 cache: 6 MB
- TDP: 300 W
- Interconnect: PCIe Gen4 x16, 64 GB/s; NVLink 112.5 GB/s (2-way)
- Display: 4x DisplayPort 1.4a

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 38.7 | - |
| FP64 | 1.2 | - |
| TF32 Tensor Core | 77.4 | 154.8 |
| BF16 Tensor Core | 154.8 | 309.7 |
| FP16 Tensor Core | 154.8 | 309.7 |
| INT8 (TOPS) | 309.7 | 619.4 |
| INT4 (TOPS) | 619.4 | 1,238.8 |
| RT Core | 75.6 | - |

## Architecture Limits (CUDA Programming Guide Table 27, sm_86)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1536; max blocks per SM: 16; max warps per SM: 48
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Ampere whitepaper, sm_86)
- 84 SMs (full GA102); per SM: 128 FP32 cores, 64 INT32 cores, 4 FP64 cores,
  4 third-generation Tensor cores, 1 RT core, 16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 128 KB per SM
- L2 cache: 6 MB
- Clock: up to 1.8 GHz boost

## Notes
- Professional workstation card: ECC GDDR6, vGPU profiles up to 48 GB, and
  Quadro Sync II support; no MIG.
- Two RTX A6000 cards can be bridged with NVLink (112.5 GB/s) for 96 GB of
  combined memory; there is no SXM multi-GPU fabric.
- Same GA102 compute class as A10/RTX 3090 but with the full 84-SM die,
  ECC memory, and 48 GB capacity.
- Supports `cp.async`, TF32/BF16, and 2:4 sparsity; no FP8.

## Source
- NVIDIA RTX A6000 Datasheet
- NVIDIA GTC 2020 RTX A6000 announcement (2020-10-05)
- NVIDIA Ampere Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_86)
