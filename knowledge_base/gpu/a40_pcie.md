# NVIDIA A40 GPU

## Overview
- Architecture: Ampere (GA102), compute capability 8.6; compile target sm_86
- 84 SMs, 10,752 FP32 cores, 336 third-generation Tensor cores, 84 RT cores
- Form factor: PCIe dual-slot
- Release: announced 2020-10-05 at GTC; A40 availability Q1 2021

## Key Specifications
- Memory: 48 GB GDDR6 with ECC, 696 GB/s bandwidth
- L2 cache: 6 MB
- TDP: 300 W
- PCIe Gen4 x16: 64 GB/s
- NVLink: 112.5 GB/s bidirectional (2-way low-profile bridge)

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 37.4 | - |
| FP64 | 1.2 | - |
| TF32 Tensor Core | 74.8 | 149.6 |
| FP16 Tensor Core | 149.7 | 299.4 |
| BF16 Tensor Core | 149.7 | 299.4 |
| INT8 (TOPS) | 297.3 | 598.6 |
| INT4 (TOPS) | 598.7 | 1,197.4 |
| RT Core | 73.1 | - |

## Architecture Limits (CUDA Programming Guide Table 27, sm_86)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block, above 48 KB needs dynamic opt-in)
- Max threads per SM: 1536; max blocks per SM: 16
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (CUDA Guide §20.7, sm_86)
- Per SM: 128 FP32 cores, 64 INT32 cores, 4 third-generation tensor cores, 1 RT core, 16 SFUs, 4 warp schedulers
- FP64 runs at 1:32 of the FP32 rate on A40 (1.2 TFLOPS)
- Unified L1/shared-memory data cache: 128 KB per SM (configurable carveout)
- Constant cache per SM: 8 KB working set (64 KB total constant memory)

## Notes
- A40 does have NVLink: a 2-way low-profile bridge at 112.5 GB/s bidirectional.
- Same SM generation (sm_86) as RTX 3090/RTX A6000; no FP8 support (FP8 starts at sm_89).
- cp.async (sm_80+) available for global-to-shared asynchronous copies.

## Source
- NVIDIA A40 datasheet / product brief (compute, memory, NVLink, power)
- NVIDIA A40 product page (NVLink 112.5 GB/s, PCIe Gen4, 300 W)
- NVIDIA GTC 2020 A40 announcement (2020-10-05)
- CUDA C++ Programming Guide Table 27 (sm_86)
