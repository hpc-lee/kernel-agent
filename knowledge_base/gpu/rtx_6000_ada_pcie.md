# NVIDIA RTX 6000 Ada Generation GPU

## Overview
- Architecture: Ada Lovelace (AD102), compute capability 8.9; compile target sm_89
- 142 SMs, 18,176 CUDA cores, 568 fourth-generation Tensor cores, 142 RT cores
- Dual-slot PCIe card
- Release: announced 2022-09-20 at GTC; released December 2022

## Key Specifications
- Memory: 48 GB GDDR6 with ECC, 384-bit, 960 GB/s
- L2 cache: 96 MB
- TDP: 300 W
- Interconnect: PCIe Gen4 x16, 64 GB/s; no NVLink
- Display: 4x DisplayPort 1.4a

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 91.1 | - |
| FP64 | 1.42 | - |
| TF32 Tensor Core | 182.2 | 364.4 |
| BF16 Tensor Core | 364.4 | 728.9 |
| FP16 Tensor Core | 364.4 | 728.9 |
| FP8 Tensor Core | 728.9 | 1,457.8 |
| INT8/INT4 (TOPS) | 728.9 | 1,457.8 |
| RT Core | 210.6 | - |

## Architecture Limits (CUDA Programming Guide Table 27, sm_89)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1536; max blocks per SM: 24; max warps per SM: 48
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Ada Lovelace whitepaper, sm_89)
- 142 SMs (full AD102-class die); per SM: 128 FP32 cores, 64 INT32 cores,
  2 FP64 cores (1/64 of the FP32 rate), 4 fourth-generation Tensor cores,
  1 RT core, 16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 128 KB per SM
- L2 cache: 96 MB
- Clock: 915 MHz base / ~2.5 GHz boost

## Notes
- Professional workstation card: ECC GDDR6, vGPU profiles, and Quadro Sync II
  support; no MIG and no NVLink.
- The full AD102 die and 48 GB frame buffer make it suitable for
  memory-bound inference/fine-tuning; tensor throughput is in the same class as
  L40S but with professional drivers and ECC.
- FP8 and 2:4 structured sparsity are available on sm_89.
- The official AI figure is 1,457.8 TOPS (FP8 with sparsity); dense is half.

## Source
- NVIDIA RTX 6000 Ada Generation Datasheet
- NVIDIA GTC 2022 RTX 6000 Ada announcement (2022-09-20)
- NVIDIA Ada Lovelace GPU Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_89)
