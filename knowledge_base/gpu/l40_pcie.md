# NVIDIA L40 GPU

## Overview
- Architecture: Ada Lovelace (AD102), compute capability 8.9; compile target sm_89
- 142 SMs, 18,176 CUDA cores, 568 fourth-generation Tensor cores, 142 RT cores
- Dual-slot PCIe card; 300 W
- Release: announced 2022-09-20 at GTC; availability December 2022

## Key Specifications
- Memory: 48 GB GDDR6 with ECC, 384-bit, 864 GB/s
- L2 cache: 96 MB
- TDP: 300 W
- Interconnect: PCIe Gen4 x16, 64 GB/s; no NVLink and no MIG
- Display: 4x DisplayPort 1.4a

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 90.5 | - |
| TF32 Tensor Core | 90.5 | 181 |
| BF16 Tensor Core | 181 | 362 |
| FP16 Tensor Core | 181 | 362 |
| FP8 Tensor Core | 362 | 724 |
| INT8 (TOPS) | 362 | 724 |
| INT4 (TOPS) | 724 | 1,448 |
| RT Core | 209 | - |

## Architecture Limits (CUDA Programming Guide Table 27, sm_89)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1536; max blocks per SM: 24; max warps per SM: 48
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Ada Lovelace whitepaper, sm_89)
- 142 SMs; per SM: 128 FP32 cores, 64 INT32 cores, 4 fourth-generation Tensor
  cores, 1 RT core, 16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 128 KB per SM
- L2 cache: 96 MB
- FP64 throughput is not listed in the official L40 datasheet; omitted.

## Notes
- L40 is a data-center graphics/compute card (Omniverse, rendering, inference)
  with the full AD102 die and 48 GB of GDDR6.
- No NVLink and no MIG; vGPU is supported.
- FP8 and 2:4 structured sparsity are available on sm_89.
- The 48 GB frame buffer and 864 GB/s bandwidth make it suitable for
  memory-bound inference, but its vector/tensor throughput is below Hopper.

## Source
- NVIDIA L40 GPU Datasheet
- NVIDIA GTC 2022 L40 announcement (2022-09-20)
- NVIDIA Ada Lovelace GPU Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_89)
