# NVIDIA L40S GPU

## Overview
- Architecture: Ada Lovelace (AD102), compute capability 8.9; compile target sm_89
- 142 SMs, 18,176 CUDA cores, 568 fourth-generation Tensor cores, 142 RT cores
- Dual-slot PCIe card; 350 W
- Release: announced 2023-08-08 at SIGGRAPH

## Key Specifications
- Memory: 48 GB GDDR6 with ECC, 384-bit, 864 GB/s
- L2 cache: 96 MB
- TDP: 350 W
- Interconnect: PCIe Gen4 x16, 64 GB/s; no NVLink and no MIG
- Display: 4x DisplayPort 1.4a

## Performance (TFLOPS)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 91.6 | - |
| TF32 Tensor Core | 183 | 366 |
| BF16 Tensor Core | 362.05 | 733 |
| FP16 Tensor Core | 362.05 | 733 |
| FP8 Tensor Core | 733 | 1,466 |
| INT8/INT4 (TOPS) | 733 | 1,466 |
| RT Core | 212 | - |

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
- FP64 throughput is not listed in the official L40S datasheet; omitted.

## Notes
- L40S is the higher-power L40 variant (350 W vs 300 W) with slightly higher
  clocks and tensor throughput; the memory subsystem is unchanged.
- It is positioned for LLM inference, fine-tuning, and graphics workloads.
- No NVLink and no MIG; vGPU is supported; FP8 and 2:4 sparsity are available.
- The official INT8/INT4 row combines both precisions; both use the same
  fourth-generation Tensor-core path.

## Source
- NVIDIA L40S GPU Datasheet
- NVIDIA SIGGRAPH 2023 L40S announcement (2023-08-08)
- NVIDIA Ada Lovelace GPU Architecture Whitepaper
- CUDA C++ Programming Guide Table 27 (sm_89)
