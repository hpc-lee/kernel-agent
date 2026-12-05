# NVIDIA RTX PRO 6000 Blackwell GPU

## Overview
- Architecture: Blackwell (GB202), sm_120
- 188 SMs, 24,064 CUDA cores, 752 fifth-generation Tensor cores, 188 fourth-generation
  RT cores
- Professional PCIe card; Workstation Edition (600 W), Max-Q (300 W), and
  Server Edition (400-600 W configurable); launched 2025

## Key Specifications
- Memory: 96 GB GDDR7 with ECC, 512-bit
- Memory bandwidth: 1,792 GB/s (Workstation Edition); the Server Edition lists
  about 1,597 GB/s
- L2 cache: 128 MB (reported; GB202 full-die configuration)
- TDP: 600 W (Workstation Edition); 300 W (Max-Q); 400-600 W configurable
  (Server Edition)
- Interconnect: PCIe Gen5 x16; no NVLink
- MIG: up to 4x 24 GB, 2x 48 GB, or 1x 96 GB (reported)
- Display: 4x DisplayPort 2.1b (Workstation Edition)

## Performance (TFLOPS, rounded/reported)
| Precision | Dense | With sparsity |
|---|---|---|
| FP32 | 125 | - |
| FP64 | ~1.97 | - |
| TF32 Tensor Core | 117 | 234 |
| BF16 Tensor Core | 500 | 1,000 |
| FP16 Tensor Core | 500 | 1,000 |
| FP8 Tensor Core | 1,000 | 2,000 |
| FP4 Tensor Core | 2,000 | 4,000 |
| INT8 (TOPS) | 1,000 | 2,000 |
| RT Core | 380 | - |

NVIDIA's headline figure is 4,000 AI TOPS (FP4 with sparsity). The dense/sparse
tensor figures above are derived from that headline and the usual per-precision
ratios; the Server Edition is clocked slightly lower (120 TFLOPS FP32,
~1,597 GB/s).

## Architecture Limits (CUDA Programming Guide Table 27, sm_120)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1536; max blocks per SM: 24; max warps per SM: 48
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Blackwell, sm_120)
- 188 SMs (188 of 192 GB202 SMs active); per SM: 128 FP32 cores, 64 INT32 cores,
  2 FP64 cores (1/64 of the FP32 rate), 4 fifth-generation Tensor cores,
  1 fourth-generation RT core, 16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 128 KB per SM
- L2 cache: 128 MB (reported)
- Clock: 1590 MHz base / 2617 MHz boost

## Notes
- Professional Blackwell card: ECC GDDR7, MIG, vGPU/workstation drivers, and
  RTX PRO Sync support; there is no NVLink.
- It uses the GB202 die with 188/192 SMs enabled and a 96 GB frame buffer, so it
  sits above the GeForce RTX 5090 in capacity and below the data-center B200/B300
  in scale-out fabric.
- Compute capability 12.0 (`sm_120`); this is the consumer/professional Blackwell
  target, distinct from the data-center `sm_100a`/`sm_103a` parts. Compile with
  `-arch=sm_120`.
- The Workstation Edition uses a single 12V-2x6 (PCIe CEM5) connector and a
  600 W TBP; the Max-Q and Server editions trade clocks/power for density.
- Verify the actual SM count, memory size, and clocks at runtime; several figures
  above are partner/third-party data.

## Source
- NVIDIA RTX PRO 6000 Blackwell Workstation Edition product page
- NVIDIA RTX PRO 6000 Blackwell Server Edition product page
- NVIDIA Blackwell GPU Architecture documentation
- CUDA C++ Programming Guide Table 27 (sm_120)
