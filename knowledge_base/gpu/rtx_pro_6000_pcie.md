# NVIDIA RTX PRO 6000 Blackwell GPU (PCIe)

## Overview
- Architecture: Blackwell (GB202), compute capability 12.0; compile target
  sm_120
- 24,064 CUDA cores, 752 fifth-generation Tensor cores, 188 fourth-generation
  RT cores
- Form factor: PCIe (Workstation Edition, Max-Q, Server Edition)
- Release: announced 2025-03-18 at GTC

## Key Specifications (official NVIDIA product page)
- Memory: 96 GB GDDR7 with ECC, 512-bit
- Memory bandwidth: 1,792 GB/s (Workstation Edition); Server Edition lists
  about 1,597 GB/s
- TDP: 600 W (Workstation Edition); 300 W (Max-Q); 400-600 W configurable
  (Server Edition)
- Interconnect: PCIe Gen5 x16; no NVLink
- Display: 4x DisplayPort 2.1b (Workstation Edition)

## Performance (official headline)
- FP32: 125 TFLOPS
- FP4 Tensor Core: 4,000 AI TOPS (sparse)
- RT Core: 380 TFLOPS

Other per-precision dense/sparse TFLOPS figures are not taken from the official
product page and are intentionally omitted.

## Architecture Limits (CUDA Programming Guide Table 27, sm_120)
- Registers per SM: 64 K (255 per thread)
- Shared memory: 100 KB per SM (99 KB per block; above 48 KB requires dynamic
  shared-memory opt-in)
- Max threads per SM: 1536; max blocks per SM: 24; max warps per SM: 48
- Warp size: 32; max 1024 threads per block
- Constant memory: 64 KB

## SM Architecture Details (Blackwell, sm_120)
- Per SM: 128 FP32 cores, 64 INT32 cores, 4 fifth-generation Tensor cores,
  1 fourth-generation RT core, 16 SFUs, and 4 warp schedulers
- Unified L1/shared-memory data cache: 128 KB per SM
- L2 size: not stated in the official product page; omitted

## Notes
- Professional Blackwell card: ECC GDDR7, MIG, vGPU/workstation drivers, and
  RTX PRO Sync support; there is no NVLink.
- Compute capability 12.0 (`sm_120`); compile with `-arch=sm_120`.
- The Workstation Edition uses a 600 W TBP; the Max-Q and Server editions trade
  clocks/power for density.
- SM count is not asserted here: the 24,064 CUDA-core figure is official, but
  the per-SM count would be a derived value.

## Source
- NVIDIA RTX PRO 6000 Blackwell Workstation Edition product page
- NVIDIA RTX PRO 6000 Blackwell Server Edition product page
- CUDA C++ Programming Guide Table 27 (sm_120)
