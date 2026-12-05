# GPU Hardware Information Index

Each file contains the hardware specification for one GPU model: datasheet-level
performance figures, per-SM architecture details, and the architecture limits from
the CUDA Programming Guide Table 27. The optimizer agent selects the matching file
by the target GPU and injects it into prompts.

The file stem is the `GPU_MODEL` value (for example `a40`), and the
**Compute Capability** column is the corresponding `GPU_SM` (for example `sm_86`).
That pairing is the contract used by the shared-service preflight: when the runner
script leaves `GPU_MODEL`/`GPU_SM` empty, the service-reported card model is mapped
through this table; when the script supplies them, the supplied values are used.
RTX file stems use underscores (`rtx_a6000`); the preflight normalizes a reported
name such as `NVIDIA RTX A6000` to that stem.

Scope: only GPUs with at least **48 GB of per-GPU memory**, used for training or
LLM inference. Both SXM and PCIe variants are retained for cards that have them,
so the docs can be matched to the actual target. Data-center coverage: A100/A800
80 GB (SXM4 and PCIe), A40 (48 GB), L40/L40S (48 GB), H100/H200/H800/H20,
B100/B200/B300. RTX coverage: RTX A6000 (48 GB), RTX 6000 Ada (48 GB), RTX PRO
6000 (96 GB). Excluded: A100/A800 40 GB variants, V100/T4/A30/A10/A16/A2/L4,
RTX cards below 48 GB, GH200/GB200/GB300 superchips, mobile/laptop GPUs, and
non-RTX GTX parts.

| GPU | Compute Capability | SMs | Key notes |
|---|---|---|---|
| [A100](a100.md) | sm_80 | 108 | 80GB HBM2e: 2,039GB/s SXM4, 1,935GB/s PCIe; 40GB excluded; 40MB L2 |
| [A800](a800.md) | sm_80 | 108 | 80GB HBM2e: 2,039GB/s SXM4, 1,935GB/s PCIe; NVLink 400GB/s |
| [A40](a40.md) | sm_86 | 84 | 48GB GDDR6 696GB/s, NVLink 112.5GB/s, no FP8 |
| [RTX A6000](rtx_a6000.md) | sm_86 | 84 | 48GB GDDR6 ECC 768GB/s, 300W; NVLink 112.5GB/s |
| [L40](l40.md) | sm_89 | 142 | 48GB GDDR6 864GB/s, 300W; FP8; graphics + compute |
| [L40S](l40s.md) | sm_89 | 142 | 48GB GDDR6 864GB/s, 350W; FP8; higher clocks than L40 |
| [RTX 6000 Ada](rtx_6000_ada.md) | sm_89 | 142 | 48GB GDDR6 ECC 960GB/s, 300W; FP8; no NVLink |
| [H100](h100.md) | sm_90a | 132 SXM / 114 PCIe | 80GB HBM3 3.35TB/s, 50MB L2, TMA/wgmma; NVL 94GB |
| [H200](h200.md) | sm_90a | 132 | 141GB HBM3e 4.8TB/s, same compute class as H100 |
| [H800](h800.md) | sm_90a | 132 | China variant: 80GB HBM3 3.35TB/s; NVLink 400GB/s; FP64 cut |
| [H20](h20.md) | sm_90a | not published | China variant: 96GB HBM3, 500W SXM5 (Dell XE9680); no official SM/bandwidth/TFLOPS |
| [B100](b100.md) | sm_100a | not disclosed | 192GB HBM3e 8TB/s, 700W, tcgen05 |
| [B200](b200.md) | sm_100a | 148 (third-party) | 192GB HBM3e 8TB/s, 1000W, tcgen05 |
| [B300](b300.md) | sm_103a | up to 160 (reported) | Blackwell Ultra: 288GB HBM3E 8TB/s, up to 1,400W; FP4/FP8 |
| [RTX PRO 6000](rtx_pro_6000.md) | sm_120 | 188 | 96GB GDDR7 ECC 1,792GB/s, 600W; FP4/FP8; MIG; no NVLink |

Notes:
- The 48 GB rule is **per-GPU memory**. A16 is excluded despite 64 GB total
  because each of its four devices has only 16 GB. V100 (max 32 GB), T4 (16 GB),
  A30/A10 (24 GB), A2 (16 GB), and L4 (24 GB) were removed.
- A100/A800 40 GB variants are excluded; only the 80 GB SXM4 and PCIe variants
  are retained. The performance tables are common to both 80 GB form factors.
- Both SXM and PCIe information is retained. For **single-GPU operator
  optimization**, NVLink scale-out is irrelevant; the performance-relevant
  differences are SM count, clocks/power, memory bandwidth, and memory capacity:
  A100/A800 SXM4 vs PCIe 80 GB have the same 108 SMs and architecture, but PCIe
  has 1,935 vs 2,039 GB/s and a lower TDP; H100/H800 SXM has 132 SMs vs 114 on
  PCIe and HBM3 3.35 TB/s vs HBM2e 2.0 TB/s; H200 SXM vs NVL both have 141 GB,
  4.8 TB/s, and 132 SMs, with NVL at lower clocks/power. A40/L40/L40S/RTX are
  PCIe-only and have no SXM counterpart.
- Data-center target set: A100/A800 80 GB (SXM4 + PCIe), A40, L40, L40S, H100,
  H200, H800, H20, B100, B200, B300. GH200/GB200/GB300 superchips and superpods
  are excluded.
- H100 covers SXM5, NVL, and PCIe; H200 covers NVL; B300 covers HGX B300 NVL8 /
  GB300 variants.
- RTX selection: only 48 GB+ professional cards. RTX A6000 and RTX 6000 Ada have
  no MIG; the A6000 has 2-way NVLink (112.5 GB/s); RTX 6000 Ada and RTX PRO 6000
  have no NVLink; RTX PRO 6000 supports MIG.
- B100/B200 SM counts are not published by NVIDIA; 148 for B200 is a third-party
  consensus (2 dies x 74). Query `cudaDeviceProp.multiProcessorCount` at runtime.
- H20 has no public NVIDIA datasheet. Only Dell's official PowerEdge XE9680
  specification is used (96GB HBM3, 500W SXM5, fully NVLink-interconnected); H20
  SM count, bandwidth, L2, and TFLOPS are intentionally omitted. The PCIe H20
  variant is not included because no official NVIDIA or major-server-vendor
  specification was found.
- B300's official Blackwell Ultra datasheet values (279GB HBM3E/GPU, 20 PFLOPS
  FP4 sparse) are the only B300 figures that should remain after the source
  cleanup; other B300 values currently in the draft are pending removal.
- B300 is compute capability 10.3 (`sm_103a`); B200 is 10.0 (`sm_100a`).
  `sm_100` SASS runs on `sm_103` via minor-version forward compatibility, not the
  reverse. RTX PRO 6000 is compute capability 12.0 (`sm_120`).
- B200 bandwidth: NVIDIA HGX/DGX documents quote 8 TB/s; the Blackwell Technical
  Brief Table 3 lists 7.7 TB/s for the same 192 GB HBM3e part.
- Official sources archived in /data/lihl/cuda_docs/whitepapers/ (A100/A40/H100/H200
  datasheets, Ampere/Hopper/Blackwell whitepapers, Blackwell Ultra datasheet).
