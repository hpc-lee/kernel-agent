# GPU Hardware Information Index

Each file contains the complete hardware specification for one GPU model:
datasheet-level performance figures, per-SM architecture details, and the
architecture limits from the CUDA Programming Guide Table 27. The optimizer
agent selects the matching file by the target GPU and injects it into prompts.

| GPU | Compute Capability | SMs | Key notes |
|---|---|---|---|
| [A40](a40.md) | sm_86 | 84 | 48GB GDDR6 696GB/s, no NVLink, no FP8 |
| [A100](a100.md) | sm_80 | 108 | 40/80GB HBM2e up to 2,039GB/s, 40MB L2 |
| [A800](a800.md) | sm_80 | 108 | China variant: NVLink reduced to 400GB/s, memory unchanged |
| [H100](h100.md) | sm_90a | 132 | 80GB HBM3 3.35TB/s, 50MB L2, TMA/wgmma |
| [H200](h200.md) | sm_90a | 132 | 141GB HBM3e 4.8TB/s, same compute as H100 |
| [H800](h800.md) | sm_90a | 132 | China variant: memory ~1.6TB/s and NVLink 400GB/s (halved) |
| [B100](b100.md) | sm_100a | ~148* | 192GB HBM3e 8TB/s, tcgen05; SM count not officially disclosed |
| [B200](b200.md) | sm_100a | ~148* | 192GB HBM3e 8TB/s, 1000W; SM count not officially disclosed |

Notes:
- "*~148" = unofficial third-party consensus for the GB100 die (verified: NVIDIA does not
  disclose SM counts on official Blackwell product pages). Safe to use as an approximation
  for wave/grid-size calculations; do not treat as exact.
- Official sources archived in /data/lihl/cuda_docs/whitepapers/ (datasheets,
  Ampere/Hopper whitepapers, Blackwell Architecture Technical Brief).
