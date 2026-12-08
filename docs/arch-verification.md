# Architecture whitelist verification

Source: PTX ISA 9.5 `Target ISA Notes`, checked 2026-12-08. Each row below
quotes the official requirement and gives the whitelist used in the
knowledge base's single `Target architecture:` line.

**This table is the sole basis for the whitelists. Changing a whitelist
requires updating this file.**

| Capability | Official requirement | Whitelist |
| --- | --- | --- |
| `wgmma.mma_async` | "Requires sm_90a" | `sm_90a` |
| `tcgen05.mma` / `tcgen05.alloc` | "Supported on following architectures: sm_100a sm_101a (Renamed to sm_110a …) And … family-specific: sm_100f / sm_101f / sm_110f" | `sm_100a, sm_103a, sm_110a` (sm_103a follows the same family rule; no sm_120a/121a) |
| `cp.async.bulk.tensor` (TMA body) | "Requires sm_90 or higher" | `sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a` |
| `cp.async.bulk…multicast::cluster` | ".multicast::cluster qualifier advised to be used with .target sm_90a or sm_100f or sm_100a or sm_103f or sm_103a or sm_110f or sm_110a" (no sm_120a) | `sm_90a, sm_100a, sm_103a, sm_110a` |
| `setmaxnreg` | "Supported on …: sm_90a sm_100a sm_101a (Renamed to sm_110a …) sm_120a And … family-specific: sm_100f / sm_101f / sm_110f / sm_120f" | `sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a` |
| `cp.async` | "Requires sm_80 or higher" | `sm_80` 起（本表全 9 档，写作 `all`） |
| `mapa` / thread block cluster | "Requires sm_90 or higher" | `sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a` |
| `griddepcontrol` (PDL) | "Requires sm_90 or higher" | `sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a` |
| `elect.sync` | "Requires sm_90 or higher" | `sm_90a` 起 |
| `mbarrier.init` | "Requires sm_80 or higher. Qualifier .layout requires sm_90 or higher" | `sm_80` 起（全部） |
| `createpolicy` (L2 persistence) | "Requires sm_80 or higher" | `sm_80` 起（全部） |
| `ld.global.nc` | "Requires sm_32 or higher" | 全部（下限低于 sm_80） |

The `Target architecture:` value is either `all` or a comma-separated SM
whitelist from the set `sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_103a,
sm_110a, sm_120a, sm_121a`. Filtering is strict membership: no `+` floors,
no architecture-family inference, and no prose in the value.
