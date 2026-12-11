# cluster_coordination

## Overview
- Members (in application order): cooperative_groups -> thread_block_cluster
- Target architecture: sm_90+
- Bottleneck type: insufficient parallelism (single-CTA work cannot fill the GPU; cluster cooperation is required)

## Principle
`thread_block_cluster` provides the hardware substrate: blocks launched with `__cluster_dims__` (or the cluster launch attribute) are guaranteed co-resident on one GPC, giving the cluster Distributed Shared Memory (DSMEM) — every block can address the shared memory of every other block in the cluster — and cluster-scope synchronization. `cooperative_groups` provides the programming interface for that substrate: the two member documents cross-reference each other — thread_block_cluster.md's Implementation Notes say to "use cluster-level barriers or `cluster_group.sync()` (Cooperative Groups)", and cooperative_groups.md lists `cluster_group` (sm_90+) as one of its group abstractions, with the caveat that it "is only supported on sm_90+ and requires enabling Thread Block Clusters". The handoff between the members is the `cluster_group` handle: `cg::cluster_group cluster = cg::this_cluster()` names the co-scheduled blocks, `cluster.sync()` replaces per-block `__syncthreads()` chains with one cluster-wide barrier, and `cluster.map_shared_rank(...)` / `cluster.map_shared_rank_*` translate a peer block's rank into a pointer into its DSMEM so blocks can exchange halo data without a global-memory round trip. The combination's purpose is coordination where single-block parallelism is insufficient: grid-wide phases (e.g., iterative solvers) that would need kernel relaunches or cooperative launches with grid sync instead complete inside one cluster-resident kernel.

Cluster primitives include cluster launch, `cluster_sync`, and shared-memory rank mapping; cluster-aware scheduling assigns output tiles per cluster.

## Applicable Scenarios
- an sm_90+ kernel whose per-CTA work is too small to fill the SMs
- CTAs must share distributed shared memory or multicast TMA loads
- the grid can be launched as clusters without exceeding the cluster-size limit
- the algorithm needs inter-CTA synchronization

## Implementation Notes

### CuTe mapping
The call sequence is the same on every architecture; only the atom and the load primitive change. Read the row that matches the compile target - this section is not tied to one GPU.

| Target | Constructible atom (tf32 / fp16) | Load |
| --- | --- | --- |
| sm_80 / sm_86 / sm_89 | SM80_16x8x8_F32TF32TF32F32_TN / SM80_16x8x16_F32F16F16F32_TN | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread, then wait for the pipeline's remaining stages |
| sm_90a | SM90_64x128x8_F32TF32TF32_SS_TN{} / SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{} | SM90_TMA_LOAD{} — bulk tensor load with a per-stage mbarrier |
| sm_100a (CUTLASS 3.8+) | SM100_MMA_TF32_SS<float, float, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} / SM100_MMA_F16BF16_SS<half_t, half_t, float, 128, 128, UMMA::Major::K, UMMA::Major::K>{} | SM100_TMA_2SM_LOAD |
| sm_120 (CUTLASS 4.x) | SM120_16x8x32_TN<float_e2m1_t, float_e2m1_t, float>{} | SM80_CP_ASYNC_CACHEALWAYS<uint128_t>{} — bulk async copy of 16B per thread |

- Sync: cluster_sync() for cluster-wide phases; cluster launch requires the attribute at launch time; the atom choice is unchanged.
- On every row: build the TiledMMA from the atom, form per-thread shared-memory views (partition_A / partition_B), size the register accumulator with partition_C, then issue the multiply-accumulate through CuTe's gemm.
- If the target has no tensor-core path at all, keep the scalar/vectorized form described above; do not force an atom onto it.
- Scope: this is the CuTe variant; the PTX description above remains authoritative for instruction semantics - do not mix the two.

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cute/arch/cluster_sm90.hpp` — `cluster_sync` (line 75) and `block_rank_in_cluster` (line 154).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/arch/cluster_sm90.hpp#L75
- `include/cutlass/cluster_launch.hpp` — `ClusterLauncher` (line 81) and `launch_kernel_on_cluster` (line 364).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/cluster_launch.hpp#L81
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — launches a `Shape<_4,_2,_1>` cluster (line 111).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L111

This technique requires Hopper (sm_90+) hardware. The current deployment targets sm_86, which does not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.
