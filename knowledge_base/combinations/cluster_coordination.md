# cluster_coordination

## Overview
- Members (in application order): cooperative_groups -> thread_block_cluster
- Target architecture: sm_90a, sm_100a, sm_103a, sm_110a, sm_120a, sm_121a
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
- Atom: SM90_64x128x8_F32TF32TF32_SS_TN (TF32, 64x128x8, SS_TN) when the coordinated cluster runs a GEMM mainloop.
- Load: make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, gTile, smem_layout) + tma_partition for the shared/multicast tile exchange.
- Skeleton: make_tiled_mma(atom) -> thr_mma.partition_A(sA) / partition_B(sB) -> partition_fragment_C -> cute::gemm on each block's local tile.
- Sync: cluster_sync() for cluster-wide phases; PipelineTmaAsync mbarrier phases gate the per-stage data handoff.
- Scope: this is the CuTe variant; the PTX description above remains the authoritative statement of the instruction semantics - do not mix the two.

## Code Example

Upstream reference: NVIDIA CUTLASS, commit `dc45f979ae336a235da1676b311f35efeb30149a` (BSD-3-Clause).

- `include/cute/arch/cluster_sm90.hpp` — `cluster_sync` (line 75) and `block_rank_in_cluster` (line 154).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cute/arch/cluster_sm90.hpp#L75
- `include/cutlass/cluster_launch.hpp` — `ClusterLauncher` (line 81) and `launch_kernel_on_cluster` (line 364).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/include/cutlass/cluster_launch.hpp#L81
- `examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu` — launches a `Shape<_4,_2,_1>` cluster (line 111).
  https://github.com/NVIDIA/cutlass/blob/dc45f979ae336a235da1676b311f35efeb30149a/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L111

This technique requires Hopper (sm_90+) hardware. The current deployment targets sm_86, which does not support it, so this document intentionally provides no local code example. The linked implementation is the reference for the full instruction, descriptor, and synchronization sequence.
