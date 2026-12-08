# broadcast_optimization

## Overview
- Target architecture: all (mechanisms differ slightly by architecture)
- Applicable SM: all
- Bottleneck type: shared memory bandwidth / latency (shared memory bank conflicts)

## Principle

When all threads in a warp access the **same address** in shared memory, the GPU hardware performs a
**broadcast**: the value is read once and broadcast to every thread in the warp. In this case there is
**no bank conflict**, because only one bank access is needed.

However, threads accessing **different addresses in the same bank** do conflict.
The core idea of broadcast optimization: **identify or restructure the access pattern so that shareable
values are read through the broadcast path instead of being accessed independently by each thread**.

Typical scenarios:
- **Vector x scalar**: the scalar is read from shared memory and distributed through registers (naturally broadcast)
- **Converting column accesses to row accesses**: extract the common factor of column accesses and broadcast it
- **Reduction-style operations**: use warp shuffles instead of shared memory reads/writes to avoid bank conflicts
- **Reading a common row/column of a 2D array**: load the common row into registers and share it within the warp

## Applicable Scenarios

- Multiple threads in a warp access the same shared memory address (or addresses that can be transformed into the same address)
- Reduction operations (sum, max, min, etc.) that use shared memory heavily for intermediate exchange
- Kernels with a "one value used by many threads" pattern, such as weight sharing in convolution, scalar scaling in attention, etc.
- NCU currently shows high shared bank conflicts, and analysis shows the conflicts come from many threads reading near the same address

## Implementation Notes

1. **Identify broadcastable accesses**: check whether the shared addresses accessed by threads in a warp are identical,
   or can be restructured into the same address plus a register offset
2. **Use warp shuffles instead of shared memory exchange**:
   - Use warp-level instructions such as `__shfl_xor_sync` / `__reduce_add_sync` for full-warp reductions
   - Use shared memory only across warps, where conflicts are greatly reduced
3. **Read the shared value into a register and broadcast**:
   - One thread reads shared memory, then broadcasts to the rest of the warp via `__shfl_sync`
   - This costs only 1 shared read + 1 shuffle instead of 32 conflicting reads
4. **Broadcast a scalar to a vector**: use `__shfl_sync(mask, val, src_lane)` to broadcast one lane's value to the whole warp

## Code Example

```cuda
// Example 1: replace a shared memory reduction with warp shuffles to eliminate bank conflicts

__device__ __forceinline__ float warp_reduce_sum(float val) {
    unsigned int mask = 0xffffffff;
    // ldmatrix (sm_75+) and mma.sync (sm_80+) are more advanced warp-level
    // instructions, but shuffle is generally applicable
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    return val;
}

// Block-level reduction: reduce within warps first, store each warp's result in shared,
// then the last warp reduces again
__global__ void block_reduce_no_conflict(float* out, const float* in, int N) {
    __shared__ float smem[32];  // at most 32 warps; no conflict (each warp writes a distinct location)

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += in[i];
    }

    // Intra-warp reduction (shuffle; no shared access, no bank conflict)
    sum = warp_reduce_sum(sum);

    // Lane 0 of each warp writes to shared memory (only one thread writes each location, no conflict)
    if (lane_id == 0) {
        smem[warp_id] = sum;
    }
    __syncthreads();

    // The last warp performs the final reduction (reading from shared)
    // Only one warp accesses shared memory; even if there are conflicts, there are only 32 elements
    int num_warps = blockDim.x / 32;
    sum = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
    sum = warp_reduce_sum(sum);

    if (tid == 0) {
        *out = sum;
    }
}

// Example 2: broadcast a single shared value to the whole warp
__device__ __forceinline__ float shared_broadcast(float* smem, int addr, int src_lane) {
    unsigned int mask = 0xffffffff;
    float val = 0.0f;
    // Only src_lane reads shared memory (1 access, no conflict)
    if ((threadIdx.x & 31) == src_lane) {
        val = smem[addr];
    }
    // Broadcast to all threads in the warp via shuffle
    return __shfl_sync(mask, val, src_lane);
}
```

## Caveats

- Broadcast only applies when all threads read the **same address**; near-identical addresses do not count
- Distinguish **bank conflicts** from **redundant reads within a warp** — the latter wastes bandwidth even without conflicts;
  broadcast optimization addresses both
- Warp shuffles have register overhead (values move between registers), but are usually much faster than shared memory
- `__shfl_sync` requires an explicit mask; make sure all participating threads are active
- Cross-warp broadcast still needs shared memory, but it can be designed so each warp accesses it only once
- **There is no broadcast mechanism on the write side**: multiple threads writing the same address creates a race condition
  and requires atomics or another synchronization mechanism

## Runtime Pitfalls

- **Broadcast assumed for similar but different addresses** — lanes read neighboring shared addresses that still hit one bank, so the rewrite returns one lane's value and outputs are wrong (or the conflict metric does not move). Fix/check: verify exact address equality across the warp before replacing reads with a shuffle.
- **Shuffle inside a partial-warp guard** — calling __shfl_sync under `if (idx < N)` names lanes that have exited, giving undefined values or a hang. Fix/check: keep the warp converged through the shuffle with neutral values for inactive lanes.
- **Wrong source lane** — passing a global thread index or an unclamped lane to __shfl_sync selects a different lane (the index is taken modulo the warp size), so the broadcast value is silently wrong. Fix/check: compute src_lane as threadIdx.x & 31 after the mask check and test several sources.
- **Cross-warp broadcast without a barrier** — a warp reads and broadcasts a scalar another warp wrote without a __syncthreads in between, so it propagates a stale or zero value. Fix/check: place a block barrier between the single writer and the broadcast read.
- **Write-side broadcast race** — having many threads store the same scalar to one shared address instead of electing one writer creates an unordered race, so the observed value is nondeterministic. Fix/check: elect one writer per address and synchronize before readers, or use atomics for accumulation.
- **Shuffle overhead where hardware already broadcasts** — replacing a uniform shared read with one read plus a shuffle adds instructions and register pressure and slows the kernel. Fix/check: profile conflict and instruction metrics before rewriting uniform accesses.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Shared Memory) (broadcast mechanism)
- CUDA C++ Programming Guide §10.22 "Warp Shuffle Functions"
- NVIDIA Developer Blog: "Faster Parallel Reductions on Kepler"
- CUDA Samples: `6_Advanced/reduction` (multi-stage reduction optimization example)
- Source anchor: CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses".
