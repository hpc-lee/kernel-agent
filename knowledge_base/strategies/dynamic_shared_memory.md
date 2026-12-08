# dynamic_shared_memory

## Overview
- Target architecture: all
- Bottleneck type: occupancy / flexibility (shared memory size determined at runtime)

## Principle

CUDA offers two ways to allocate shared memory: **static** (`__shared__ type arr[N];`, size fixed at
compile time) and **dynamic** (`extern __shared__ type arr[];`, size specified in bytes through the
third launch parameter). Dynamic shared memory lets the same kernel use different smem sizes on
different launches, so an algorithm can adapt its tile size to the input size and hardware capability
at runtime, without compiling a separate kernel variant for every configuration.

Dynamic smem is also a **prerequisite for using more than 48 KB of shared memory** — architecture-specific
large shared memory (e.g., 164 KB/SM on sm_80, 228 KB/SM on sm_90) can only be used through dynamic
allocation plus the `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in (see dynamic_smem_opt_in).
Multiple dynamic arrays can be laid out in the same dynamic smem region using pointer offsets.

## Applicable Scenarios

- The tile size or smem requirement varies with the input parameters and must be decided at runtime
- More than 48 KB of shared memory is needed (dynamic allocation is mandatory)
- The same kernel must run on multiple GPU architectures and adjust its smem usage to each one
- The algorithm uses several smem segments/arrays whose layout must be managed manually

## Implementation Notes

1. Declare in the kernel: `extern __shared__ float smem[];` (no size; any element type)
2. Pass the size at launch: `kernel<<<grid, block, smem_bytes, stream>>>(...);`
3. For multiple arrays, compute the offsets manually (watch alignment):
   - `float* sA = smem;`
   - `float* sB = smem + offset_B;` (offset_B must be aligned to the element type)
4. Combine with `dynamic_smem_opt_in`: beyond 48 KB you must call
   `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`
5. Query device properties at runtime and size smem according to the architecture's capability
6. For templated kernels, use `cudaFuncGetAttributes(&attr, kernel)` and read
`attr.sharedSizeBytes` (the static smem usage — a struct FIELD, not an enum; the singular
`cudaFuncGetAttribute` does not exist), then subtract it from the per-block budget when
sizing the dynamic part

## Code Example

```cuda
// Dynamic shared memory kernel: tiled matrix multiply, tile size decided at runtime
__global__ void tiled_matmul_dyn(float* C, const float* A, const float* B,
                                 int M, int N, int K, int tile_m, int tile_n, int tile_k) {
    // Dynamic shared memory: one large buffer, partitioned manually
    extern __shared__ float smem[];

    float* sA = smem;                            // tile_m * tile_k
    float* sB = smem + tile_m * tile_k;          // tile_k * tile_n

    int row = blockIdx.y * tile_m + threadIdx.y;
    int col = blockIdx.x * tile_n + threadIdx.x;

    float acc = 0.0f;
    for (int k = 0; k < K; k += tile_k) {
        // Load the sA tile
        if (threadIdx.y < tile_m && threadIdx.x < tile_k) {
            int a_row = blockIdx.y * tile_m + threadIdx.y;
            int a_col = k + threadIdx.x;
            sA[threadIdx.y * tile_k + threadIdx.x] =
                (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;
        }
        // Load the sB tile
        if (threadIdx.y < tile_k && threadIdx.x < tile_n) {
            int b_row = k + threadIdx.y;
            int b_col = blockIdx.x * tile_n + threadIdx.x;
            sB[threadIdx.y * tile_n + threadIdx.x] =
                (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;
        }
        __syncthreads();

        // Compute
        for (int i = 0; i < tile_k; i++) {
            acc += sA[threadIdx.y * tile_k + i] * sB[i * tile_n + threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = acc;
}

// Host side: decide the tile and smem sizes according to the architecture capability
// Note: the example uses 32x32x16 tiles so that the block fits the 1024-thread limit;
// production kernels use register tiling so larger tiles fit in fewer threads.
void launch_tiled_matmul(float* C_d, const float* A_d, const float* B_d,
                         int M, int N, int K) {
    int tile_m = 32, tile_n = 32, tile_k = 16;
    size_t smem_size = (tile_m * tile_k + tile_k * tile_n) * sizeof(float);

    // If >48KB is needed: opt-in is mandatory (see dynamic_smem_opt_in)
    cudaFuncSetAttribute(tiled_matmul_dyn,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_size);

    dim3 block(tile_n, tile_m);  // 32x32 = 1024 threads (the per-block limit)
    dim3 grid((N + tile_n - 1) / tile_n, (M + tile_m - 1) / tile_m);
    tiled_matmul_dyn<<<grid, block, smem_size>>>(
        C_d, A_d, B_d, M, N, K, tile_m, tile_n, tile_k);
}
```

## Caveats

- Dynamic shared memory beyond 48 KB requires an explicit opt-in (see `dynamic_smem_opt_in`),
  otherwise the launch fails
- When laying out multiple arrays manually, watch alignment: each array's start offset must be a
  multiple of its element size (4 bytes for float, 16 bytes for float4, etc.)
- The dynamic smem size is fixed at launch; it cannot grow inside the kernel
- With C++ templates, keep in mind that dynamic smem has no compile-time size: any construct that
  needs a compile-time size (e.g., a template non-type parameter used to size a static `__shared__`
  array) must use static shared memory instead
- `cudaFuncSetAttribute` is a per-kernel attribute: one call applies to all subsequent launches of
  that kernel

## Runtime Pitfalls

- **Launch omits the shared-memory size argument** — `kernel<<<grid, block>>>` leaves the dynamic allocation at zero bytes, so the first write into the region corrupts memory or raises `cudaErrorIllegalAddress` (700). Fix/check: always pass the computed byte count as the third launch parameter and assert it matches the layout.
- **Element count passed where bytes are expected** — passing the number of floats instead of `count * sizeof(float)` under-allocates the region, and the overflow silently corrupts the adjacent array or faults. Fix/check: centralize the size computation in one helper that returns `size_t` bytes and use it for both the launch and the pointer offsets.
- **Array offsets not aligned to the element type** — placing a `float4` segment at an offset that is a multiple of the scalar size but not the vector size makes every vector access misaligned and raises `cudaErrorMisalignedAddress` (716). Fix/check: round each segment's start offset up to the alignment of its element type.
- **Block dimensions exceed the per-block thread limit** — deriving the block as `(tile_n, tile_m)` works only while the product stays within the hardware limit; a larger runtime tile makes the launch fail with `cudaErrorInvalidConfiguration` (9). Fix/check: cap the block product at the device limit and grow tiles with register tiling instead of threads.
- **Opt-in missing above the default per-block limit** — launching with a dynamic size above the default limit without `cudaFuncSetAttribute` fails with `cudaErrorInvalidValue` (1). Fix/check: call `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` before the first launch and check its return.
- **Static smem not subtracted from the dynamic budget** — a kernel that also declares static `__shared__` arrays adds both allocations, so a dynamic request sized to the whole maximum overflows the per-block limit and fails the launch. Fix/check: query `cudaFuncGetAttributes(&attr, kernel)` and read the struct field
`attr.sharedSizeBytes` (there is no `cudaFuncGetAttribute` singular and no
`cudaFuncAttributeSharedSizeBytes` enum), then size the dynamic part as the maximum minus
the static bytes.

## References

- CUDA C++ Programming Guide §6.2.4 "Shared Memory" (dynamic shared memory declaration)
- CUDA C++ Programming Guide §20.7.3 "Shared Memory" (Compute Capability 8.x dynamic smem >48KB)
- CUDA C++ Programming Guide §20.8.3 "Shared Memory" (Compute Capability 9.0)
- CUDA Runtime API: `cudaFuncSetAttribute` / `cudaFuncAttributeMaxDynamicSharedMemorySize`
- Source anchor: CUDA C++ Programming Guide §6.2.4 "Shared Memory".
