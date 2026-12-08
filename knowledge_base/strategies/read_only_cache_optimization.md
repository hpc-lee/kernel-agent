# read_only_cache_optimization

## Overview
- Target architecture: sm_35+ (Kepler and later, for the read-only cache path; the `__ldg`
- Applicable SM: all
- Bottleneck type: memory bandwidth / L1 cache efficiency

## Principle

Besides the general-purpose L1/L2 data caches, the GPU has a separate **read-only data cache**,
sometimes described as a variant of the texture cache / constant cache. This cache was designed
for texture sampling, but on Kepler and later architectures ordinary global memory reads can
also use this path.

Characteristics of the read-only cache:
- **No write pollution**: reads routed through the read-only path are not invalidated by
  store operations, and written data never evicts read-only data (on pre-Volta architectures
  it is a physically separate cache; from Volta on it shares the unified L1/TEX cache but the
  read-only path still avoids pollution from stores)
- **Dedicated to read-only data**: only used to load data that is never modified
- **Friendly to non-consecutive access**: the texture cache was originally designed for 2D
  spatial locality and is more efficient than the general-purpose L1 for irregular read-only access
- **Bandwidth advantage**: on some architectures the read-only cache path has independent
  bandwidth and does not contend with store operations

Ways to trigger the read-only cache path:
1. **`const T* __restrict__` pointers** (recommended): the compiler automatically uses the
   read-only cache
2. **The `__ldg(&ptr[i])` intrinsic**: explicitly load through the read-only cache
3. **Texture references / texture objects**: the traditional approach, more powerful but more
   complex to use

## Applicable Scenarios

- Kernels with many read-only data loads (weights, lookup tables, input feature maps)
- Irregular (non-consecutive, random) access patterns with low general-purpose L1 hit rates
- L1 cache heavily polluted by write operations (frequent shared memory or global writes)
- Additional cache bandwidth needed; the general-purpose L1 path is saturated
- Common in: neural network inference (read-only weights), lookup-table computations,
  image filtering (read-only input image), algorithms that randomly access read-only data

## Implementation Notes

1. **Declare pointers as `const T* __restrict__`**:
   - `const` guarantees the data is not modified
   - `__restrict__` tells the compiler the pointer has no aliases (no writes through other
     pointers)
   - The compiler automatically routes reads through the read-only cache path
2. **Or use the `__ldg()` intrinsic**:
   - Use it explicitly when the compiler cannot determine this automatically (e.g., const is
     not clear enough)
   - Supports many types: float, double, int2, float4, etc.
3. **Texture objects (advanced use)**:
   - Suitable for 2D/3D data, hardware interpolation, boundary handling, etc.
   - Use `cudaCreateTextureObject()` / `tex2D<...>()`
4. **Validate the effect**:
   - Compare L1/TEX hit rate and DRAM traffic in NCU before and after the change
   - Check the memory bandwidth and L1 hit rate improvements

## Code Example

```cuda
// Example 1: const __restrict__ pointers — the simplest read-only cache usage
// The compiler automatically routes reads of A and B through the read-only cache

__global__ void vector_multiply(float* __restrict__ out,
                                const float* __restrict__ A,
                                const float* __restrict__ B,
                                int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // A[tid] and B[tid] are loaded through the read-only cache
        out[tid] = A[tid] * B[tid];
    }
}

// Example 2: explicit __ldg() intrinsic
// Use when the compiler cannot enable the read-only cache automatically

__global__ void explicit_ldg_kernel(float* out, const float* data, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        // Explicitly load through the read-only cache
        float val = __ldg(&data[tid]);
        out[tid] = val * val;
    }
}

// __ldg also supports vector types
__global__ void vector4_ldg_kernel(float4* out, const float4* data, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float4 val = __ldg(&data[tid]);
        val.x *= 2.0f;
        val.y *= 2.0f;
        val.z *= 2.0f;
        val.w *= 2.0f;
        out[tid] = val;
    }
}

// Example 3: texture objects — suitable for 2D data + hardware interpolation + boundary handling
// Most powerful but also the most code

#include <cuda_runtime.h>

void setup_texture(float* dev_data, int width, int height,
                   cudaTextureObject_t* tex_obj) {
    cudaResourceDesc res_desc;
    memset(&res_desc, 0, sizeof(res_desc));
    res_desc.resType = cudaResourceTypePitch2D;
    res_desc.res.pitch2D.devPtr = dev_data;
    res_desc.res.pitch2D.width = width;
    res_desc.res.pitch2D.height = height;
    res_desc.res.pitch2D.pitchInBytes = width * sizeof(float);
    res_desc.res.pitch2D.desc = cudaCreateChannelDesc<float>();

    cudaTextureDesc tex_desc;
    memset(&tex_desc, 0, sizeof(tex_desc));
    tex_desc.addressMode[0] = cudaAddressModeClamp;  // clamp at boundaries
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModeLinear;      // hardware linear interpolation
    tex_desc.readMode = cudaReadModeElementType;
    tex_desc.normalizedCoords = 0;

    cudaCreateTextureObject(tex_obj, &res_desc, &tex_desc, NULL);
}

__global__ void texture_interpolate_kernel(float* out,
                                           cudaTextureObject_t tex_obj,
                                           int out_w, int out_h,
                                           float scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < out_w && y < out_h) {
        // Hardware performs 2D bilinear interpolation + boundary handling
        float u = (x + 0.5f) / scale;
        float v = (y + 0.5f) / scale;
        float val = tex2D<float>(tex_obj, u, v);
        out[y * out_w + x] = val;
    }
}

// Example 4: constant memory read-only cache (compile-time constants)
// __constant__ variables have a dedicated constant cache, best when all threads
// read the same address

__constant__ float c_weights[256];  // constant memory is limited to 64KB

__global__ void constant_cache_kernel(float* out, const float* x, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float w = c_weights[tid % 256];  // read through the constant cache
        out[tid] = x[tid] * w;
    }
}
```

## Caveats

- **The read-only cache is for truly read-only data**: if the data is written within the same
  kernel, using the read-only cache can result in stale reads (consistency problems)
- `__restrict__` semantics must be strictly respected — if another aliased pointer points to
  the same memory region and writes through the alias, the behavior is undefined
- **`__ldg()` requires sm_50 or higher**; compile with `-arch=sm_50` or later when using it
- Texture objects/references have extra setup overhead (create/destroy); they suit data that
  is used many times. For single-use loads, `const __restrict__` is lighter
- **Constant cache** (`__constant__`) and the read-only data cache are different hardware:
  - constant cache: most efficient when all threads read the **same address** (broadcast mode)
  - read-only cache: also effective when threads read **different addresses** (normal cache mode)
- The latency and bandwidth of the read-only cache vary by architecture; on some architectures
  it can be slightly slower than L1, and for consecutive access it is not necessarily faster
  than the general-purpose L1 — measure to confirm
- Do not overuse: if access is already consecutive and the L1 hit rate is high, switching to
  the read-only cache may bring no benefit or even a negative one

## Runtime Pitfalls

- **Stale reads when the buffer is written in the same kernel** — Loading through `__ldg` or a `const __restrict__` pointer and then writing that buffer elsewhere in the kernel returns the old value or lets the compiler reorder the load, giving wrong results. Fix/check: use the read-only path only for buffers never written in the kernel and drop `const`/`__restrict__` from written pointers.
- **In-place call violating `__restrict__`** — Passing the same buffer as `out` and as a `const __restrict__` input lets the compiler assume no aliasing and reorder the store before the loads, corrupting the result. Fix/check: enforce distinct buffers at the call site or remove `__restrict__` where in-place use is supported.
- **Misaligned vector read through `__ldg`** — Vectorizing with `__ldg(&data[tid])` on a `float4` base that is not 16-byte aligned (offset allocation, packed struct field) raises cudaErrorMisalignedAddress (716). Fix/check: align the base to 16 bytes and keep the index stride a multiple of the vector width.
- **Divergent constant-memory indexing** — Indexing `__constant__` data with a per-thread value makes each warp's access serialize, because the constant cache broadcasts only when all lanes read the same address; the kernel is far slower than with a global load. Fix/check: use constant memory only for warp-uniform indices and the read-only path for per-thread data.
- **Stale or destroyed texture handle** — Reusing a handle after `cudaDestroyTextureObject`, or destroying an object still referenced by a pending launch, fails with cudaErrorInvalidResourceHandle (400) or returns zero samples. Fix/check: keep the texture object alive until `cudaDeviceSynchronize()` and recreate it after destruction.
- **Wrong symbol for the constant upload** — `cudaMemcpyToSymbol` with a misspelled symbol name or a pointer to a host-side copy fails with cudaErrorInvalidSymbol (13), leaving the constant array zero and every result wrong. Fix/check: pass the `__constant__` symbol itself and check the return code.

## References

- CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function"
- CUDA C++ Programming Guide §10.2.2 "__constant__" (constant memory)
- CUDA C++ Programming Guide §10.8.1 "Texture Object API"
- PTX ISA: `ld.global.nc` instruction (non-coherent load, i.e., read-only cache load)
- NVIDIA Developer Blog: "CUDA Pro Tip: Increase Performance with Vectorized Memory Access"
- Source anchor: CUDA C++ Programming Guide §10.10 "Read-Only Data Cache Load Function".
