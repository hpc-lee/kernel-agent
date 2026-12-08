# texture_memory_usage

## Overview
- Target architecture: all (texture capabilities vary slightly across generations)
- Applicable SM: all
- Bottleneck type: memory latency / irregular read-only access

## Principle

Texture memory is not a separate physical storage; it is a **slice of global memory + a dedicated
texture cache + texture sampling hardware**. The data still lives in DRAM, but reads through the
texture pipeline pass through:
- **Texture cache**: a cache designed for 2D/3D spatial locality, organized differently from the
  regular L1 cache, giving higher hit rates for accesses to neighboring pixels/voxels
- **Boundary handling**: automatic clamp / wrap / mirror; out-of-bounds accesses do not fault
- **Interpolation hardware**: free bilinear / trilinear floating-point interpolation without extra
  instructions
- **Format conversion**: automatic unpacking of packed formats (e.g., RGBA8, float16)

On newer architectures (Kepler and later), for **read-only, sequential global memory accesses**,
`__ldg()` (read-only data cache) is usually on par with or better than the texture path and is
simpler to use. Texture memory wins mainly in: irregular accesses with 2D/3D spatial locality,
hardware interpolation, and boundary handling.

## Applicable Scenarios

- **Image/video processing**: pixel-level operations with neighborhood access (convolution,
  filtering, warping)
- **Irregular access to 2D/3D data**: sampling patterns with spatial locality but not fully
  sequential
- **Hardware interpolation**: bilinear/trilinear interpolation, mipmapping, etc.; the hardware
  is far faster than a software implementation
- **Boundary handling**: clamp / wrap / mirror boundary conditions handled by the hardware,
  eliminating boundary-check branches
- **Read-only data**: the texture path can only read, not write (writes require surface memory
  or direct global memory writes)
- For **sequential, regular 1D read-only access**, prefer `__ldg()` over textures: it is simpler
  and performs equally well

## Implementation Notes

1. **Create a texture object or texture reference**:
   - Prefer the texture object API (CUDA 5.0+, `cudaCreateTextureObject`): more flexible and
     does not need compile-time binding
   - Texture references are the legacy API (global declaration); rarely used now
2. **Configure texture parameters**:
   - `filterMode`: `cudaFilterModePoint` (nearest neighbor; works for both integer and floating
     point) or `cudaFilterModeLinear` (linear interpolation; only valid for textures that return
     floating-point data)
   - `addressMode`: `cudaAddressModeClamp` / `Wrap` / `Mirror` / `Border`
   - `readMode`: `cudaReadModeElementType` (return raw data) or
     `cudaReadModeNormalizedFloat` (normalize integers to [0,1] or [-1,1])
   - `normalizedCoords`: whether coordinates are normalized to [0,1)
3. **Bind the data**: bind a global memory region to the texture with `cudaBindTexture2D` or
   `cudaCreateTextureObject`. Mind the pitch alignment requirements.
4. **Sample in the kernel**: use built-in functions such as `tex1Dfetch` / `tex2D` / `tex3D`.
5. **Clean up after use**: `cudaDestroyTextureObject` or `cudaUnbindTexture`.

## Code Example

```cuda
// Example: 2D image 3x3 box filter with texture memory (2D spatial locality + clamp borders)
#include <cuda_runtime.h>

// Host side: create the texture object
cudaTextureObject_t create_texture(const float* d_img, int width, int height) {
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = const_cast<float*>(d_img);
    resDesc.res.pitch2D.width = width;
    resDesc.res.pitch2D.height = height;
    resDesc.res.pitch2D.pitchInBytes = width * sizeof(float);
    resDesc.res.pitch2D.desc = cudaCreateChannelDesc<float>();

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = false;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

__global__ void box_filter_tex(float* out, cudaTextureObject_t tex,
                               int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    // 3x3 neighborhood access -- the texture cache is friendly to 2D spatial
    // locality, and out-of-bounds coordinates are clamped automatically
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += tex2D<float>(tex, x + dx, y + dy);
        }
    }
    out[y * width + x] = sum / 9.0f;
}

// Example: __ldg() -- a lightweight alternative for sequential read-only data
// (does not go through the texture pipeline)
__global__ void ldg_demo(float* out, const float* __restrict__ in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // __ldg goes through the read-only data cache; suitable for read-only data
        // The compiler may also generate ldg automatically when it can prove read-only
        float val = __ldg(&in[idx]);
        out[idx] = val * 2.0f;
    }
}
```

## Caveats

- **Read-only restriction**: the texture path can only read, never write. Use surface memory or
  direct global writes when you need to write back.
- **`__ldg` vs textures**:
  - 1D sequential access: `__ldg` is simpler and performs as well as or better than textures
  - 2D/3D neighborhood access: the texture cache has higher hit rates; use textures
  - Interpolation / boundary handling: textures are required
- **API overhead**: texture bind/unbind has API cost; bind once outside loops and reuse inside
  the kernel. Do not re-bind per kernel launch.
- **Pitch alignment**: 2D/3D textures require the row pitch to satisfy the hardware alignment
  requirements; memory allocated with `cudaMallocPitch` / `cudaMalloc3D` is guaranteed to meet
  them.
- **Normalized coordinates and linear filtering**: `cudaFilterModeLinear` is only valid for
  textures that return floating-point data (float textures or normalized integer textures);
  raw integer textures must use `cudaFilterModePoint`.
- **Limited texture cache capacity**: the texture cache is L1-sized (typically tens of KB per
  SM); a working set that is too large thrashes. For large images, combine shared memory tiling
  with textures.
- **Hopper/Ada architecture changes**: on recent architectures the L1 and texture caches are
  more integrated and the gap between textures and `__ldg` has narrowed, but the texture path
  still wins for 2D spatial-locality workloads.

## Runtime Pitfalls

- **Bad texture creation parameters** — a pitch that violates the alignment requirement, a null devPtr, or `cudaFilterModeLinear` on a raw integer texture makes `cudaCreateTextureObject` return cudaErrorInvalidValue (1) and leaves texObj at 0, which later sampling treats as invalid. Fix/check: allocate with `cudaMallocPitch`/`cudaMalloc3D`, use point filtering for integer formats, and check the return before launching.
- **Normalized-coordinate mismatch** — setting `normalizedCoords=false` while sampling with coordinates in [0,1) (or the reverse) addresses the wrong texels, so the kernel returns a near-constant or shifted image with no error. Fix/check: match the coordinate convention to the sampler and validate a corner/center lookup against a known value.
- **Texture destroyed while a kernel still samples it** — `cudaDestroyTextureObject` does not wait for in-flight kernels, so the handle becomes invalid and sampling faults with cudaErrorIllegalAddress (700). Fix/check: destroy only after the last use is ordered (or after a stream sync) and never pass a destroyed handle into a kernel.
- **Out-of-bounds assumed safe for writes** — clamp/wrap/point sampling protects texture reads only; a mirrored global or surface write at the same coordinates still faults with cudaErrorIllegalAddress (700). Fix/check: guard writes explicitly even when reads rely on the address mode.
- **__ldg used on data written by the same kernel** — the read-only path has no coherence with stores, so reading a location the kernel itself updates returns stale values and the result depends on scheduling. Fix/check: use plain loads (or volatile) for any location written in the same launch.
- **Working set larger than the texture cache** — a tile much bigger than the L1-sized texture cache thrashes it, so hit rate and bandwidth fall below a plain coalesced global read with no error reported. Fix/check: combine texture reads with shared-memory tiling and measure the texture/L1 hit rate.

## References

- CUDA C++ Programming Guide §6.2.14.1 "Texture Memory"
- CUDA C++ Programming Guide §6.2.14.2 "Surface Memory"
- CUDA Runtime API: `cudaCreateTextureObject`, `cudaBindTexture2D`
- CUDA C++ Best Practices Guide §10.2.5 "Texture Memory"
- Source anchor: CUDA C++ Programming Guide §6.2.14 "Texture Memory".
