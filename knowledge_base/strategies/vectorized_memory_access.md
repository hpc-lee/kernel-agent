# vectorized_memory_access

## Overview
- Target architecture: all
- Bottleneck type: memory bandwidth / instruction throughput (too many address computations and load instructions)

## Principle

GPU global memory is accessed in units of 32-byte sectors (L2/DRAM) or 128-byte cache lines
(L1). When each thread loads only 4 bytes (float) at a time, the 32 four-byte requests of a warp
still merge into one 128-byte transaction -- which looks efficient -- but each `ld.global`
instruction moves only 4 bytes, so the instruction count per byte is high, address computation
overhead is high, and the scheduler must issue many more instructions.

With vectorized loads (`float4` / `int4` / `half2` / `double2`), a single instruction moves
8/16 bytes:
- The number of load instructions drops 2-4x, with a proportional reduction in address arithmetic
- Memory controller request queues are better filled, improving bandwidth utilization
- The compiler more easily recognizes adjacent accesses as vector operations, reducing register
  pressure
- Combined with aligned sequential access, coalescing efficiency improves further

For bandwidth-bound kernels with regular access patterns, vectorization is nearly a zero-cost
optimization.

## Applicable Scenarios

- Memory-bandwidth-bound with low arithmetic intensity (element-wise, reduction, copy)
- Accesses are sequential and aligned (each thread accesses consecutive 4/8/16 bytes)
- The code currently loads scalar float/int element by element
- Array sizes and offsets satisfy vectorization alignment requirements (16-byte aligned float4)

## Implementation Notes

1. Cast scalar pointers to vector types (`float4*`, `int4*`, `half2*`, etc.)
2. Ensure the base address is aligned to the vector size (`float4` needs 16-byte alignment)
3. Each thread processes a vector width of elements (float4 = 4 elements)
4. Use `reinterpret_cast` or the CUDA built-in vector types for access
5. Boundary handling: the tail elements that do not fill a vector are handled with scalar loads
   or masked writes
6. For structs, prefer whole-struct vectorization (e.g., one `float4` instead of four separate
   floats)
7. Compile with `-O3` and `__restrict__` pointers so the compiler emits vectorized loads
   (`--use_fast_math` affects math functions, not vectorization)

## Code Example

```cuda
// Scalar version (1 float per thread)
__global__ void scale_kernel(float* __restrict__ out,
                             const float* __restrict__ in,
                             float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = alpha * in[i];
}

// Vectorized version (1 float4 = 4 floats per thread)
__global__ void scale_vectorized(float* __restrict__ out,
                                 const float* __restrict__ in,
                                 float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int vi = i * 4;  // each thread handles 4 elements

    if (vi + 3 < n) {
        float4 vin = reinterpret_cast<const float4*>(in)[i];
        float4 vout;
        vout.x = alpha * vin.x;
        vout.y = alpha * vin.y;
        vout.z = alpha * vin.z;
        vout.w = alpha * vin.w;
        reinterpret_cast<float4*>(out)[i] = vout;
    } else {
        // scalar tail handling
        for (int j = vi; j < n; j++) {
            out[j] = alpha * in[j];
        }
    }
}

// A more concise form: float4 arithmetic via an operator overload
__device__ inline float4 operator*(float s, float4 v) {
    return make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
}
```

## Caveats

- **Alignment is a hard fault, not a slowdown**: the base address of a vector load must be
  aligned to the vector size (float4 -> 16 bytes). On sm_70+ a 16-byte load whose address is
  not 16-byte aligned traps at run time with `cudaErrorMisalignedAddress` (716); there is no
  fallback path. Both conditions must hold: the tensor base is aligned (a channel/slice/crop
  offset of `c*H*W + ...` can break it) AND every per-thread access offset is a multiple of
  the vector width. If either is uncertain, emit BOTH a vector path guarded by an
  alignment/divisibility check and a scalar fallback.
- **Channel/feature strides != multiples of 4 floats**: fp32 feature maps with C = 3, 5, 7
  make per-pixel `float4` indexing into a flat `[N][C][H][W]` buffer illegal; only treat
  contiguous runs whose length and starting offset are both multiples of 4 as vectorizable.
- **Padding/swizzle interacts with vectorization**: a row stride padded to an odd element count
  breaks the 16-byte alignment of subsequent rows. When combining with bank-conflict padding,
  pad by a multiple of the vector width (e.g. +4 floats instead of +1) or keep conflict
  avoidance in the index swizzle, not the stride.
- **Each row/segment start must be aligned, not just the base**: if a vectorized run starts at
  `base + row * pitch` and `pitch` is not a multiple of the vector width, every row after the
  first is misaligned.
- **Boundary elements**: tail elements that do not fill one vector must be handled separately;
  never access out of bounds
- **Struct layout**: in AoS layout, vectorization gains are limited; usually combine with an
  SoA conversion
- **Register allocation**: vector types use more registers (float4 = four 32-bit registers);
  in extreme cases this can hurt occupancy
- **Store side**: stores should be vectorized too, otherwise non-vectorized stores cancel the
  load-side gains
- **Combining with ld.global.nc**: for read-only data, vector loads can also use the read-only
  cache path

## Runtime Pitfalls

- **Misaligned vector load** — casting an offset pointer to `float4*` when the address is not 16-byte aligned traps with cudaErrorMisalignedAddress (716). Fix/check: validate base-pointer alignment and handle leading and trailing scalars separately.
- **Tail overrun** — a `float4` load guarded only by `vi < n` reads past the allocation for the final partial vector and produces cudaErrorIllegalAddress (700). Fix/check: guard with `vi + 3 < n` and use a scalar tail loop for the remainder.
- **Vector load with scalar store** — vectorizing only the loads leaves the write path as scalar `st.global`, so the store side stays instruction-bound and bandwidth does not improve. Fix/check: build a vector output and use one vector store; verify `st.global.v4` appears in SASS.
- **Register pressure from wide vectors** — a `float4` doubles the live registers per thread in a tight loop and can lower occupancy enough to offset the load savings. Fix/check: watch `-Xptxas -v` register counts and NCU occupancy, and fall back to `float2` where needed.
- **Vectorizing across an AoS array** — casting a struct array to `float4*` mixes fields from adjacent elements and silently computes wrong values. Fix/check: convert to SoA first, or vectorize each field separately with matching strides.

## References

- CUDA C++ Programming Guide §10.3 "Built-in Vector Types"
- CUDA C++ Best Practices Guide §10.2 "Device Memory Spaces" (memory coalescing)
- PTX ISA: `ld.global.v4.f32` / `st.global.v4.f32` vector instructions
- NVIDIA Developer Blog: "CUDA Pro Tip: Increase Memory Throughput with Vectorized Loads"
- Source anchor: CUDA C++ Programming Guide §10.3 "Built-in Vector Types". CUTLASS/CuTe implements the corresponding structure in `include/cutlass/array.h`.
